#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/attn/attn.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "model/cuda/data.h"
#include "model/cuda/workspace.h"
#include "kernels/draft/draft.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::model {
namespace {

namespace attn = kernels::attn;
namespace dense = kernels::dense;
namespace moe = kernels::moe;

void append_proj_layout(std::vector<int>& out, bool full, bool single_input) {
    for (int s = 0; s < num_segs(full); ++s) {
        out.push_back(k_seg_begin[static_cast<std::size_t>(s)]);
        out.push_back(k_seg_begin[static_cast<std::size_t>(s + 1)]);
        out.push_back(single_input ? 0 : k_seg_input[static_cast<std::size_t>(s)]);
    }
}

}  // namespace

Decoder::Decoder(const Weights& weights, const edit::Plan& edit_plan, State& state, Workspace& ws,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream)
    : weights_(weights),
      edit_(edit_plan),
      state_(state),
      ws_(ws),
      facts_(facts),
      paths_(paths) {
    std::vector<int> segs;
    const std::size_t off0 = segs.size();
    append_proj_layout(segs, false, true);
    const std::size_t off1 = segs.size();
    append_proj_layout(segs, false, false);
    const std::size_t off2 = segs.size();
    append_proj_layout(segs, true, false);

    segments_buf_ = cuda::DeviceBuffer(segs.size() * sizeof(int));
    segments_buf_.copy_from_host_async(segs.data(), segs.size() * sizeof(int), stream);
    cuda::sync_setup(stream);

    const auto* base = static_cast<const int*>(segments_buf_.data());
    seg_sliding_single_ = base + off0;
    seg_sliding_multi_ = base + off1;
    seg_full_ = base + off2;

    tree_spec_.dev_buf = cuda::DeviceBuffer(64);
    if (auto mapped = cuda::try_map(sizeof(kernels::draft::TreeAcceptRecord))) {
        tree_spec_.record_host = std::move(*mapped);
        std::memset(tree_spec_.record_host.data(), 0, sizeof(kernels::draft::TreeAcceptRecord));
    }
}

Decoder::~Decoder() = default;

void Decoder::decode(const Buffers& b, const int64_t* pos_dev, bool history, bool record_taps,
                     Stream stream, const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev,
                     bool emit_logits) {
    SEPPIA_CHECK(b.m >= 1 && b.m <= 8, "Decoder::decode: invalid m");
    SEPPIA_CHECK(!history || b.has_history, "Decoder::decode: history requested without buffers");

    const int m = b.m;
    const std::size_t slab = static_cast<std::size_t>(m) * k_hidden;
    const DecodeSlice& ds = ws_.borrow_decode();

    auto make_mix = [&](const float* const* blocks, int nblocks, const float* base,
                        const float* write, const edit::Visit& visit, float* partial_out,
                        const float* queries, int q_count, const float* norm_w, uint16_t* out_bf16,
                        float* out_f32) -> dense::Mix {
        dense::Mix p{};
        p.blocks = nblocks > 0 ? blocks : nullptr;
        p.nblocks = nblocks;
        p.base = base;
        p.write = write;
        p.visit = write != nullptr ? visit : edit::Visit{};
        p.partial_out = partial_out;
        p.queries = queries;
        p.queries_count = q_count;
        p.norm_w = norm_w;
        p.out_bf16 = out_bf16;
        p.out_f32 = out_f32;
        p.m = m;
        return p;
    };

    if (kv::is_sealed(state_.kv_format)) {
        attn::SealStep ss{};
        ss.format = state_.kv_format;
        ss.pos = pos_dev;
        ss.m = m;
        for (int fi = 0; fi < arch::k_full_visits; ++fi) {
            const auto fiu = static_cast<std::size_t>(fi);
            ss.k_cache[fi] = state_.k_full[fiu];
            ss.v_cache[fi] = state_.v_full[fiu];
            ss.aux_cache[fi] = state_.aux_full[fiu];
            ss.k_win[fi] = state_.k_win_at(fi);
            ss.v_win[fi] = state_.v_win_at(fi);
        }
        attn::seal_step(ss, stream);
    }

    dense::embed(b.token, m, weights_.embed, weights_.embed_norm, b.b0, paths_, stream);

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < arch::k_visits; ++v) {
        const auto vu = static_cast<std::size_t>(v);
        const int l = k_visits[vu].layer;
        const int p = k_visits[vu].pass;
        const Layer& layer = weights_.layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % k_block_layers == 0);

        auto [hid, base, write] = visit_inputs(b, v, l, p);

        const edit::Visit prev_mlp_edit =
            prev_v >= 0 ? edit_.mlp[static_cast<std::size_t>(prev_v)] : edit::Visit{};

        dense::Mix msg_mix{};
        if (msgs) {
            const int i = l - arch::k_loop_start;
            const auto pm1 = static_cast<std::size_t>(p - 1);
            const float* src_base = i == 0 ? b.part : b.e[pm1];
            const float* src_write = i == 0 ? b.y2 : nullptr;
            const float* mq = weights_.message_queries + static_cast<std::size_t>(i) * 4 * k_hidden;
            msg_mix = make_mix(b.block_tables.msg_blocks_dev[pm1], 1, src_base, src_write, prev_mlp_edit,
                               i == 0 ? b.e[pm1] : nullptr, mq, 4, nullptr, nullptr, b.msgs);
            if (i == 0) write = nullptr;
        }

        const float* attn_q = l > 0 ? layer.attn_query : nullptr;
        const int attn_nq = l > 0 ? layer.attn_query_count : 1;
        float* partial_out = hid != base ? hid : nullptr;

        dense::Mix ap = msgs
                            ? make_mix(b.block_tables.attn_blocks_dev[vu], b.block_tables.attn_nblocks[vu],
                                       base, write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                       nullptr, nullptr, b.mixf)
                            : make_mix(b.block_tables.attn_blocks_dev[vu], b.block_tables.attn_nblocks[vu],
                                       base, write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                       layer.attn_norm3, b.xin, nullptr);

        if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
            if (record_taps) {
                ap.new_bf16 = b.taps + static_cast<std::size_t>(tap) * k_hidden;
                ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
            }
            ++tap;
        }

        if (msgs) {
            dense::Gates g{};
            g.h = b.mixf;
            g.h_shared = !layer.full;
            g.msg = b.msgs;
            g.num_gates = 3;
            g.m = m;
            g.w_down = layer.qkv_gate_down;
            g.w_forget = layer.qkv_gate_forget;
            g.w_gain = layer.qkv_gate_gain;
            g.norm_w = layer.attn_norm3;
            g.out_bf16 = b.xin;
            g.workspace = ds.dense;
            dense::mix_pair_gates(ap, msg_mix, g, facts_, paths_, stream);
        } else {
            dense::mix(ap, paths_, stream);
        }

        const bool single = !layer.full && !msgs;
        const int* segs =
            layer.full ? seg_full_ : (single ? seg_sliding_single_ : seg_sliding_multi_);
        float* proj_out = layer.full ? b.proj_full : b.proj_sliding;
        const int r_rows = proj_rows(layer.full);

        dense::proj(b.xin, m, layer.wproj, segs, num_segs(layer.full), proj_out, facts_, paths_,
                    stream);

        attn::Decode a{};
        a.proj = proj_out;
        a.m = m;
        a.q_scale = layer.q_scale;
        a.r_scale = layer.r_scale;
        a.rel_proj = layer.rel_proj;
        a.conv_k_state = state_.conv_k_at(v);
        a.conv_v_state = state_.conv_v_at(v);
        a.pos = pos_dev;
        a.tree_mask = tree_mask_dev;
        a.pos_delta = pos_delta_dev;
        a.workspace = ds.attn;
        a.out = b.attn_out;
        if (layer.full) {
            const auto fi = static_cast<std::size_t>(k_full_index[vu]);
            a.k_conv = layer.k_static;
            a.v_conv = layer.v_static;
            a.k_cache = state_.k_full[fi];
            a.v_cache = state_.v_full[fi];
            a.aux_cache = state_.aux_full[fi];
            if (kv::is_sealed(state_.kv_format)) {
                const int fi_i = k_full_index[vu];
                a.k_sink = state_.k_sink_at(fi_i);
                a.v_sink = state_.v_sink_at(fi_i);
                a.k_win = state_.k_win_at(fi_i);
                a.v_win = state_.v_win_at(fi_i);
            }
            a.format = state_.kv_format;
            a.cache_rows = state_.max_ctx_tokens;
            a.kpos = nullptr;
            a.window = 0;
            a.log_scaling = true;
        } else {
            const int ri = k_ring_index[vu];
            a.k_conv = layer.k_conv;
            a.v_conv = layer.v_conv;
            a.k_cache = state_.k_ring_at(ri);
            a.v_cache = state_.v_ring_at(ri);
            a.aux_cache = nullptr;
            a.format = kv::Format::bf16;
            a.cache_rows = k_window;
            a.kpos = state_.ring_pos_at(ri);
            a.window = k_window;
            a.log_scaling = false;
        }
        attn::decode(a, facts_, paths_, stream);

        if (tree_mask_dev != nullptr) {
            dense::proj_conv_tree(b.attn_out, m, layer.wo, layer.attn_conv, state_.conv_attn_at(v),
                                  b.y, history ? (b.hist_attn + vu * m * k_hidden) : nullptr,
                                  tree_mask_dev, facts_, paths_, stream);
        } else {
            dense::proj_conv(b.attn_out, m, layer.wo, layer.attn_conv, state_.conv_attn_at(v), b.y,
                             history ? (b.hist_attn + vu * m * k_hidden) : nullptr, facts_, paths_,
                             stream);
        }

        const float* mbase = boundary ? nullptr : hid;
        dense::Mix mp =
            msgs ? make_mix(b.block_tables.mlp_blocks_dev[vu], b.block_tables.mlp_nblocks[vu],
                            mbase, b.y, edit_.attn[vu], b.part, layer.mlp_query, 1, nullptr,
                            nullptr, b.mixm)
                 : make_mix(b.block_tables.mlp_blocks_dev[vu], b.block_tables.mlp_nblocks[vu],
                            mbase, b.y, edit_.attn[vu], b.part, layer.mlp_query, 1, layer.mlp_norm,
                            b.xm, nullptr);
        if (history) {
            mp.copies[0] = dense::MixRowCopy{proj_out + k_seg_begin[k_seg_k], r_rows,
                                             b.hist_k + vu * m * k_kv_dim, k_kv_dim, k_kv_dim};
            mp.copies[1] = dense::MixRowCopy{proj_out + k_seg_begin[k_seg_v], r_rows,
                                             b.hist_v + vu * m * k_kv_dim, k_kv_dim, k_kv_dim};
        }
        dense::Router rt{};
        rt.x_bf16 = b.xm;
        rt.m = m;
        rt.w_bf16 = layer.router_bf16;
        rt.bias = layer.router_bias;
        rt.idx = b.idx;
        rt.wts = b.wts;
        rt.workspace = ds.dense;

        if (msgs) {
            dense::Gates g{};
            g.h = b.mixm;
            g.h_shared = false;
            g.msg = b.msgs + 3 * slab;
            g.num_gates = 1;
            g.m = m;
            g.w_down = layer.mlp1_gate_down;
            g.w_forget = layer.mlp1_gate_forget;
            g.w_gain = layer.mlp1_gate_gain;
            g.norm_w = layer.mlp_norm;
            g.out_bf16 = b.xm;
            g.workspace = ds.dense;
            dense::mix_gate_router(mp, g, rt, facts_, paths_, stream);
        } else {
            dense::mix_router(mp, rt, facts_, paths_, stream);
        }

        moe::up(b.xm, m, b.idx, layer.experts, b.act, facts_, paths_, stream);
        if (tree_mask_dev != nullptr) {
            moe::down_tree(b.act, m, b.idx, b.wts, layer.experts, layer.mlp_conv,
                           state_.conv_mlp_at(v), b.y2,
                           history ? (b.hist_mlp + vu * m * k_hidden) : nullptr, tree_mask_dev,
                           ds.moe, facts_, paths_, stream);
        } else {
            moe::down(b.act, m, b.idx, b.wts, layer.experts, layer.mlp_conv, state_.conv_mlp_at(v),
                      b.y2, history ? (b.hist_mlp + vu * m * k_hidden) : nullptr, ds.moe, facts_,
                      paths_, stream);
        }

        prev_v = v;
    }

    dense::Mix fp = make_mix(b.block_tables.final_blocks_dev, 4, b.part, b.y2,
                             edit_.mlp[static_cast<std::size_t>(prev_v)], nullptr,
                             weights_.final_query, 1, weights_.final_norm, b.xf, nullptr);
    if (record_taps) {
        fp.out_copy = b.taps + static_cast<std::size_t>(tap) * k_hidden;
        fp.out_copy_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
    }
    dense::mix(fp, paths_, stream);
    if (emit_logits) {
        dense::head(b.xf, m, weights_.unembed, b.logits, facts_, paths_, stream);
    }
}

}  // namespace seppia::model
