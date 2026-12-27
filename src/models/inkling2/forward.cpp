#include "models/inkling2/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/topk_lm_head.h"
#include "models/common/vram_reclaim.h"
#include "models/inkling2/kernels/vision/vision.h"
#include "nn/attn.h"
#include "nn/head.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace blas = kernels::blas;
namespace dense = kernels::dense;
namespace head = kernels::head;
namespace moe = kernels::moe;

std::array<DensePart, 5> make_wproj_parts(const ArchParams& arch) noexcept {
    return {{
        {arch.seg_begin_of(Seg::q), arch.seg_begin_of(Seg::k), 0},
        {arch.seg_begin_of(Seg::k), arch.seg_begin_of(Seg::v), 1},
        {arch.seg_begin_of(Seg::v), arch.seg_begin_of(Seg::k_dyn), 2},
        {arch.seg_begin_of(Seg::k_dyn), arch.seg_begin_of(Seg::v_dyn), 1},
        {arch.seg_begin_of(Seg::v_dyn), arch.seg_begin[k_num_segs], 2},
    }};
}

dense::Mix make_msg_mix(const ArchParams& arch, int rows, int l, int p, const ResidualBlocks& rb,
                        const BlockTables* bt, const float* part, const float* y2,
                        const edit::Visit& prev_mlp_edit, const float* message_queries,
                        float* msgs_buf, const float*& write) noexcept {
    const int i = l - arch.loop_start;
    const auto pm1 = static_cast<std::size_t>(p - 1);
    const float* src_base = i == 0 ? part : rb.e[pm1];
    const float* src_write = i == 0 ? y2 : nullptr;
    if (i == 0) write = nullptr;
    return make_mix_args(
        rows, bt->msg_blocks_dev[pm1], 1, src_base, src_write, prev_mlp_edit,
        i == 0 ? rb.e[pm1] : nullptr,
        message_queries + static_cast<std::size_t>(i) * 4u * static_cast<std::size_t>(arch.hidden),
        4, nullptr, nullptr, msgs_buf);
}

void bind_full_decode_paged(attn::DecodePaged& dp, const State& st, int fi, bool is_spec) noexcept {
    const auto fiu = static_cast<std::size_t>(fi);
    dp.k_cache = st.k_full[fiu];
    dp.v_cache = st.v_full[fiu];
    dp.aux_cache = st.aux_full[fiu];
    dp.k_page_stride_bytes = st.k_page_stride_bytes;
    dp.v_page_stride_bytes = st.v_page_stride_bytes;
    dp.aux_page_stride_bytes = st.aux_page_stride_bytes;
    dp.k_sink_base = st.k_sink_at(fi, 0);
    dp.v_sink_base = st.v_sink_at(fi, 0);
    dp.sink_slot_stride_bytes =
        st.seal_sink_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
    dp.k_win_base = st.k_win_at(fi, 0);
    dp.v_win_base = st.v_win_at(fi, 0);
    dp.win_slot_stride_bytes =
        st.seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
    dp.kv_stash = is_spec ? st.full_kv_stash_at(fi) : nullptr;
    dp.format = st.kv_format;
    dp.window = 0;
    dp.log_scaling = true;
}

void set_gate_weights(dense::Gates& g, const weights::Dense& down, const weights::Dense& forget,
                      const weights::Dense& gain) {
    SEPPIA_CHECK(down.format == forget.format && down.format == gain.format,
                 "inkling2: gate weight format mismatch");
    g.w_down = down.data;
    g.w_forget = forget.data;
    g.w_gain = gain.data;
    g.w_down_scales = static_cast<const float*>(down.scales);
    g.w_forget_scales = static_cast<const float*>(forget.scales);
    g.w_gain_scales = static_cast<const float*>(gain.scales);
    g.weight_format = down.format;
}

int image_token_count(const PromptImage& img) {
    SEPPIA_CHECK(img.height_px > 0 && img.width_px > 0 && img.rgb != nullptr,
                 "inkling2: invalid PromptImage");
    const int rows = math::ceil_div(img.height_px, kernels::vision::k_tile_px);
    const int cols = math::ceil_div(img.width_px, kernels::vision::k_tile_px);
    return rows * cols;
}

int choose_chunk_len(int chunk_pos0, int max_end, std::span<const PromptImage> images,
                     std::vector<ChunkImageSpan>& out_imgs) {
    out_imgs.clear();
    int end = max_end;
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (e <= chunk_pos0) continue;
        if (b < chunk_pos0 && e > chunk_pos0) {
            throw std::invalid_argument("inkling2: chunk starts inside a PromptImage");
        }
        if (b >= end) continue;
        if (e > end) {
            if (b == chunk_pos0) {
                throw std::runtime_error("inkling2: single PromptImage (" + std::to_string(n) +
                                         " tokens) exceeds prefill_chunk_tokens");
            }
            end = b;
            break;
        }
    }
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (b >= chunk_pos0 && e <= end) {
            out_imgs.push_back(ChunkImageSpan{&img, b - chunk_pos0, n});
        }
    }
    return end - chunk_pos0;
}

weights::Dense slice_gate_weight(const weights::Dense& w, int gate_idx, int rows) {
    SEPPIA_CHECK(w.format == weights::DenseFormat::bf16 ||
                     w.format == weights::DenseFormat::int8 ||
                     w.format == weights::DenseFormat::fp8,
                 "inkling2: unsupported gate weight format");
    weights::Dense sub = w;
    sub.rows = rows;
    const std::size_t elem_bytes =
        (w.format == weights::DenseFormat::bf16) ? sizeof(uint16_t) : std::size_t{1};
    sub.data = static_cast<const std::byte*>(w.data) +
               static_cast<std::size_t>(gate_idx) * static_cast<std::size_t>(rows) *
                   static_cast<std::size_t>(w.cols) * elem_bytes;
    if (w.scales != nullptr) {
        sub.scales = static_cast<const float*>(w.scales) +
                     static_cast<std::size_t>(gate_idx) * static_cast<std::size_t>(rows);
    }
    return sub;
}

void run_prefill_gates(nn::Ctx& c, const ArchParams& arch, const dense::GateRows& rows,
                       int num_gates, int t_len, const weights::Dense& down,
                       const weights::Dense& forget, const weights::Dense& gain,
                       const float* norm_w, uint16_t* out, const nn::Workspace& blas_ws,
                       const gpu::Paths& paths, int sms) {
    auto g_scope = c.scope();
    const int h = arch.hidden;
    const int gr = arch.gate_rank;
    auto gin = c.alloc<uint16_t>(num_gates * t_len, 2 * h);
    auto g16 = c.alloc<uint16_t>(t_len, gr);
    auto fpre = c.alloc<float>(t_len, h);
    auto gpre = c.alloc<float>(t_len, h);
    const bool need_dequant = (down.format != weights::DenseFormat::bf16 ||
                               forget.format != weights::DenseFormat::bf16 ||
                               gain.format != weights::DenseFormat::bf16);
    auto w_tmp = need_dequant ? c.alloc<uint16_t>(gr, 2 * h) : nn::Tensor<uint16_t>{};
    if (c.is_measuring()) return;
    const std::size_t slab = static_cast<std::size_t>(t_len) * static_cast<std::size_t>(h);
    if (arch.is_prod()) {
        dense::gate_inputs(rows, num_gates, t_len, gin.data, c.stream);
    } else {
        dyn::gate_inputs(rows, num_gates, t_len, h, gin.data, c.stream);
    }
    auto resolve_bf16 = [&](const weights::Dense& w, int g, int part_rows) -> const void* {
        const weights::Dense sub = slice_gate_weight(w, g, part_rows);
        if (sub.format == weights::DenseFormat::bf16) return sub.data;
        dense::dequant_rows(sub, w_tmp.data, c.stream);
        return w_tmp.data;
    };
    for (int g = 0; g < num_gates; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const void* d_bf16 = resolve_bf16(down, g, gr);
        blas::bf16_gemm(gin.data + gu * static_cast<std::size_t>(t_len) * 2u *
                                       static_cast<std::size_t>(h),
                        2 * h, d_bf16, 2 * h, g16.data, gr, false, t_len, gr, 2 * h, blas_ws.data,
                        blas_ws.bytes, c.stream, paths.prefill_gemm, sms);
        const void* f_bf16 = resolve_bf16(forget, g, h);
        blas::bf16_gemm(g16.data, gr, f_bf16, gr, fpre.data, h, true, t_len, h, gr, blas_ws.data,
                        blas_ws.bytes, c.stream, paths.prefill_gemm, sms);
        const void* g_bf16 = resolve_bf16(gain, g, h);
        blas::bf16_gemm(g16.data, gr, g_bf16, gr, gpre.data, h, true, t_len, h, gr, blas_ws.data,
                        blas_ws.bytes, c.stream, paths.prefill_gemm, sms);
        if (arch.is_prod()) {
            dense::gate_apply(rows.h[g], rows.msg[g], fpre.data, gpre.data, norm_w + gu * h, t_len,
                              out + gu * slab, c.stream);
        } else {
            dyn::gate_apply(rows.h[g], rows.msg[g], fpre.data, gpre.data, norm_w + gu * h, t_len, h,
                            out + gu * slab, c.stream);
        }
    }
}

std::size_t blas_ws_bytes(const ArchParams& arch) noexcept {
    return arch.is_prod() ? blas::k_default_workspace_bytes : (std::size_t{2} << 20);
}

}  // namespace

void Inkling2Runtime::emit_dyn_head(nn::Ctx& c, const uint16_t* xf_bf16, int rows,
                                    float* logits_dst) {
    auto h_scope = c.scope();
    auto blas_ws = c.alloc_ws(blas_ws_bytes(arch_));
    const weights::Dense& w = weights_->unembed;
    auto w_tmp = (w.format != weights::DenseFormat::bf16) ? c.alloc<uint16_t>(w.rows, w.cols)
                                                          : nn::Tensor<uint16_t>{};
    if (c.is_measuring()) return;
    const void* w_bf16 = w.data;
    if (w.format != weights::DenseFormat::bf16) {
        dense::dequant_rows(w, w_tmp.data, c.stream);
        w_bf16 = w_tmp.data;
    }
    blas::bf16_gemm(xf_bf16, arch_.hidden, w_bf16, arch_.hidden, logits_dst, arch_.logits_stride,
                    true, rows, arch_.logits_stride, arch_.hidden, blas_ws.data, blas_ws.bytes,
                    c.stream, cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
    dyn::softcap_inplace(logits_dst,
                         static_cast<std::size_t>(rows) * static_cast<std::size_t>(arch_.logits_stride),
                         k_logit_softcap, c.stream);
}

const float* Inkling2Runtime::run_step(int m) {
    if (state_->max_ctx_tokens == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    if (!cfg_.use_cuda_graphs) return run_step_eager(m);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Inkling2Runtime::run_step: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    const StepGraphKey key{
        .kind = StepKind::solo_decode,
        .head = StepHeadKind::dense_logits,
        .kv_format = state_->kv_format,
        .bucket_slots = 1,
        .rows = m,
        .max_ctx_tokens = cfg_.max_ctx_tokens,
        .history = step_has_history_[su],
        .record_taps = record_taps,
    };
    (void)run_step_graph(key, true, nullptr, nullptr, &perf::state().decode_graph);
    return scratch_->out(m).logits;
}

const float* Inkling2Runtime::run_step_eager(int m) {
    if (state_->max_ctx_tokens == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Inkling2Runtime::run_step_eager: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    run_decode(m, scratch_->pos_dev, step_has_history_[su], record_taps, stream_.get());
    return scratch_->out(m).logits;
}

void Inkling2Runtime::run_greedy_step1() {
    if (state_->max_ctx_tokens == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    const StepGraphKey key{
        .kind = StepKind::solo_decode,
        .head = StepHeadKind::pruned_argmax,
        .kv_format = state_->kv_format,
        .bucket_slots = 1,
        .rows = 1,
        .max_ctx_tokens = cfg_.max_ctx_tokens,
        .history = false,
        .record_taps = record_taps,
        .pruned_ws = pruned_unembed_.ws.scratch,
    };
    (void)run_step_graph(key, cfg_.use_cuda_graphs && pruned_unembed_.ready, nullptr, nullptr,
                         &perf::state().decode_graph);
}

void Inkling2Runtime::emit_topk_head1(nn::Ctx& c, int top_k, bool use_pruned, int32_t*& ids_out,
                                      float*& vals_out) {
    auto ids = c.alloc<int32_t>(1, top_k);
    auto vals = c.alloc<float>(1, top_k);
    ids_out = ids.data;
    vals_out = vals.data;
    if (use_pruned) {
        if (!c.is_measuring()) {
            head::pruned::topk(scratch_->out(1).xf, 1, top_k, pruned_unembed_.weights,
                               pruned_unembed_.index, ids.data, vals.data, pruned_unembed_.ws,
                               c.stream, nullptr, true);
        }
        return;
    }
    const int n_blocks = dense::gemv_topk_blocks(arch_.vocab_unpadded);
    auto stage_vals = c.alloc<float>(1, n_blocks * top_k);
    auto stage_ids = c.alloc<int32_t>(1, n_blocks * top_k);
    if (!c.is_measuring()) {
        dense::gemv_topk(scratch_->out(1).xf, 1, arch_.hidden, weights_->unembed,
                         arch_.vocab_unpadded, top_k, stage_vals.data, stage_ids.data, cfg_.facts,
                         cfg_.profile.precision.paths, c.stream);
        head::topk_merge(stage_vals.data, stage_ids.data, 1, n_blocks, top_k, 1.0f,
                         0.0f, ids.data, vals.data, c.stream,
                         weights_->unembed.row_map);
    }
}

void Inkling2Runtime::run_topk_step1(int top_k, bool use_pruned, const head::SamplingParams& params,
                                     head::SamplerRng& rng) {
    if (state_->max_ctx_tokens == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    const Stream s = stream_.get();
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    const StepGraphKey key{
        .kind = StepKind::solo_decode,
        .head = use_pruned ? StepHeadKind::pruned_topk : StepHeadKind::gemv_topk,
        .kv_format = state_->kv_format,
        .bucket_slots = 1,
        .rows = 1,
        .top_k = top_k,
        .max_ctx_tokens = cfg_.max_ctx_tokens,
        .history = false,
        .record_taps = record_taps,
        .pruned_ws = use_pruned ? pruned_unembed_.ws.scratch : nullptr,
    };
    StepGraphPayload payload{};
    (void)run_step_graph(key, cfg_.use_cuda_graphs, nullptr, &payload,
                         &perf::state().decode_graph, "topk_graph_fallback");
    head::SamplingParams sp_topk = params;
    sp_topk.softcap = k_logit_softcap;
    head::sample_topk(payload.topk_ids_dev, payload.topk_vals_dev, 1, top_k, sp_topk, rng,
                      scratch_->sampled_dev, s);
}

const float* Inkling2Runtime::decode_logits(int32_t token, int position) {
    const int32_t tok[1] = {token};
    set_inputs(tok, position);
    return run_step(1);
}

void Inkling2Runtime::decode_visit_attn(
    nn::Ctx& c, int v, int l, int p, int m, const Layer& layer, const ResidualBlocks& rb,
    const DecodeOut* out, const BlockTables* bt, const float* part, const float* y2, float* hid,
    const float* base, const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
    bool history, bool record_taps, int& tap, const int64_t* pos_dev, const uint64_t* tree_mask_dev,
    const int8_t* pos_delta_dev, const dense::WorkspaceBytes& dense_wb, float* msgs_buf,
    float* proj_out, float* y, const PagedSlotBind* paged_slot) {
    auto attn_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const int slot_id = paged_slot != nullptr ? paged_slot->slot_id : 0;
    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    const int h = arch_.hidden;
    const int q_dim = arch_.q_dim();
    const int kv_dim = arch_.kv_dim();
    const int r_rows = arch_.proj_rows(layer.full);
    const bool is_tap = (tap < 3 && v == arch_.tap_visits[static_cast<std::size_t>(tap)]);

    if (!arch_.is_prod()) {
        auto blas_ws = c.alloc_ws(blas_ws_bytes(arch_));
        auto xin = c.alloc<uint16_t>(3 * m, h);
        auto mixf = msgs ? c.alloc<float>(3 * m, h) : nn::Tensor<float>{};
        auto attn_out = c.alloc<uint16_t>(m, q_dim);
        auto proj_bf16 = c.alloc<uint16_t>(m, r_rows);
        auto tmp_k = c.alloc<uint16_t>(m, kv_dim);
        auto tmp_v = c.alloc<uint16_t>(m, kv_dim);
        auto q_bf16 = c.alloc<uint16_t>(m, q_dim);
        auto rel_bf16 = c.alloc<uint16_t>(m, arch_.q_heads * arch_.d_rel);
        auto wo_bf16 = c.alloc<uint16_t>(m, h);

        if (msgs) {
            if (!c.is_measuring()) {
                dense::Mix msg_mix = make_msg_mix(arch_, m, l, p, rb, bt, part, y2, prev_mlp_edit,
                                                  weights_->message_queries, msgs_buf, write);
                const float* attn_q = l > 0 ? layer.attn_query : nullptr;
                const int attn_nq = l > 0 ? layer.attn_query_count : 1;
                float* partial_out = hid != base ? hid : nullptr;
                dense::Mix ap = make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu],
                                              base, write, prev_mlp_edit, partial_out, attn_q,
                                              attn_nq, nullptr, nullptr, mixf.data);
                if (is_tap && record_taps && out != nullptr && out->taps != nullptr) {
                    ap.new_bf16 = out->taps + static_cast<std::size_t>(tap) * h;
                    ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * h;
                }
                dyn::mix_pair(ap, msg_mix, h, c.stream);
            }
            const std::size_t slab = static_cast<std::size_t>(m) * static_cast<std::size_t>(h);
            dense::GateRows grows{};
            for (int g = 0; g < 3; ++g) {
                grows.h[g] = mixf.data + (layer.full ? static_cast<std::size_t>(g) : 0u) * slab;
                grows.msg[g] = msgs_buf + static_cast<std::size_t>(g) * slab;
            }
            run_prefill_gates(c, arch_, grows, 3, m, layer.qkv_gate_down, layer.qkv_gate_forget,
                              layer.qkv_gate_gain, layer.attn_norm3, xin.data, blas_ws, p_cfg,
                              cfg_.facts.sms);
        } else if (!c.is_measuring()) {
            const float* attn_q = l > 0 ? layer.attn_query : nullptr;
            const int attn_nq = l > 0 ? layer.attn_query_count : 1;
            float* partial_out = hid != base ? hid : nullptr;
            dense::Mix ap = make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base,
                                          write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                          layer.attn_norm3, xin.data, nullptr);
            if (is_tap && record_taps && out != nullptr && out->taps != nullptr) {
                ap.new_bf16 = out->taps + static_cast<std::size_t>(tap) * h;
                ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * h;
            }
            dyn::mix(ap, h, c.stream);
        }
        if (is_tap) ++tap;

        const bool single = !layer.full && !msgs;
        const auto wproj_parts = make_wproj_parts(arch_);
        const DensePart single_part{0, r_rows, 0};
        const int n_parts = single ? 1 : (layer.full ? 5 : 3);
        run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj_bf16.data, r_rows, m,
                          single ? &single_part : wproj_parts.data(), n_parts, !single,
                          blas_ws.data, blas_ws.bytes);
        if (!c.is_measuring()) {
            dense::cast_bf16_to_f32(proj_bf16.data, static_cast<std::size_t>(m) * r_rows, proj_out,
                                    c.stream);
            if (paged_slot != nullptr && layer.full) {
                const int fi = arch_.full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                dyn::AttnPagedStepArgs dp{};
                dp.proj = proj_out;
                dp.slots_dev = paged_slot->slots_dev;
                dp.bucket_slots = 1;
                dp.max_rows = 1;
                dp.q_scale = layer.q_scale;
                dp.r_scale = layer.r_scale;
                dp.rel_proj = layer.rel_proj;
                dp.k_conv = layer.k_static;
                dp.v_conv = layer.v_static;
                dp.conv_k_state_base = state_->conv_k_at(v, 0);
                dp.conv_v_state_base = state_->conv_v_at(v, 0);
                dp.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
                dp.k_cache = state_->k_full[fiu];
                dp.v_cache = state_->v_full[fiu];
                dp.k_page_stride_bytes = state_->k_page_stride_bytes;
                dp.v_page_stride_bytes = state_->v_page_stride_bytes;
                dp.k_sink_base = state_->k_sink_at(fi, 0);
                dp.v_sink_base = state_->v_sink_at(fi, 0);
                dp.sink_slot_stride_elems = state_->seal_sink_slot_stride_elems;
                dp.k_win_base = state_->k_win_at(fi, 0);
                dp.v_win_base = state_->v_win_at(fi, 0);
                dp.win_slot_stride_elems = state_->seal_win_slot_stride_elems;
                dp.block_tables = state_->dev_block_tables;
                dp.max_pages_per_slot = state_->max_pages_per_slot;
                dp.format = state_->kv_format;
                dp.full = true;
                dp.log_scaling = true;
                dp.read_only_verify = false;
                dp.tmp_k = tmp_k.data;
                dp.tmp_v = tmp_v.data;
                dp.out_bf16 = attn_out.data;
                dp.arch = arch_;
                dyn::attn_decode_paged(dp, c.stream);
            } else {
                dyn::AttnPrepArgs ap{};
                ap.proj = proj_out;
                ap.proj_is_f32 = true;
                ap.proj_ld = r_rows;
                ap.tokens = m;
                ap.pos_dev = pos_dev;
                ap.pos_delta = pos_delta_dev;
                ap.tree_mask = tree_mask_dev;
                ap.full = layer.full;
                ap.log_scaling = layer.full;
                ap.update_conv_state = true;
                ap.q_scale = layer.q_scale;
                ap.r_scale = layer.r_scale;
                ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
                ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
                ap.conv_k_state = state_->conv_k_at(v, slot_id);
                ap.conv_v_state = state_->conv_v_at(v, slot_id);
                ap.q_out = q_bf16.data;
                ap.rel_out = rel_bf16.data;
                ap.k_out = tmp_k.data;
                ap.v_out = tmp_v.data;
                ap.arch = arch_;
                dyn::attn_prep(ap, c.stream);

                dyn::AttnEvalArgs ea{};
                ea.q_bf16 = q_bf16.data;
                ea.rel_bf16 = rel_bf16.data;
                ea.rel_proj = layer.rel_proj;
                ea.proj = proj_out;
                ea.proj_is_f32 = true;
                ea.proj_ld = r_rows;
                ea.tokens = m;
                ea.pos_dev = pos_dev;
                ea.pos_delta = pos_delta_dev;
                ea.tree_mask = tree_mask_dev;
                ea.full = layer.full;
                ea.cur_k_bf16 = tmp_k.data;
                ea.cur_v_bf16 = tmp_v.data;
                ea.out_bf16 = attn_out.data;
                ea.arch = arch_;
                if (layer.full) {
                    const int fi = arch_.full_index[vu];
                    const auto fiu = static_cast<std::size_t>(fi);
                    dyn::attn_pack_kv(state_->kv_format, tmp_k.data, tmp_v.data, m, 0, pos_dev,
                                      state_->k_full[fiu], state_->v_full[fiu],
                                      state_->k_sink_at(fi, slot_id), state_->v_sink_at(fi, slot_id),
                                      state_->k_win_at(fi, slot_id), state_->v_win_at(fi, slot_id),
                                      arch_, c.stream);
                    ea.format = state_->kv_format;
                    ea.k_cache = state_->k_full[fiu];
                    ea.v_cache = state_->v_full[fiu];
                    ea.k_sink = state_->k_sink_at(fi, slot_id);
                    ea.v_sink = state_->v_sink_at(fi, slot_id);
                    ea.k_win = state_->k_win_at(fi, slot_id);
                    ea.v_win = state_->v_win_at(fi, slot_id);
                    dyn::attn_eval(ea, c.stream);
                } else {
                    const int ri = arch_.ring_index[vu];
                    uint16_t* kr = state_->k_ring_at(ri, slot_id);
                    uint16_t* vr = state_->v_ring_at(ri, slot_id);
                    int64_t* rp = state_->ring_pos_at(ri, slot_id);
                    ea.format = kv::Format::bf16;
                    ea.k_cache = kr;
                    ea.v_cache = vr;
                    ea.ring_pos = rp;
                    dyn::attn_eval(ea, c.stream);
                    dyn::attn_ring_update(tmp_k.data, tmp_v.data, 0, pos_dev, m, kr, vr, rp, arch_,
                                          c.stream);
                }
            }
        }

        const DensePart wo_part{0, h, 0};
        run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_bf16.data, h, m, &wo_part, 1, false,
                          blas_ws.data, blas_ws.bytes);
        if (!c.is_measuring()) {
            dyn::static_conv_decode(wo_bf16.data, m, h, layer.attn_conv,
                                    state_->conv_attn_at(v, slot_id), y,
                                    history ? (out->hist_attn + vu * m * h) : nullptr,
                                    tree_mask_dev, c.stream);
        }
        return;
    }

    auto xin = c.alloc<uint16_t>(3 * m, k_hidden);
    auto mixf = msgs ? c.alloc<float>(3 * m, k_hidden) : nn::Tensor<float>{};
    auto d_ws_buf = msgs ? c.alloc_ws(dense_wb.scratch_bytes) : nn::Workspace{};
    auto attn_out = c.alloc<uint16_t>(m, k_q_heads * k_head_dim);

    if (!c.is_measuring()) {
        dense::Mix msg_mix{};
        if (msgs) {
            msg_mix = make_msg_mix(arch_, m, l, p, rb, bt, part, y2, prev_mlp_edit,
                                   weights_->message_queries, msgs_buf, write);
        }

        const float* attn_q = l > 0 ? layer.attn_query : nullptr;
        const int attn_nq = l > 0 ? layer.attn_query_count : 1;
        float* partial_out = hid != base ? hid : nullptr;

        dense::Mix ap =
            msgs ? make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                 prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                                 mixf.data)
                 : make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                 prev_mlp_edit, partial_out, attn_q, attn_nq, layer.attn_norm3,
                                 xin.data, nullptr);

        if (is_tap && record_taps && out != nullptr && out->taps != nullptr) {
            ap.new_bf16 = out->taps + static_cast<std::size_t>(tap) * k_hidden;
            ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
        }

        if (msgs) {
            dense::Gates g{};
            g.h = mixf.data;
            g.h_shared = !layer.full;
            g.msg = msgs_buf;
            g.num_gates = 3;
            g.m = m;
            set_gate_weights(g, layer.qkv_gate_down, layer.qkv_gate_forget, layer.qkv_gate_gain);
            g.norm_w = layer.attn_norm3;
            g.out_bf16 = xin.data;
            g.workspace = dense::Workspace{d_ws_buf.data, d_ws_buf.bytes, scratch_->dense_counters,
                                           scratch_->dense_counter_bytes};
            dense::mix_pair_gates(ap, msg_mix, g, cfg_.facts, p_cfg, c.stream);
        } else {
            dense::mix(ap, p_cfg, c.stream);
        }

        const bool single = !layer.full && !msgs;
        const int* segs =
            layer.full ? seg_full_ : (single ? seg_sliding_single_ : seg_sliding_multi_);
        dense::proj(xin.data, m, layer.wproj, segs, num_segs(layer.full), proj_out, cfg_.facts,
                    p_cfg, c.stream);
    }
    if (is_tap) ++tap;

    if (paged_slot != nullptr && layer.full) {
        if (!c.is_measuring()) {
            attn::DecodePaged dp{};
            dp.proj = proj_out;
            dp.slots_dev = paged_slot->slots_dev;
            dp.bucket_slots = 1;
            dp.max_rows = 1;
            dp.q_scale = layer.q_scale;
            dp.r_scale = layer.r_scale;
            dp.rel_proj = layer.rel_proj;
            dp.k_conv = layer.k_static;
            dp.v_conv = layer.v_static;
            dp.conv_k_state_base = state_->conv_k_at(v, 0);
            dp.conv_v_state_base = state_->conv_v_at(v, 0);
            dp.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
            dp.block_tables = state_->dev_block_tables;
            dp.max_pages_per_slot = state_->max_pages_per_slot;
            dp.read_only_verify = false;
            dp.out = attn_out.data;
            bind_full_decode_paged(dp, *state_, k_full_index[vu], false);
            attn::decode_paged(dp, cfg_.facts, p_cfg, c.stream);
        }
    } else {
        nn::Attention attn_mod{};
        attn_mod.facts = &cfg_.facts;
        attn_mod.paths = &p_cfg;
        attn_mod.max_ctx_tokens =
            layer.full ? (cfg_.max_ctx_tokens > 0 ? cfg_.max_ctx_tokens : state_->cap_ctx_tokens)
                       : k_window;
        attn_mod.window = layer.full ? 0 : k_window;
        attn_mod.log_scaling = layer.full;

        attn::Decode a{};
        a.proj = proj_out;
        a.m = m;
        a.q_scale = layer.q_scale;
        a.r_scale = layer.r_scale;
        a.rel_proj = layer.rel_proj;
        a.conv_k_state = state_->conv_k_at(v, slot_id);
        a.conv_v_state = state_->conv_v_at(v, slot_id);
        a.pos = pos_dev;
        a.tree_mask = tree_mask_dev;
        a.pos_delta = pos_delta_dev;
        a.out = attn_out.data;

        nn::KvView kv_view{};
        if (layer.full) {
            const int fi = k_full_index[vu];
            a.k_conv = layer.k_static;
            a.v_conv = layer.v_static;
            kv_view = nn::KvView::from_cache(state_->kv_cache_view(), fi);
            kv_view.capacity_rows = attn_mod.max_ctx_tokens;
        } else {
            const int ri = k_ring_index[vu];
            a.k_conv = layer.k_conv;
            a.v_conv = layer.v_conv;
            kv_view.k = state_->k_ring_at(ri, slot_id);
            kv_view.v = state_->v_ring_at(ri, slot_id);
            kv_view.kpos = state_->ring_pos_at(ri, slot_id);
            kv_view.format = kv::Format::bf16;
            kv_view.capacity_rows = k_window;
            kv_view.window = k_window;
        }

        uint32_t* attn_ctrs = c.is_measuring() ? measure_counter_sentinel() : scratch_->attn_counters;
        const std::size_t attn_ctr_b = c.is_measuring() ? 256 : scratch_->attn_counter_bytes;
        attn_mod.decode(c, a, kv_view, attn_ctrs, attn_ctr_b);
    }

    if (!c.is_measuring()) {
        if (tree_mask_dev != nullptr) {
            dense::proj_conv_tree(attn_out.data, m, layer.wo, layer.attn_conv,
                                  state_->conv_attn_at(v, slot_id), y,
                                  history ? (out->hist_attn + vu * m * k_hidden) : nullptr,
                                  tree_mask_dev, cfg_.facts, p_cfg, c.stream);
        } else {
            dense::proj_conv(attn_out.data, m, layer.wo, layer.attn_conv,
                             state_->conv_attn_at(v, slot_id), y,
                             history ? (out->hist_attn + vu * m * k_hidden) : nullptr, cfg_.facts,
                             p_cfg, c.stream);
        }
    }
}

void Inkling2Runtime::decode_visit_moe(nn::Ctx& c, int v, int m, int r_rows, const Layer& layer,
                                       const DecodeOut* out, const BlockTables* bt,
                                       const float* hid, bool boundary, bool msgs, bool history,
                                       const uint64_t* tree_mask_dev,
                                       const dense::WorkspaceBytes& dense_wb,
                                       const float* msgs_buf, const float* proj_out,
                                       const float* y, float* part, float* y2, int slot_id) {
    auto mlp_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    const int h = arch_.hidden;
    const int kv_dim = arch_.kv_dim();
    const std::size_t slab = static_cast<std::size_t>(m) * static_cast<std::size_t>(h);
    auto xm = c.alloc<__nv_bfloat16>(m, h);
    auto mixm = msgs ? c.alloc<float>(m, h) : nn::Tensor<float>{};
    auto idx = c.alloc<int32_t>(m, arch_.top_k);
    auto wts = c.alloc<float>(m, arch_.top_k);

    if (!arch_.is_prod()) {
        auto rt_scope = c.scope();
        auto blas_ws = c.alloc_ws(blas_ws_bytes(arch_));
        auto router_logits = c.alloc<float>(m, arch_.experts);
        auto moe_sum = c.alloc<__nv_bfloat16>(m, h);
        const float* mbase = boundary ? nullptr : hid;
        if (msgs) {
            if (!c.is_measuring()) {
                dense::Mix mp = make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase,
                                              y, edit_.attn_at(v), part, layer.mlp_query, 1,
                                              nullptr, nullptr, mixm.data);
                if (history) {
                    mp.copies[0] = dense::MixRowCopy{proj_out + arch_.seg_begin_of(Seg::k), r_rows,
                                                     out->hist_k + vu * m * kv_dim, kv_dim, kv_dim};
                    mp.copies[1] = dense::MixRowCopy{proj_out + arch_.seg_begin_of(Seg::v), r_rows,
                                                     out->hist_v + vu * m * kv_dim, kv_dim, kv_dim};
                }
                dyn::mix(mp, h, c.stream);
            }
            dense::GateRows grows{};
            grows.h[0] = mixm.data;
            grows.msg[0] = msgs_buf + 3 * slab;
            run_prefill_gates(c, arch_, grows, 1, m, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                              layer.mlp1_gate_gain, layer.mlp_norm,
                              reinterpret_cast<uint16_t*>(xm.data), blas_ws, p_cfg, cfg_.facts.sms);
        } else if (!c.is_measuring()) {
            dense::Mix mp = make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                          edit_.attn_at(v), part, layer.mlp_query, 1,
                                          layer.mlp_norm, xm.data, nullptr);
            if (history) {
                mp.copies[0] = dense::MixRowCopy{proj_out + arch_.seg_begin_of(Seg::k), r_rows,
                                                 out->hist_k + vu * m * kv_dim, kv_dim, kv_dim};
                mp.copies[1] = dense::MixRowCopy{proj_out + arch_.seg_begin_of(Seg::v), r_rows,
                                                 out->hist_v + vu * m * kv_dim, kv_dim, kv_dim};
            }
            dyn::mix(mp, h, c.stream);
        }
        if (!c.is_measuring()) {
            blas::bf16_gemm(xm.data, h, layer.router_bf16, h, router_logits.data, arch_.experts,
                            true, m, arch_.experts, h, blas_ws.data, blas_ws.bytes, c.stream,
                            p_cfg.prefill_gemm, cfg_.facts.sms);
        }
        nn::MoE moe_mod{};
        moe_mod.experts = layer.experts;
        moe_mod.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
        moe_mod.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
        moe_mod.router_bias = layer.router_bias;
        moe_mod.facts = &cfg_.facts;
        moe_mod.paths = &p_cfg;
        moe_mod.shape = nn::moe_shape(cfg_.model);
        moe_mod.blas_workspace_bytes = blas_ws_bytes(arch_);
        moe_mod.prefill(c, xm, router_logits.data, moe_sum);
        if (!c.is_measuring()) {
            dyn::static_conv_decode(reinterpret_cast<const uint16_t*>(moe_sum.data), m, h,
                                    layer.mlp_conv, state_->conv_mlp_at(v, slot_id), y2,
                                    history ? (out->hist_mlp + vu * m * h) : nullptr,
                                    tree_mask_dev, c.stream);
        }
        return;
    }
    {
        auto rt_scope = c.scope();
        auto d_ws_buf = c.alloc_ws(dense_wb.scratch_bytes);
        if (!c.is_measuring()) {
            const float* mbase = boundary ? nullptr : hid;
            dense::Mix mp =
                msgs ? make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                     edit_.attn_at(v), part, layer.mlp_query, 1, nullptr, nullptr,
                                     mixm.data)
                     : make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                     edit_.attn_at(v), part, layer.mlp_query, 1, layer.mlp_norm,
                                     xm.data, nullptr);
            if (history) {
                mp.copies[0] = dense::MixRowCopy{proj_out + k_seg_begin[seg_index(Seg::k)], r_rows,
                                                 out->hist_k + vu * m * k_kv_dim, k_kv_dim,
                                                 k_kv_dim};
                mp.copies[1] = dense::MixRowCopy{proj_out + k_seg_begin[seg_index(Seg::v)], r_rows,
                                                 out->hist_v + vu * m * k_kv_dim, k_kv_dim,
                                                 k_kv_dim};
            }
            dense::Workspace dws{d_ws_buf.data, d_ws_buf.bytes, scratch_->dense_counters,
                                 scratch_->dense_counter_bytes};
            dense::Router rt{};
            rt.x_bf16 = xm.data;
            rt.m = m;
            rt.w_bf16 = layer.router_bf16;
            rt.bias = layer.router_bias;
            rt.idx = idx.data;
            rt.wts = wts.data;
            rt.workspace = dws;

            if (msgs) {
                dense::Gates g{};
                g.h = mixm.data;
                g.h_shared = false;
                g.msg = msgs_buf + 3 * slab;
                g.num_gates = 1;
                g.m = m;
                set_gate_weights(g, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                                 layer.mlp1_gate_gain);
                g.norm_w = layer.mlp_norm;
                g.out_bf16 = xm.data;
                g.workspace = dws;
                dense::mix_gate_router(mp, g, rt, cfg_.facts, p_cfg, c.stream);
            } else {
                dense::mix_router(mp, rt, cfg_.facts, p_cfg, c.stream);
            }
        }
    }

    nn::MoE moe_mod{};
    moe_mod.experts = layer.experts;
    moe_mod.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
    moe_mod.facts = &cfg_.facts;
    moe_mod.paths = &p_cfg;
    moe_mod.shape = nn::moe_shape(cfg_.model);
    moe::Workspace mws{};
    mws.counters = c.is_measuring() ? measure_counter_sentinel() : scratch_->moe_counters;
    mws.counter_bytes = c.is_measuring() ? 256 : scratch_->moe_counter_bytes;
    moe_mod.decode(c, xm, idx.data, wts.data, layer.mlp_conv, state_->conv_mlp_at(v, slot_id), y2,
                   (!c.is_measuring() && history) ? (out->hist_mlp + vu * m * h) : nullptr,
                   tree_mask_dev, mws);
}

void Inkling2Runtime::decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                                  const int64_t* pos_dev, bool history, bool record_taps,
                                  const uint64_t* tree_mask_dev, const int8_t* pos_delta_dev,
                                  bool emit_logits, const PagedSlotBind* paged_slot) {
    SEPPIA_CHECK(m >= 1 && m <= 8, "inkling2::decode_pass: invalid m");
    const int h = arch_.hidden;
    const ResidualBlocks rb = alloc_residual_blocks(c, m, arch_);
    auto part = c.alloc<float>(m, h);
    auto y2 = c.alloc<float>(m, h);

    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    const auto dense_wb = dense::workspace_bytes(cfg_.facts, p_cfg, m);
    const int slot_id = paged_slot != nullptr ? paged_slot->slot_id : 0;

    if (!c.is_measuring()) {
        if (paged_slot != nullptr) {
            attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                     paged_slot->slots_dev, 1, c.stream);
        } else if (kv::is_sealed(state_->kv_format) && arch_.is_prod()) {
            attn::SealStep ss{};
            ss.format = state_->kv_format;
            ss.pos = pos_dev;
            ss.m = m;
            for (int fi = 0; fi < k_full_visits; ++fi) {
                const auto fiu = static_cast<std::size_t>(fi);
                ss.k_cache[fi] = state_->k_full[fiu];
                ss.v_cache[fi] = state_->v_full[fiu];
                ss.aux_cache[fi] = state_->aux_full[fiu];
                ss.k_win[fi] = state_->k_win_at(fi);
                ss.v_win[fi] = state_->v_win_at(fi);
            }
            attn::seal_step(ss, c.stream);
        }
        const int64_t* const tok_dev =
            paged_slot != nullptr ? paged_slot->token_dev : scratch_->token_dev;
        dense::embed(tok_dev, m, weights_->embed, weights_->embed_norm, rb.b0, p_cfg, c.stream);
    }

    int prev_v = -1;
    int tap = 0;
    const int blk = std::max(1, arch_.block_layers);

    for (int v = 0; v < arch_.visits; ++v) {
        auto v_scope = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = arch_.visit_plan[vu].layer;
        const int p = arch_.visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % blk == 0);

        auto [hid, base, write] = visit_inputs(arch_, rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};

        auto msgs_buf = msgs ? c.alloc<float>(4 * m, h) : nn::Tensor<float>{};
        const int r_rows = arch_.proj_rows(layer.full);
        auto proj_out = c.alloc<float>(m, r_rows);
        auto y = c.alloc<float>(m, h);

        decode_visit_attn(c, v, l, p, m, layer, rb, out, bt, part.data, y2.data, hid, base, write,
                          prev_mlp_edit, msgs, history, record_taps, tap, pos_dev, tree_mask_dev,
                          pos_delta_dev, dense_wb, msgs_buf.data, proj_out.data, y.data,
                          paged_slot);
        decode_visit_moe(c, v, m, r_rows, layer, out, bt, hid, boundary, msgs, history,
                         tree_mask_dev, dense_wb, msgs_buf.data, proj_out.data, y.data, part.data,
                         y2.data, slot_id);
        prev_v = v;
    }

    if (!c.is_measuring()) {
        dense::Mix fp = make_mix_args(m, bt->final_blocks_dev, 4, part.data, y2.data,
                                      edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                      weights_->final_norm, out->xf, nullptr);
        if (record_taps && out->taps != nullptr) {
            fp.out_copy = out->taps + static_cast<std::size_t>(tap) * h;
            fp.out_copy_stride = static_cast<int64_t>(k_num_taps) * h;
        }
        if (arch_.is_prod()) {
            dense::mix(fp, p_cfg, c.stream);
        } else {
            dyn::mix(fp, h, c.stream);
        }
    }
    if (emit_logits) {
        if (arch_.is_prod()) {
            if (!c.is_measuring()) {
                dense::head(out->xf, m, weights_->unembed, out->logits, cfg_.facts, p_cfg,
                            c.stream);
            }
        } else {
            emit_dyn_head(c, c.is_measuring() ? nullptr : out->xf, m,
                          c.is_measuring() ? nullptr : out->logits);
        }
    }
}

void Inkling2Runtime::emit_batch_head_and_commit(nn::Ctx& c, const BatchRequest& req,
                                                 const StepGraphKey& key,
                                                 const uint16_t* xf_dev) {
    const int B = key.bucket_slots;
    const int R = key.rows;
    const bool is_spec = key.is_spec;
    const bool sealed = kv::is_sealed(state_->kv_format);
    const gpu::Paths& paths = cfg_.profile.precision.paths;
    gpu::Paths head_paths = paths;
    if (key.kind == StepKind::batch_multi) head_paths.pdl = gpu::PdlMode::off;

    const int requested_top_k = key.top_k;
    const int h = arch_.hidden;
    if (key.head == StepHeadKind::pruned_argmax) {
        auto head_scope = c.scope();
        auto argmax_ids = c.alloc<int32_t>(R, 1);
        if (!c.is_measuring()) {
            constexpr int k_strip_rows = head::pruned::k_max_rows;
            for (int row = 0; row < R; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, R - row);
                head::pruned::argmax(
                    xf_dev + static_cast<std::size_t>(row) * static_cast<std::size_t>(h),
                    chunk_rows, pruned_unembed_.weights, pruned_unembed_.index,
                    argmax_ids.data + row, pruned_unembed_.ws, c.stream, nullptr, k_logit_softcap);
            }
            state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
        }
    } else if (key.head == StepHeadKind::pruned_topk) {
        auto head_scope = c.scope();
        auto topk_ids = c.alloc<int32_t>(R, requested_top_k);
        auto topk_vals = c.alloc<float>(R, requested_top_k);
        if (!c.is_measuring()) {
            constexpr int k_strip_rows = head::pruned::k_max_rows;
            for (int row = 0; row < R; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, R - row);
                const std::size_t topk_offset =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(requested_top_k);
                head::pruned::topk(
                    xf_dev + static_cast<std::size_t>(row) * static_cast<std::size_t>(h),
                    chunk_rows, requested_top_k, pruned_unembed_.weights, pruned_unembed_.index,
                    topk_ids.data + topk_offset, topk_vals.data + topk_offset, pruned_unembed_.ws,
                    c.stream, nullptr, true);
            }
            state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data, requested_top_k,
                                                   req, c.stream);
        }
    } else if (key.head == StepHeadKind::s8tc_q6k_topk) {
        auto head_scope = c.scope();
        auto topk_ws = c.alloc_ws(dense::s8tc_q6k_topk_scratch_bytes(
            R, weights_->unembed.cols, arch_.vocab_unpadded, requested_top_k));
        if (requested_top_k == 1) {
            auto argmax_ids = c.alloc<int32_t>(R, 1);
            if (!c.is_measuring()) {
                dense::s8tc_q6k_topk(xf_dev, R, weights_->unembed, arch_.vocab_unpadded, 1,
                                     argmax_ids.data, nullptr, topk_ws.data, topk_ws.bytes,
                                     cfg_.facts, head_paths, c.stream);
                state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
            }
        } else {
            auto topk_ids = c.alloc<int32_t>(R, requested_top_k);
            auto topk_vals = c.alloc<float>(R, requested_top_k);
            if (!c.is_measuring()) {
                dense::s8tc_q6k_topk(xf_dev, R, weights_->unembed, arch_.vocab_unpadded,
                                     requested_top_k, topk_ids.data, topk_vals.data, topk_ws.data,
                                     topk_ws.bytes, cfg_.facts, head_paths, c.stream);
                state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data,
                                                       requested_top_k, req, c.stream);
            }
        }
    } else if (!arch_.is_prod()) {
        emit_dyn_head(c, xf_dev, R, state_->dev_batch_logits);
        if (!c.is_measuring()) {
            state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits,
                                                        arch_.logits_stride, req, c.stream,
                                                        key.has_modifiers);
        }
    } else if (!c.is_measuring()) {
        for (int row = 0; row < R; row += dense::k_max_decode_m) {
            const int chunk_rows = std::min(dense::k_max_decode_m, R - row);
            dense::head(xf_dev + static_cast<std::size_t>(row) * static_cast<std::size_t>(h),
                        chunk_rows, weights_->unembed,
                        state_->dev_batch_logits +
                            static_cast<std::size_t>(row) *
                                static_cast<std::size_t>(arch_.logits_stride),
                        cfg_.facts, head_paths, c.stream);
        }
        state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, arch_.logits_stride,
                                                    req, c.stream, key.has_modifiers);
    }

    if (c.is_measuring()) return;

    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const int32_t* const accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev();
    if (is_spec) {
        for (int v = 0; v < arch_.visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            dense::conv_state_commit_slots(state_->batch_conv_attn_stash[vu], h, h,
                                           state_->conv_attn_at(v, 0),
                                           state_->conv_h_slot_stride_elems, slots_dev,
                                           accepted_dev, B, c.stream);
            dense::conv_state_commit_slots(state_->batch_conv_mlp_stash[vu], h, h,
                                           state_->conv_mlp_at(v, 0),
                                           state_->conv_h_slot_stride_elems, slots_dev,
                                           accepted_dev, B, c.stream);
        }
        if (!arch_.is_prod()) {
            dyn::commit_conv_kv_slots(arch_.visits, state_->batch_stash_max_rows, slots_dev,
                                      accepted_dev, B, state_->batch_conv_k_stash,
                                      state_->batch_conv_v_stash, state_->conv_k_at(0, 0),
                                      state_->conv_v_at(0, 0), state_->conv_kv_slot_stride_elems,
                                      arch_.kv_dim(), c.stream);
            dyn::commit_sliding_slots(arch_.sliding_visits, state_->batch_stash_max_rows, slots_dev,
                                      accepted_dev, B, state_->batch_sliding_kv_stash,
                                      state_->k_ring_at(0, 0), state_->v_ring_at(0, 0),
                                      state_->ring_pos_at(0, 0), state_->ring_slot_stride_elems,
                                      state_->ring_pos_slot_stride_elems, arch_, c.stream);
            std::array<void*, k_max_visits> ks{};
            std::array<void*, k_max_visits> vs{};
            std::array<void*, k_max_visits> ksn{};
            std::array<void*, k_max_visits> vsn{};
            std::array<void*, k_max_visits> kwn{};
            std::array<void*, k_max_visits> vwn{};
            for (int f = 0; f < arch_.full_visits; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                ks[fi] = state_->k_full[fi];
                vs[fi] = state_->v_full[fi];
                ksn[fi] = state_->k_sink_at(f, 0);
                vsn[fi] = state_->v_sink_at(f, 0);
                kwn[fi] = state_->k_win_at(f, 0);
                vwn[fi] = state_->v_win_at(f, 0);
            }
            dyn::commit_full_kv_slots(state_->kv_format, arch_.full_visits,
                                      state_->batch_stash_max_rows, slots_dev, accepted_dev, B,
                                      state_->dev_block_tables, state_->max_pages_per_slot,
                                      state_->batch_full_kv_stash, ks.data(), vs.data(),
                                      state_->k_page_stride_bytes, state_->v_page_stride_bytes,
                                      ksn.data(), vsn.data(), state_->seal_sink_slot_stride_elems,
                                      kwn.data(), vwn.data(), state_->seal_win_slot_stride_elems,
                                      arch_, c.stream);
            return;
        }
        attn::CommitConvKvSlots ck{};
        ck.num_visits = k_visits;
        ck.max_rows = state_->batch_stash_max_rows;
        ck.slots_dev = slots_dev;
        ck.slot_accepted_dev = accepted_dev;
        ck.bucket_slots = B;
        ck.conv_k_stash_base = state_->batch_conv_k_stash;
        ck.conv_v_stash_base = state_->batch_conv_v_stash;
        ck.conv_k_state_base = state_->conv_k_at(0, 0);
        ck.conv_v_state_base = state_->conv_v_at(0, 0);
        ck.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
        attn::commit_conv_kv_slots(ck, c.stream);

        attn::CommitSlidingSlots cs{};
        cs.num_rings = k_sliding_visits;
        cs.max_rows = state_->batch_stash_max_rows;
        cs.slots_dev = slots_dev;
        cs.slot_accepted_dev = accepted_dev;
        cs.bucket_slots = B;
        cs.kv_stash_base = state_->batch_sliding_kv_stash;
        cs.k_ring_base = state_->k_ring_at(0, 0);
        cs.v_ring_base = state_->v_ring_at(0, 0);
        cs.kpos_base = state_->ring_pos_at(0, 0);
        cs.ring_slot_stride_bytes =
            state_->ring_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
        attn::commit_sliding_slots(cs, c.stream);

        attn::CommitFullKvSlots cf{};
        cf.format = state_->kv_format;
        cf.full_visits = k_full_visits;
        cf.max_rows = state_->batch_stash_max_rows;
        cf.slots_dev = slots_dev;
        cf.slot_accepted_dev = accepted_dev;
        cf.bucket_slots = B;
        cf.block_tables = state_->dev_block_tables;
        cf.max_pages_per_slot = state_->max_pages_per_slot;
        cf.kv_stash_base = state_->batch_full_kv_stash;
        cf.k_page_stride_bytes = state_->k_page_stride_bytes;
        cf.v_page_stride_bytes = state_->v_page_stride_bytes;
        cf.sink_slot_stride_bytes =
            state_->seal_sink_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
        cf.win_slot_stride_bytes =
            state_->seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            cf.k_cache[f] = state_->k_full[fi];
            cf.v_cache[f] = state_->v_full[fi];
            cf.k_sink_base[f] = state_->k_sink_at(f, 0);
            cf.v_sink_base[f] = state_->v_sink_at(f, 0);
            cf.k_win_base[f] = state_->k_win_at(f, 0);
            cf.v_win_base[f] = state_->v_win_at(f, 0);
        }
        attn::commit_full_kv_slots(cf, c.stream);
    }
    if (sealed && arch_.is_prod()) {
        attn::SealStepSlots ss{};
        ss.format = state_->kv_format;
        ss.full_visits = k_full_visits;
        ss.slots_dev = slots_dev;
        ss.slot_accepted_dev = accepted_dev;
        ss.bucket_slots = B;
        ss.block_tables = state_->dev_block_tables;
        ss.max_pages_per_slot = state_->max_pages_per_slot;
        ss.k_page_stride_bytes = state_->k_page_stride_bytes;
        ss.v_page_stride_bytes = state_->v_page_stride_bytes;
        ss.aux_page_stride_bytes = state_->aux_page_stride_bytes;
        ss.win_slot_stride_bytes =
            state_->seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ss.k_cache[f] = state_->k_full[fi];
            ss.v_cache[f] = state_->v_full[fi];
            ss.aux_cache[f] = state_->aux_full[fi];
            ss.k_win_base[f] = state_->k_win_at(f, 0);
            ss.v_win_base[f] = state_->v_win_at(f, 0);
        }
        attn::seal_step_slots(ss, c.stream);
    }
}

void Inkling2Runtime::emit_batch_multi(nn::Ctx& c, const BatchRequest& req,
                                       const StepGraphKey& key) {
    const int B = key.bucket_slots;
    const int R = key.rows;
    const bool is_spec = key.is_spec;
    const int h = arch_.hidden;
    const int q_dim = arch_.q_dim();
    const int kv_dim = arch_.kv_dim();
    const int blk = std::max(1, arch_.block_layers);
    const auto wproj_parts = make_wproj_parts(arch_);
    const int max_rows = std::max(state_->max_slots, state_->fitted_spec_verify_rows);
    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const BlockTables* const bt = c.is_measuring() ? nullptr : &state_->batch_tables;
    const gpu::Paths& paths = cfg_.profile.precision.paths;
    gpu::Paths no_pdl_paths = paths;
    no_pdl_paths.pdl = gpu::PdlMode::off;
    const bool use_fused_decode_ops = arch_.is_prod() && (R <= dense::k_max_decode_m);
    const auto dense_wb =
        use_fused_decode_ops ? dense::workspace_bytes(cfg_.facts, no_pdl_paths, R)
                             : dense::WorkspaceBytes{};

    if (!c.is_measuring()) {
        attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot, slots_dev, B,
                                 c.stream);
    }

    const ResidualBlocks rb = alloc_residual_blocks(c, std::max(R, max_rows), arch_);
    auto part = c.alloc<float>(R, h);
    auto y = c.alloc<float>(R, h);
    auto y2 = c.alloc<float>(R, h);
    auto blas_ws = c.alloc_ws(blas_ws_bytes(arch_));

    if (!c.is_measuring()) {
        dense::embed(state_->dev_batch_tokens, R, weights_->embed, weights_->embed_norm, rb.b0,
                     no_pdl_paths, c.stream);
    }

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < arch_.visits; ++v) {
        auto vsc = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = arch_.visit_plan[vu].layer;
        const int p = arch_.visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % blk == 0);
        auto [hid, base, write] = visit_inputs(arch_, rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};
        auto msgs_buf = msgs ? c.alloc<float>(4 * R, h) : nn::Tensor<float>{};

        {
            auto asc = c.scope();
            const std::size_t slab = static_cast<std::size_t>(R) * static_cast<std::size_t>(h);
            const float* attn_q = l > 0 ? layer.attn_query : nullptr;
            const int attn_nq = l > 0 ? layer.attn_query_count : 1;
            float* partial_out = hid != base ? hid : nullptr;
            const int r_rows = arch_.proj_rows(layer.full);
            const bool single = !layer.full && !msgs;
            auto proj_f32 = c.alloc<float>(R, r_rows);
            {
                auto psc = c.scope();
                auto xin = c.alloc<uint16_t>((single && !use_fused_decode_ops ? 1 : 3) * R, h);
                const bool is_tap =
                    (tap < 3 && v == arch_.tap_visits[static_cast<std::size_t>(tap)]);
                if (msgs && use_fused_decode_ops) {
                    auto mixf = c.alloc<float>(3 * R, h);
                    auto d_ws_buf = c.alloc_ws(dense_wb.scratch_bytes);
                    if (!c.is_measuring()) {
                        dense::Mix msg_mix =
                            make_msg_mix(arch_, R, l, p, rb, bt, part.data, y2.data, prev_mlp_edit,
                                         weights_->message_queries, msgs_buf.data, write);
                        dense::Mix ap = make_mix_args(
                            R, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                            prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                            mixf.data);
                        if (is_tap && key.record_taps && state_->dev_batch_taps != nullptr) {
                            ap.new_bf16 =
                                state_->dev_batch_taps + static_cast<std::size_t>(tap) * h;
                            ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * h;
                        }
                        dense::Gates g{};
                        g.h = mixf.data;
                        g.h_shared = !layer.full;
                        g.msg = msgs_buf.data;
                        g.num_gates = 3;
                        g.m = R;
                        set_gate_weights(g, layer.qkv_gate_down, layer.qkv_gate_forget,
                                         layer.qkv_gate_gain);
                        g.norm_w = layer.attn_norm3;
                        g.out_bf16 = xin.data;
                        g.workspace =
                            dense::Workspace{d_ws_buf.data, d_ws_buf.bytes, scratch_->dense_counters,
                                             scratch_->dense_counter_bytes};
                        dense::mix_pair_gates(ap, msg_mix, g, cfg_.facts, no_pdl_paths, c.stream);
                    }
                    if (is_tap) ++tap;
                } else {
                    if (msgs) {
                        auto mixf = c.alloc<float>(3 * R, h);
                        if (!c.is_measuring()) {
                            dense::Mix msg_mix =
                                make_msg_mix(arch_, R, l, p, rb, bt, part.data, y2.data,
                                             prev_mlp_edit, weights_->message_queries,
                                             msgs_buf.data, write);
                            dense::Mix attn_mix = make_mix_args(
                                R, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                                mixf.data);
                            if (arch_.is_prod()) {
                                dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, c.stream);
                            } else {
                                dyn::mix_pair(attn_mix, msg_mix, h, c.stream);
                            }
                        }
                        dense::GateRows grows{};
                        grows.h[0] = mixf.data;
                        grows.h[1] = layer.full ? (mixf.data + slab) : mixf.data;
                        grows.h[2] = layer.full ? (mixf.data + 2 * slab) : mixf.data;
                        grows.msg[0] = msgs_buf.data;
                        grows.msg[1] = msgs_buf.data + slab;
                        grows.msg[2] = msgs_buf.data + 2 * slab;
                        run_prefill_gates(c, arch_, grows, 3, R, layer.qkv_gate_down,
                                          layer.qkv_gate_forget, layer.qkv_gate_gain,
                                          layer.attn_norm3, xin.data, blas_ws, paths,
                                          cfg_.facts.sms);
                    } else if (!c.is_measuring()) {
                        dense::Mix ap = make_mix_args(
                            R, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                            prev_mlp_edit, partial_out, attn_q, attn_nq, layer.attn_norm3, xin.data,
                            nullptr);
                        if (use_fused_decode_ops) {
                            if (is_tap && key.record_taps && state_->dev_batch_taps != nullptr) {
                                ap.new_bf16 = state_->dev_batch_taps +
                                              static_cast<std::size_t>(tap) * h;
                                ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * h;
                            }
                            dense::mix(ap, no_pdl_paths, c.stream);
                        } else if (arch_.is_prod()) {
                            dense::block_residual_prefill(ap, c.stream);
                        } else {
                            dyn::mix(ap, h, c.stream);
                        }
                    }

                    if (is_tap) {
                        if (!use_fused_decode_ops && key.record_taps && !c.is_measuring() &&
                            state_->dev_batch_taps != nullptr) {
                            if (arch_.is_prod()) {
                                dense::store_tap(
                                    hid, R,
                                    state_->dev_batch_taps + static_cast<std::size_t>(tap) * h,
                                    static_cast<int64_t>(k_num_taps) * h, c.stream);
                            } else {
                                dyn::store_tap(
                                    hid, R, h,
                                    state_->dev_batch_taps + static_cast<std::size_t>(tap) * h,
                                    static_cast<int64_t>(k_num_taps) * h, c.stream);
                            }
                        }
                        ++tap;
                    }
                }

                if (use_fused_decode_ops) {
                    if (!c.is_measuring()) {
                        const int* segs = layer.full
                                              ? seg_full_
                                              : (single ? seg_sliding_single_ : seg_sliding_multi_);
                        dense::proj(xin.data, R, layer.wproj, segs, num_segs(layer.full),
                                    proj_f32.data, cfg_.facts, no_pdl_paths, c.stream);
                    }
                } else {
                    auto proj_bf16 = c.alloc<uint16_t>(R, r_rows);
                    const DensePart single_part{0, r_rows, 0};
                    const int n_parts = single ? 1 : (layer.full ? 5 : 3);
                    run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj_bf16.data,
                                      r_rows, R, single ? &single_part : wproj_parts.data(),
                                      n_parts, !single, blas_ws.data, blas_ws.bytes);
                    if (!c.is_measuring()) {
                        dense::cast_bf16_to_f32(
                            proj_bf16.data, static_cast<std::size_t>(R) * r_rows, proj_f32.data,
                            c.stream);
                    }
                }
            }

            auto attn_out = c.alloc<uint16_t>(R, q_dim);
            if (!arch_.is_prod()) {
                auto tmp_k = c.alloc<uint16_t>(R, kv_dim);
                auto tmp_v = c.alloc<uint16_t>(R, kv_dim);
                if (!c.is_measuring()) {
                    dyn::AttnPagedStepArgs dp{};
                    dp.proj = proj_f32.data;
                    dp.slots_dev = slots_dev;
                    dp.bucket_slots = B;
                    dp.max_rows = R;
                    dp.q_scale = layer.q_scale;
                    dp.r_scale = layer.r_scale;
                    dp.rel_proj = layer.rel_proj;
                    dp.k_conv = layer.full ? layer.k_static : layer.k_conv;
                    dp.v_conv = layer.full ? layer.v_static : layer.v_conv;
                    dp.conv_k_state_base = state_->conv_k_at(v, 0);
                    dp.conv_v_state_base = state_->conv_v_at(v, 0);
                    dp.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
                    dp.conv_k_stash = is_spec ? state_->conv_k_stash_at(v) : nullptr;
                    dp.conv_v_stash = is_spec ? state_->conv_v_stash_at(v) : nullptr;
                    dp.block_tables = state_->dev_block_tables;
                    dp.max_pages_per_slot = state_->max_pages_per_slot;
                    dp.read_only_verify = is_spec;
                    dp.tmp_k = tmp_k.data;
                    dp.tmp_v = tmp_v.data;
                    dp.out_bf16 = attn_out.data;
                    dp.arch = arch_;
                    if (layer.full) {
                        const int fi = arch_.full_index[vu];
                        const auto fiu = static_cast<std::size_t>(fi);
                        dp.k_cache = state_->k_full[fiu];
                        dp.v_cache = state_->v_full[fiu];
                        dp.k_page_stride_bytes = state_->k_page_stride_bytes;
                        dp.v_page_stride_bytes = state_->v_page_stride_bytes;
                        dp.k_sink_base = state_->k_sink_at(fi, 0);
                        dp.v_sink_base = state_->v_sink_at(fi, 0);
                        dp.sink_slot_stride_elems = state_->seal_sink_slot_stride_elems;
                        dp.k_win_base = state_->k_win_at(fi, 0);
                        dp.v_win_base = state_->v_win_at(fi, 0);
                        dp.win_slot_stride_elems = state_->seal_win_slot_stride_elems;
                        dp.kv_stash = is_spec ? state_->full_kv_stash_at(fi) : nullptr;
                        dp.format = state_->kv_format;
                        dp.full = true;
                        dp.log_scaling = true;
                    } else {
                        const int ri = arch_.ring_index[vu];
                        dp.k_cache = state_->k_ring_at(ri, 0);
                        dp.v_cache = state_->v_ring_at(ri, 0);
                        dp.ring_slot_stride_elems = state_->ring_slot_stride_elems;
                        dp.ring_pos_slot_stride_elems = state_->ring_pos_slot_stride_elems;
                        dp.kpos_base = state_->ring_pos_at(ri, 0);
                        dp.kv_stash = is_spec ? state_->sliding_kv_stash_at(ri) : nullptr;
                        dp.format = kv::Format::bf16;
                        dp.full = false;
                        dp.log_scaling = false;
                    }
                    dyn::attn_decode_paged(dp, c.stream);
                }
            } else if (!c.is_measuring()) {
                attn::DecodePaged dp{};
                dp.proj = proj_f32.data;
                dp.slots_dev = slots_dev;
                dp.bucket_slots = B;
                dp.max_rows = R;
                dp.q_scale = layer.q_scale;
                dp.r_scale = layer.r_scale;
                dp.rel_proj = layer.rel_proj;
                dp.k_conv = layer.full ? layer.k_static : layer.k_conv;
                dp.v_conv = layer.full ? layer.v_static : layer.v_conv;
                dp.conv_k_state_base = state_->conv_k_at(v, 0);
                dp.conv_v_state_base = state_->conv_v_at(v, 0);
                dp.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
                dp.conv_k_stash = is_spec ? state_->conv_k_stash_at(v) : nullptr;
                dp.conv_v_stash = is_spec ? state_->conv_v_stash_at(v) : nullptr;
                dp.block_tables = state_->dev_block_tables;
                dp.max_pages_per_slot = state_->max_pages_per_slot;
                dp.read_only_verify = is_spec;
                dp.out = attn_out.data;
                if (layer.full) {
                    bind_full_decode_paged(dp, *state_, k_full_index[vu], is_spec);
                } else {
                    const int ri = k_ring_index[vu];
                    dp.k_cache = state_->k_ring_at(ri, 0);
                    dp.v_cache = state_->v_ring_at(ri, 0);
                    dp.ring_slot_stride_bytes =
                        state_->ring_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
                    dp.kpos_base = state_->ring_pos_at(ri, 0);
                    dp.kv_stash = is_spec ? state_->sliding_kv_stash_at(ri) : nullptr;
                    dp.format = kv::Format::bf16;
                    dp.window = k_window;
                    dp.log_scaling = false;
                }
                attn::decode_paged(dp, cfg_.facts, no_pdl_paths, c.stream);
            }

            uint16_t* const attn_stash_ptr =
                vu < state_->batch_conv_attn_stash.size() ? state_->batch_conv_attn_stash[vu]
                                                          : nullptr;
            nn::Tensor<uint16_t> wo_out =
                is_spec ? nn::Tensor<uint16_t>{attn_stash_ptr, R, h} : c.alloc<uint16_t>(R, h);
            const DensePart wo_part{0, h, 0};
            run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_out.data, h, R, &wo_part, 1, false,
                              blas_ws.data, blas_ws.bytes);
            if (!c.is_measuring()) {
                dense::static_conv_slots(wo_out.data, h, h, layer.attn_conv,
                                         state_->conv_attn_at(v, 0),
                                         state_->conv_h_slot_stride_elems, slots_dev, B, !is_spec,
                                         y.data, c.stream);
            }
        }

        {
            auto msc = c.scope();
            const std::size_t slab = static_cast<std::size_t>(R) * static_cast<std::size_t>(h);
            auto xm = c.alloc<__nv_bfloat16>(R, h);
            const float* mbase = boundary ? nullptr : hid;
            if (msgs) {
                auto mixm = c.alloc<float>(R, h);
                if (!c.is_measuring()) {
                    dense::Mix mp = make_mix_args(
                        R, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y.data,
                        edit_.attn_at(v), part.data, layer.mlp_query, 1, nullptr, nullptr,
                        mixm.data);
                    if (arch_.is_prod()) {
                        dense::block_residual_prefill(mp, c.stream);
                    } else {
                        dyn::mix(mp, h, c.stream);
                    }
                }
                dense::GateRows grows{};
                grows.h[0] = mixm.data;
                grows.msg[0] = msgs_buf.data + 3 * slab;
                run_prefill_gates(c, arch_, grows, 1, R, layer.mlp1_gate_down,
                                  layer.mlp1_gate_forget, layer.mlp1_gate_gain, layer.mlp_norm,
                                  reinterpret_cast<uint16_t*>(xm.data), blas_ws, paths,
                                  cfg_.facts.sms);
            } else if (!c.is_measuring()) {
                dense::Mix mp = make_mix_args(
                    R, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y.data, edit_.attn_at(v),
                    part.data, layer.mlp_query, 1, layer.mlp_norm, xm.data, nullptr);
                if (arch_.is_prod()) {
                    dense::block_residual_prefill(mp, c.stream);
                } else {
                    dyn::mix(mp, h, c.stream);
                }
            }

            auto router_logits = c.alloc<float>(R, arch_.experts);
            uint16_t* const mlp_stash_ptr =
                vu < state_->batch_conv_mlp_stash.size() ? state_->batch_conv_mlp_stash[vu]
                                                         : nullptr;
            nn::Tensor<__nv_bfloat16> moe_sum =
                is_spec
                    ? nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(mlp_stash_ptr), R,
                                                h}
                    : c.alloc<__nv_bfloat16>(R, h);
            if (!c.is_measuring()) {
                blas::bf16_gemm(xm.data, h, layer.router_bf16, h, router_logits.data, arch_.experts,
                                true, R, arch_.experts, h, blas_ws.data, blas_ws.bytes, c.stream,
                                paths.prefill_gemm, cfg_.facts.sms);
            }
            nn::MoE moe_layer{};
            moe_layer.experts = layer.experts;
            moe_layer.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
            moe_layer.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
            moe_layer.router_bias = layer.router_bias;
            moe_layer.facts = &cfg_.facts;
            moe_layer.paths = &no_pdl_paths;
            moe_layer.shape = nn::moe_shape(cfg_.model);
            moe_layer.blas_workspace_bytes = blas_ws_bytes(arch_);
            moe_layer.prefill(c, xm, router_logits.data, moe_sum);
            if (!c.is_measuring()) {
                dense::static_conv_slots(reinterpret_cast<const uint16_t*>(moe_sum.data), h, h,
                                         layer.mlp_conv, state_->conv_mlp_at(v, 0),
                                         state_->conv_h_slot_stride_elems, slots_dev, B, !is_spec,
                                         y2.data, c.stream);
            }
        }
        prev_v = v;
    }

    auto xf = c.alloc<uint16_t>(R, h);
    if (!c.is_measuring()) {
        dense::Mix fp = make_mix_args(R, bt->final_blocks_dev, 4, part.data, y2.data,
                                      edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                      weights_->final_norm, xf.data, nullptr);
        if (arch_.is_prod()) {
            dense::block_residual_prefill(fp, c.stream);
        } else {
            dyn::mix(fp, h, c.stream);
        }
        if (key.record_taps && state_->dev_batch_taps != nullptr) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                state_->dev_batch_taps + static_cast<std::size_t>(k_num_taps - 1) * h,
                static_cast<std::size_t>(k_num_taps) * h * sizeof(uint16_t), xf.data,
                static_cast<std::size_t>(h) * sizeof(uint16_t),
                static_cast<std::size_t>(h) * sizeof(uint16_t), static_cast<std::size_t>(R),
                cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    emit_batch_head_and_commit(c, req, key, xf.data);
}

void Inkling2Runtime::forward_step(nn::Ctx& c, const StepGraphKey& key,
                                   const BatchRequest* batch_req, StepGraphPayload* payload_out) {
    if (key.kind == StepKind::solo_decode) {
        const DecodeOut* const out = c.is_measuring() ? nullptr : &scratch_->out(key.rows);
        const BlockTables* const bt = c.is_measuring() ? nullptr : &scratch_->tables(key.rows);
        const bool emit_logits = (key.head == StepHeadKind::dense_logits);
        decode_pass(c, key.rows, out, bt, scratch_->pos_dev, key.history, key.record_taps, nullptr,
                    nullptr, emit_logits);
        if (key.head == StepHeadKind::pruned_argmax) {
            if (!c.is_measuring()) {
                head::pruned::argmax(out->xf, key.rows, pruned_unembed_.weights,
                                     pruned_unembed_.index, scratch_->sampled_dev,
                                     pruned_unembed_.ws, c.stream);
            }
        } else if (key.head == StepHeadKind::pruned_topk || key.head == StepHeadKind::gemv_topk) {
            int32_t* ids_dev = nullptr;
            float* vals_dev = nullptr;
            emit_topk_head1(c, key.top_k, key.head == StepHeadKind::pruned_topk, ids_dev, vals_dev);
            if (payload_out != nullptr) {
                payload_out->topk_ids_dev = ids_dev;
                payload_out->topk_vals_dev = vals_dev;
            }
        }
        return;
    }

    if (key.kind == StepKind::dflash_tree) {
        constexpr int k_m = k_inkling2_max_tree_nodes;
        const auto* const tree_spec_dev = static_cast<const kernels::TreeSpec*>(key.tree_spec_dev);
        const bool use_pruned = (key.pruned_ws != nullptr);
        const bool is_greedy = (key.head == StepHeadKind::pruned_argmax ||
                                key.head == StepHeadKind::dense_logits);
        const bool emit_logits = !use_pruned;
        const DecodeOut& out8 = scratch_->out(k_m);
        if (!c.is_measuring()) {
            dense::widen_ids(tree_spec_dev->tokens, k_m, scratch_->token_dev,
                             arch_.image_placeholder_token_id, c.stream);
            if (arch_.is_prod()) {
                kernels::control::verify_save(state_->control_ptrs(), scratch_->backup,
                                              scratch_->pos_dev, 0, k_m, c.stream);
            } else {
                dyn::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev, 0,
                                 k_m, arch_, c.stream);
            }
        }
        decode_pass(c, k_m, &out8, &scratch_->tables(k_m), scratch_->pos_dev, true, key.record_taps,
                    tree_spec_dev->attn_mask, tree_spec_dev->depth, emit_logits);
        if (c.is_measuring()) return;
        if (is_greedy) {
            if (use_pruned) {
                head::pruned::argmax(out8.xf, k_m, pruned_unembed_.weights, pruned_unembed_.index,
                                     dflash_tree_.argmax_dev, pruned_unembed_.ws, c.stream);
            } else {
                argmax_logits(out8.logits, k_m, dflash_tree_.argmax_dev, c.stream);
            }
            head::verify_accept_tree_greedy(dflash_tree_.argmax_dev, tree_spec_dev,
                                            &dflash_tree_.out_dev->accept,
                                            &dflash_tree_.out_dev->commit,
                                            dflash_tree_.out_dev->emitted, c.stream);
            if (key.copy_in_graph) {
                CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.out_host, dflash_tree_.out_dev,
                                           sizeof(DFlashTreeOut), cudaMemcpyDeviceToHost,
                                           c.stream));
            }
        } else {
            head::pruned::topk(out8.xf, k_m, key.top_k, pruned_unembed_.weights,
                               pruned_unembed_.index, dflash_tree_.topk_ids_dev,
                               dflash_tree_.topk_vals_dev, pruned_unembed_.ws, c.stream, nullptr,
                               true);
        }
        return;
    }

    SEPPIA_CHECK(batch_req != nullptr, "inkling2::forward_step: batch_req required");
    if (key.kind == StepKind::batch_solo) {
        DecodeOut solo_out{};
        solo_out.m = 1;
        solo_out.xf = state_->dev_batch_solo_xf;
        solo_out.taps = state_->dev_batch_taps;
        PagedSlotBind paged_slot{
            key.solo_slot_id,
            state_->batch_sampler.slot_inputs_dev(),
            state_->dev_batch_tokens,
        };
        const BlockTables* const bt = c.is_measuring() ? nullptr : &state_->batch_solo_tables;
        decode_pass(c, 1, &solo_out, bt, state_->dev_batch_pos, false, key.record_taps, nullptr,
                    nullptr, false, &paged_slot);
        emit_batch_head_and_commit(c, *batch_req, key, solo_out.xf);
        return;
    }

    emit_batch_multi(c, *batch_req, key);
}

model::GraphCaptureResult Inkling2Runtime::run_step_graph(const StepGraphKey& key, bool allow_graph,
                                                          const BatchRequest* batch_req,
                                                          StepGraphPayload* payload_out,
                                                          perf::GraphStats* gate,
                                                          const char* fallback_note) {
    const Stream s = stream_.get();
    const bool use_batch_arena =
        (key.kind == StepKind::batch_solo || key.kind == StepKind::batch_multi);
    void* const arena_base =
        use_batch_arena ? state_->batch_scratch_arena.data() : scratch_->decode_base;
    const std::size_t arena_bytes =
        use_batch_arena ? state_->batch_scratch_arena.capacity_bytes() : scratch_->decode_bytes;

    StepGraphPayload local_payload{};
    auto emit = [&] {
        kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                                  state_->q8_workspace.bytes());
        nn::Ctx c = nn::Ctx::over(arena_base, arena_bytes, s);
        forward_step(c, key, batch_req, &local_payload);
    };

    if (!allow_graph || !cfg_.use_cuda_graphs) {
        if (gate != nullptr && !cfg_.use_cuda_graphs) {
            gate->hit(false, "disabled by config", false);
        }
        emit();
        if (payload_out != nullptr) *payload_out = local_payload;
        return model::GraphCaptureResult{model::GraphReplay::hit, nullptr};
    }

    model::GraphCacheEntry<StepGraphKey, StepGraphPayload>* entry = nullptr;
    const model::GraphCaptureResult res = model::capture_or_replay(
        step_graphs_, key, s, emit, [&] { return local_payload; }, &entry);
    if (gate != nullptr) {
        model::record_graph_result(*gate, res,
                                   fallback_note ? fallback_note : "step graph capture failed");
    }
    if (res.status == model::GraphReplay::fallback) {
        if (fallback_note != nullptr) {
            perf::state().note(fallback_note,
                               res.error ? res.error : "step graph capture failed");
        }
        emit();
        if (payload_out != nullptr) *payload_out = local_payload;
    } else if (res.status == model::GraphReplay::hit && payload_out != nullptr &&
               entry != nullptr) {
        *payload_out = entry->payload;
    } else if (res.status == model::GraphReplay::captured && payload_out != nullptr) {
        *payload_out = local_payload;
    }
    return res;
}

void Inkling2Runtime::run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps,
                                 Stream s, const uint64_t* tree_mask_dev,
                                 const int8_t* pos_delta_dev, bool emit_logits) {
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
    decode_pass(c, m, &scratch_->out(m), &scratch_->tables(m), pos_dev, history, record_taps,
                tree_mask_dev, pos_delta_dev, emit_logits);
}

std::size_t Inkling2Runtime::measure_decode_scratch(int max_m) {
    std::size_t peak = 0;
    for (int wm : k_decode_widths) {
        if (wm > max_m) continue;
        nn::Ctx m = nn::Ctx::measure();
        decode_pass(m, wm, nullptr, nullptr, nullptr, wm > 1, cfg_.enable_spec, nullptr, nullptr,
                    true);
        peak = std::max(peak, m.total_bytes());
    }
    {
        nn::Ctx m = nn::Ctx::measure();
        nn::Sampler sampler{head::SamplingParams{1.0f, 0, 1.0f, 0.0f}};
        head::Workspace hws{};
        hws.counters = measure_counter_sentinel();
        hws.counter_bytes = 256;
        head::SamplerRng rng{};
        draft::Proposal prop{};
        sampler.verify(m, {nullptr, max_m, arch_.vocab_unpadded}, prop, rng, nullptr,
                       arch_.logits_stride, {}, hws);
        peak = std::max(peak, m.total_bytes());
    }
    for (const auto& [max_k, use_pruned] : std::array<std::pair<int, bool>, 2>{
             {{head::pruned::k_max_top_k, true}, {dense::k_gemv_topk_max_k, false}}}) {
        nn::Ctx m = nn::Ctx::measure();
        int32_t* dummy_ids = nullptr;
        float* dummy_vals = nullptr;
        emit_topk_head1(m, max_k, use_pruned, dummy_ids, dummy_vals);
        peak = std::max(peak, m.total_bytes());
    }
    return peak;
}

PrefillResult Inkling2Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    if (state_->max_ctx_tokens == 0) bind_single_stream(cfg_.max_ctx_tokens, cfg_.max_ctx_tokens);
    draft::Drafter* active_drafter = drafter;
    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::prefill: slot_id out of range");
    float* const logits_dst =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(arch_.logits_stride))
            : scratch_->last_logits_dev;
    if (total == 0) return PrefillResult{req.wants_logits ? logits_dst : nullptr, 0, false};

    const bool paged = !req.page_ids.empty();
    if (!paged) {
        if (req.start_pos >= 0 && req.start_pos + total > state_->max_ctx_tokens &&
            req.start_pos + total <= cfg_.max_ctx_tokens) {
            (void)grow_kv_pages(math::ceil_div(req.start_pos + total, k_page_tokens));
        }
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx_tokens,
                     "inkling2::prefill: token range exceeds max_ctx_tokens");
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) * k_page_tokens,
                     "inkling2::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table =
        (paged && state_->dev_block_tables != nullptr && state_->max_pages_per_slot > 0)
            ? (state_->dev_block_tables +
               static_cast<std::size_t>(slot_id) *
                   static_cast<std::size_t>(state_->max_pages_per_slot))
            : nullptr;

    SEPPIA_CHECK(req.images.empty() || vision_ != nullptr,
                 "inkling2::prefill: images provided but vision encoder is not loaded");
    const bool record_taps = req.record_taps && active_drafter != nullptr &&
                             active_drafter->has_taps() && scratch_->enable_spec;
    std::vector<ChunkImageSpan> chunk_imgs;
    int processed = 0;

    log::progress("prefill", "done=0 total=" + std::to_string(total));
    while (processed < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, processed, true};
        }
        const int pos0 = req.start_pos + processed;
        const int max_end = pos0 + std::min(scratch_->max_prefill_chunk, total - processed);
        const int t_len = choose_chunk_len(pos0, max_end, req.images, chunk_imgs);
        SEPPIA_CHECK(t_len >= 1 && t_len <= scratch_->max_prefill_chunk,
                     "inkling2::prefill: invalid chunk length");

        const std::span<const int32_t> chunk_tokens =
            req.tokens.subspan(static_cast<std::size_t>(processed),
                               static_cast<std::size_t>(t_len));
        const bool is_last = (processed + t_len == total) && req.wants_logits;

        nn::Ctx c = nn::Ctx::over(scratch_->prefill_base, scratch_->prefill_bytes, stream_.get());
        kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                                  state_->q8_workspace.bytes());
        if (!prefill_chunk(c, scratch_->max_prefill_chunk, t_len, pos0, record_taps, chunk_imgs,
                           chunk_tokens, active_drafter, is_last, slot_id, block_table, logits_dst,
                           req.cancel)) {
            return PrefillResult{nullptr, processed, true};
        }

        processed += t_len;
        if (!paged && slot_id == 0) state_->length = req.start_pos + processed;
        log::progress("prefill",
                      "done=" + std::to_string(processed) + " total=" + std::to_string(total));
    }

    return PrefillResult{req.wants_logits ? logits_dst : nullptr, processed, false};
}

void Inkling2Runtime::run_dense_prefill(nn::Ctx& c, const weights::Dense& w, const uint16_t* x_bf16,
                                        int x_slots, uint16_t* y_bf16, int ldy, int m,
                                        const DensePart* parts, int nparts, bool multi_wproj_scale,
                                        void* blas_ws, std::size_t blas_ws_bytes) {
    const gpu::Paths& p = cfg_.profile.precision.paths;
    auto gemm_bf16 = [&](const void* x, int ldx, const void* wt, int ldw, void* y, int y_ld,
                         bool y_f32, int gm, int gn, int gk) {
        blas::bf16_gemm(x, ldx, wt, ldw, y, y_ld, y_f32, gm, gn, gk, blas_ws, blas_ws_bytes,
                        c.stream, p.prefill_gemm, cfg_.facts.sms);
    };

    const bool can_quant =
        (w.row_map == nullptr && w.scales != nullptr && (w.cols % 16) == 0 && (ldy % 8) == 0);
    const bool try_i8 =
        can_quant && (w.format == weights::DenseFormat::int8) &&
        w.layout == weights::DenseLayout::row_major && cfg_.facts.cc_major >= 8 && w.cols >= 32 &&
        (w.cols % 32) == 0 &&
        (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
    const bool try_fp8 =
        can_quant && !try_i8 && cfg_.facts.has_fp8 &&
        (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8);
    const bool unpack_i8 = try_i8 && m >= 1024;

    if (c.is_measuring()) {
        if (try_fp8) {
            auto sc = c.scope();
            if (w.format == weights::DenseFormat::int8) {
                (void)c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols);
            }
            (void)c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
            (void)c.alloc<float>(x_slots * m, 1);
        } else if (try_i8) {
            auto sc = c.scope();
            if (unpack_i8) {
                (void)c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols);
            }
            (void)c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
            (void)c.alloc<float>(x_slots * m, 1);
        }
        if (w.format != weights::DenseFormat::bf16 && !try_i8) {
            auto sc = c.scope();
            (void)c.alloc<uint16_t>(w.rows, w.cols);
        }
        return;
    }

    if (try_fp8) {
        auto sc = c.scope();
        const bool unpack_w = (w.format == weights::DenseFormat::int8);
        auto w_ws =
            unpack_w ? c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols) : nn::Workspace{};
        auto x_ws = c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
        auto x_scales = c.alloc<float>(x_slots * m, 1);

        auto* x_fp8 = static_cast<std::byte*>(x_ws.data);
        dense::quantize_act_fp8(x_bf16, x_slots * m, w.cols, x_fp8, x_scales.data, c.stream);
        const std::byte* w_fp8 = static_cast<const std::byte*>(w.data);
        if (unpack_w) {
            dense::unpack_int8_to_fp8(w, w_ws.data, c.stream);
            w_fp8 = static_cast<const std::byte*>(w_ws.data);
        }
        bool ok = true;
        for (int i = 0; i < nparts && ok; ++i) {
            const DensePart& pt = parts[i];
            ok = blas::fp8_gemm(x_fp8 + static_cast<std::size_t>(pt.input) * m * w.cols, w.cols,
                                w_fp8 + static_cast<std::size_t>(pt.begin) * w.cols, w.cols,
                                y_bf16 + pt.begin, ldy, false, m, pt.end - pt.begin, w.cols, false,
                                blas_ws, blas_ws_bytes, c.stream, p.prefill_gemm, cfg_.facts.sms);
        }
        if (ok) {
            const auto* w_scales = static_cast<const float*>(w.scales);
            if (multi_wproj_scale && arch_.is_prod()) {
                dense::scale_wproj_bf16(y_bf16, ldy, x_scales.data, m, w_scales, m, w.rows,
                                        c.stream);
            } else {
                for (int i = 0; i < nparts; ++i) {
                    const DensePart& pt = parts[i];
                    dense::scale_bf16_rows_cols(
                        y_bf16 + pt.begin, ldy,
                        x_scales.data + static_cast<std::size_t>(pt.input) * m, w_scales + pt.begin,
                        m, pt.end - pt.begin, c.stream);
                }
            }
            return;
        }
        perf::state().note("inkling2_fp8_prefill_fallback",
                           "inkling2 prefill fp8_gemm unsupported; using bf16");
    } else if (try_i8) {
        auto sc = c.scope();
        auto w_ws =
            unpack_i8 ? c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols) : nn::Workspace{};
        auto x_ws = c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
        auto x_scales = c.alloc<float>(x_slots * m, 1);
        auto* x_i8 = static_cast<int8_t*>(x_ws.data);
        dense::quantize_act_int8(x_bf16, x_slots, m, m, w.cols, x_i8, x_scales.data, c.stream);

        const auto* w_bytes = static_cast<const std::byte*>(w.data);
        if (unpack_i8) {
            dense::unpack_int8_rows(w, static_cast<int8_t*>(w_ws.data), w.rows, c.stream);
            w_bytes = static_cast<const std::byte*>(w_ws.data);
        }
        const auto* w_scales = static_cast<const float*>(w.scales);
        for (int i = 0; i < nparts; ++i) {
            const DensePart& pt = parts[i];
            const int n = pt.end - pt.begin;
            const int8_t* x_slot = x_i8 + static_cast<std::size_t>(pt.input) * m * w.cols;
            const float* xs_slot = x_scales.data + static_cast<std::size_t>(pt.input) * m;
            const void* w_part = w_bytes + static_cast<std::size_t>(pt.begin) * w.cols;
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = x_slot,
                    .ldx = w.cols,
                    .w_i8 = w_part,
                    .ldw = w.cols,
                    .x_scales = xs_slot,
                    .w_scales = w_scales + pt.begin,
                    .y_bf16 = y_bf16 + pt.begin,
                    .ldy = ldy,
                    .m = m,
                    .n = n,
                    .k = w.cols,
                    .w_sign_mag = !unpack_i8,
                },
                cfg_.facts, c.stream);
        }
        return;
    }

    auto bf_scope = c.scope();
    const void* w_bf16 = w.data;
    if (w.format != weights::DenseFormat::bf16) {
        if (!try_fp8) {
            perf::state().note("inkling2_dense_dequant_fallback",
                               "inkling2 prefill quantized dense fell back to bf16 dequant");
        }
        auto w_tmp = c.alloc<uint16_t>(w.rows, w.cols);
        dense::dequant_rows(w, w_tmp.data, c.stream);
        w_bf16 = w_tmp.data;
    }
    const auto* wp = static_cast<const uint16_t*>(w_bf16);
    const std::size_t x_stride = static_cast<std::size_t>(m) * w.cols;
    for (int i = 0; i < nparts; ++i) {
        const DensePart& pt = parts[i];
        gemm_bf16(x_bf16 + static_cast<std::size_t>(pt.input) * x_stride, w.cols,
                  wp + static_cast<std::size_t>(pt.begin) * w.cols, w.cols, y_bf16 + pt.begin, ldy,
                  false, m, pt.end - pt.begin, w.cols);
    }
}

bool Inkling2Runtime::prefill_embed_chunk(nn::Ctx& c, int t_len, const ResidualBlocks& rb,
                                          const std::vector<ChunkImageSpan>& chunk_imgs,
                                          std::span<const int32_t> chunk_tokens,
                                          const gpu::Paths& no_pdl_paths, CancelToken cancel) {
    auto emb_scope = c.scope();
    auto tokens_i32 = c.alloc<int32_t>(t_len, 1);
    auto ids = c.alloc<int64_t>(t_len, 1);
    if (c.is_measuring()) return true;

    const std::size_t tok_bytes = static_cast<std::size_t>(t_len) * sizeof(int32_t);
    if (scratch_->token_stage_host && scratch_->token_stage_host.bytes() >= sizeof(int32_t)) {
        const std::size_t cap_bytes =
            (scratch_->token_stage_host.bytes() / sizeof(int32_t)) * sizeof(int32_t);
        const auto* src = reinterpret_cast<const std::byte*>(chunk_tokens.data());
        auto* dst = reinterpret_cast<std::byte*>(tokens_i32.data);
        for (std::size_t off = 0; off < tok_bytes; off += cap_bytes) {
            const std::size_t chunk = std::min(cap_bytes, tok_bytes - off);
            if (scratch_->token_stage_busy) {
                cuda::sync_stage(scratch_->token_stage_done);
                scratch_->token_stage_busy = false;
            }
            std::memcpy(scratch_->token_stage_host.data(), src + off, chunk);
            CUDA_CHECK(cudaMemcpyAsync(dst + off, scratch_->token_stage_host.data(), chunk,
                                       cudaMemcpyHostToDevice, c.stream));
            scratch_->token_stage_done.record(c.stream);
            scratch_->token_stage_busy = true;
        }
    } else {
        perf::state().note("pageable_h2d", "inkling2::prefill: token stage fell back to pageable");
        CUDA_CHECK(cudaMemcpyAsync(tokens_i32.data, chunk_tokens.data(), tok_bytes,
                                   cudaMemcpyHostToDevice, c.stream));
        cuda::sync_setup(c.stream);
    }

    VramLoan vis_loan;
    std::vector<cuda::DeviceBuffer> encoded_imgs;
    if (!chunk_imgs.empty()) {
        if (vision_ == nullptr) {
            throw std::runtime_error("inkling2: prompt contains images but vision is disabled");
        }
        std::vector<PromptImage> active;
        active.reserve(chunk_imgs.size());
        for (const auto& ci : chunk_imgs) active.push_back(*ci.img);
        ReclaimTargets targets{};
        targets.stream = c.stream;
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.required_floor = cfg_.inference_required_floor();
        targets.reservoir = &state_->kv_reservoir;
        targets.clear_caches = [this] { clear_caches(); };
        vis_loan = reclaim_vram(targets, vision_encode_scratch_bytes(active));
        VisionScratchGuard vis_guard(
            vision_.get(), c.stream,
            should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                          vis_loan.did_reclaim()));
        encoded_imgs.reserve(chunk_imgs.size());
        for (const ChunkImageSpan& ci : chunk_imgs) {
            if (cancel.is_requested()) return false;
            encoded_imgs.push_back(
                vision_->encode(ci.img->rgb->data(), ci.img->height_px, ci.img->width_px));
        }
    }

    dense::widen_ids(tokens_i32.data, t_len, ids.data, arch_.image_placeholder_token_id, c.stream);
    dense::embed(ids.data, t_len, weights_->embed, weights_->embed_norm, rb.b0, no_pdl_paths,
                 c.stream);

    for (std::size_t i = 0; i < chunk_imgs.size(); ++i) {
        if (arch_.is_prod()) {
            dense::put_rows(encoded_imgs[i].data(), chunk_imgs[i].token_count,
                            rb.b0 + static_cast<std::size_t>(chunk_imgs[i].local_row) * k_hidden,
                            c.stream);
        } else {
            dyn::put_rows(encoded_imgs[i].data(), chunk_imgs[i].token_count, arch_.hidden,
                          rb.b0 + static_cast<std::size_t>(chunk_imgs[i].local_row) *
                                      static_cast<std::size_t>(arch_.hidden),
                          c.stream);
        }
    }
    if (!encoded_imgs.empty()) {
        cuda::sync_setup(c.stream);
        encoded_imgs.clear();
    }
    return true;
}

void Inkling2Runtime::prefill_visit_attn(
    nn::Ctx& c, int v, int l, int p, int t_len, int pos0, int kpos_rows, const Layer& layer,
    const ResidualBlocks& rb, const BlockTables* bt, const float* part, const float* y2, float* hid,
    const float* base, const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
    bool record_taps, int& tap, uint16_t* taps, float* msgs_buf, float* y,
    const nn::Workspace& blas_ws, const gpu::Paths& paths, const gpu::Paths& no_pdl_paths,
    const WideVerifyRuntime* wide, int slot_id, const int32_t* block_table) {
    auto attn_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const int h = arch_.hidden;
    const int q_dim = arch_.q_dim();
    const int kv_dim = arch_.kv_dim();
    const std::size_t slab = static_cast<std::size_t>(t_len) * static_cast<std::size_t>(h);
    const float* attn_q = l > 0 ? layer.attn_query : nullptr;
    const int attn_nq = l > 0 ? layer.attn_query_count : 1;
    float* partial_out = hid != base ? hid : nullptr;

    const int r_rows = arch_.proj_rows(layer.full);
    const bool single = !layer.full && !msgs;
    const auto wproj_parts = make_wproj_parts(arch_);
    auto proj = c.alloc<uint16_t>(t_len, r_rows);

    {
        auto proj_scope = c.scope();
        auto xin = c.alloc<uint16_t>((single ? 1 : 3) * t_len, h);
        if (msgs) {
            auto mixf = c.alloc<float>(3 * t_len, h);
            if (!c.is_measuring()) {
                dense::Mix msg_mix = make_msg_mix(arch_, t_len, l, p, rb, bt, part, y2,
                                                  prev_mlp_edit, weights_->message_queries,
                                                  msgs_buf, write);
                dense::Mix attn_mix = make_mix_args(
                    t_len, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                    prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr, mixf.data);
                if (arch_.is_prod()) {
                    dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, c.stream);
                } else {
                    dyn::mix_pair(attn_mix, msg_mix, h, c.stream);
                }
            }
            dense::GateRows grows{};
            for (int g = 0; g < 3; ++g) {
                grows.h[g] = mixf.data + (layer.full ? static_cast<std::size_t>(g) : 0u) * slab;
                grows.msg[g] = msgs_buf + static_cast<std::size_t>(g) * slab;
            }
            run_prefill_gates(c, arch_, grows, 3, t_len, layer.qkv_gate_down, layer.qkv_gate_forget,
                              layer.qkv_gate_gain, layer.attn_norm3, xin.data, blas_ws, paths,
                              cfg_.facts.sms);
        } else if (!c.is_measuring()) {
            dense::Mix ap = make_mix_args(t_len, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu],
                                          base, write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                          layer.attn_norm3, xin.data, nullptr);
            if (arch_.is_prod()) {
                dense::block_residual_prefill(ap, c.stream);
            } else {
                dyn::mix(ap, h, c.stream);
            }
        }

        if (tap < 3 && v == arch_.tap_visits[static_cast<std::size_t>(tap)]) {
            if (record_taps && !c.is_measuring()) {
                if (arch_.is_prod()) {
                    dense::store_tap(hid, t_len, taps + static_cast<std::size_t>(tap) * h,
                                     static_cast<int64_t>(k_num_taps) * h, c.stream);
                } else {
                    dyn::store_tap(hid, t_len, h, taps + static_cast<std::size_t>(tap) * h,
                                   static_cast<int64_t>(k_num_taps) * h, c.stream);
                }
            }
            ++tap;
        }

        const DensePart single_part{0, r_rows, 0};
        const int n_wproj_parts = single ? 1 : (layer.full ? 5 : 3);
        run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj.data, r_rows, t_len,
                          single ? &single_part : wproj_parts.data(), n_wproj_parts, !single,
                          blas_ws.data, blas_ws.bytes);
    }

    auto attn_out = c.alloc<uint16_t>(t_len, q_dim);
    if (!arch_.is_prod()) {
        auto fa_scope = c.scope();
        auto q = c.alloc<uint16_t>(t_len, q_dim);
        auto rel16 = c.alloc<uint16_t>(t_len, arch_.q_heads * arch_.d_rel);
        auto krows = c.alloc<uint16_t>(t_len, kv_dim);
        auto vrows = c.alloc<uint16_t>(t_len, kv_dim);
        if (!c.is_measuring()) {
            if (wide != nullptr) {
                const std::size_t kv_row_bytes =
                    static_cast<std::size_t>(kv_dim) * sizeof(uint16_t);
                const std::size_t proj_pitch_bytes =
                    static_cast<std::size_t>(r_rows) * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpy2DAsync(wide->hist_k(v), kv_row_bytes,
                                             proj.data + arch_.seg_begin_of(Seg::k),
                                             proj_pitch_bytes, kv_row_bytes,
                                             static_cast<std::size_t>(t_len),
                                             cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpy2DAsync(wide->hist_v(v), kv_row_bytes,
                                             proj.data + arch_.seg_begin_of(Seg::v),
                                             proj_pitch_bytes, kv_row_bytes,
                                             static_cast<std::size_t>(t_len),
                                             cudaMemcpyDeviceToDevice, c.stream));
            }
            dyn::AttnPrepArgs ap{};
            ap.proj = proj.data;
            ap.proj_is_f32 = false;
            ap.proj_ld = r_rows;
            ap.tokens = t_len;
            ap.pos0 = pos0;
            ap.full = layer.full;
            ap.log_scaling = layer.full;
            ap.update_conv_state = false;
            ap.q_scale = layer.q_scale;
            ap.r_scale = layer.r_scale;
            ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
            ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
            ap.conv_k_state = state_->conv_k_at(v, slot_id);
            ap.conv_v_state = state_->conv_v_at(v, slot_id);
            ap.q_out = q.data;
            ap.rel_out = rel16.data;
            ap.k_out = krows.data;
            ap.v_out = vrows.data;
            ap.arch = arch_;
            dyn::attn_prep(ap, c.stream);

            dyn::AttnEvalArgs ea{};
            ea.q_bf16 = q.data;
            ea.rel_bf16 = rel16.data;
            ea.rel_proj = layer.rel_proj;
            ea.proj = proj.data;
            ea.proj_is_f32 = false;
            ea.proj_ld = r_rows;
            ea.tokens = t_len;
            ea.pos0 = pos0;
            ea.full = layer.full;
            ea.out_bf16 = attn_out.data;
            ea.arch = arch_;

            if (layer.full) {
                const int fi = arch_.full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                if (wide != nullptr && kv::is_sealed(state_->kv_format)) {
                    const std::size_t full_bytes =
                        static_cast<std::size_t>(t_len) * static_cast<std::size_t>(kv_dim) *
                        sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(wide->full_k(fi), krows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(wide->full_v(fi), vrows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
                if (block_table != nullptr) {
                    dyn::attn_pack_kv_paged(state_->kv_format, krows.data, vrows.data, t_len, pos0,
                                            block_table, state_->max_pages_per_slot,
                                            state_->k_full[fiu], state_->v_full[fiu],
                                            state_->k_page_stride_bytes,
                                            state_->v_page_stride_bytes,
                                            state_->k_sink_at(fi, slot_id),
                                            state_->v_sink_at(fi, slot_id),
                                            state_->k_win_at(fi, slot_id),
                                            state_->v_win_at(fi, slot_id), arch_, c.stream);
                    ea.block_table = block_table;
                    ea.k_page_stride_bytes = state_->k_page_stride_bytes;
                    ea.v_page_stride_bytes = state_->v_page_stride_bytes;
                } else {
                    dyn::attn_pack_kv(state_->kv_format, krows.data, vrows.data, t_len, pos0,
                                      nullptr, state_->k_full[fiu], state_->v_full[fiu],
                                      state_->k_sink_at(fi, slot_id), state_->v_sink_at(fi, slot_id),
                                      state_->k_win_at(fi, slot_id), state_->v_win_at(fi, slot_id),
                                      arch_, c.stream);
                }
                ea.format = state_->kv_format;
                ea.k_cache = state_->k_full[fiu];
                ea.v_cache = state_->v_full[fiu];
                ea.k_sink = state_->k_sink_at(fi, slot_id);
                ea.v_sink = state_->v_sink_at(fi, slot_id);
                ea.k_win = state_->k_win_at(fi, slot_id);
                ea.v_win = state_->v_win_at(fi, slot_id);
            } else {
                const int ri = arch_.ring_index[vu];
                uint16_t* k_ring = state_->k_ring_at(ri, slot_id);
                uint16_t* v_ring = state_->v_ring_at(ri, slot_id);
                int64_t* rpos = state_->ring_pos_at(ri, slot_id);
                if (wide != nullptr) {
                    const std::size_t ring_bytes =
                        static_cast<std::size_t>(t_len) * static_cast<std::size_t>(kv_dim) *
                        sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(wide->ring_k(ri), krows.data, ring_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(wide->ring_v(ri), vrows.data, ring_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
                ea.cur_k_bf16 = krows.data;
                ea.cur_v_bf16 = vrows.data;
                ea.format = kv::Format::bf16;
                ea.k_cache = k_ring;
                ea.v_cache = v_ring;
                ea.ring_pos = rpos;
            }
            if (wide == nullptr) {
                dense::conv_state_update(state_->conv_k_at(v, slot_id),
                                         proj.data + arch_.seg_begin_of(Seg::k), r_rows, t_len,
                                         kv_dim, c.stream);
                dense::conv_state_update(state_->conv_v_at(v, slot_id),
                                         proj.data + arch_.seg_begin_of(Seg::v), r_rows, t_len,
                                         kv_dim, c.stream);
            }
            dyn::attn_eval(ea, c.stream);
            if (!layer.full && wide == nullptr) {
                const int ri = arch_.ring_index[vu];
                dyn::attn_ring_update(krows.data, vrows.data, pos0, nullptr, t_len,
                                      state_->k_ring_at(ri, slot_id),
                                      state_->v_ring_at(ri, slot_id),
                                      state_->ring_pos_at(ri, slot_id), arch_, c.stream);
            }
        }
    } else {
        auto fa_scope = c.scope();
        auto q = c.alloc<uint16_t>(t_len, k_q_heads * k_head_dim);
        auto rel16 = c.alloc<uint16_t>(t_len, k_q_heads * k_d_rel);
        const bool packed_lb = layer.full && kv::is_low_bit(state_->kv_format);
        const bool paged_full = layer.full && block_table != nullptr;
        const bool need_kv_rows = !layer.full || packed_lb || paged_full;
        const int kv_rows = !layer.full ? kpos_rows : t_len;
        auto krows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim) : nn::Tensor<uint16_t>{};
        auto vrows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim) : nn::Tensor<uint16_t>{};
        auto kpos = !layer.full ? c.alloc<int32_t>(kpos_rows, 1) : nn::Tensor<int32_t>{};
        auto bounds = !layer.full
                          ? c.alloc_ws(static_cast<std::size_t>(
                                           kpos_rows / attn::k_prefill_key_tile) *
                                       16)
                          : nn::Workspace{};

        if (!c.is_measuring()) {
            if (wide != nullptr) {
                const std::size_t kv_row_bytes = static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
                const std::size_t proj_pitch_bytes =
                    static_cast<std::size_t>(r_rows) * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpy2DAsync(wide->hist_k(v), kv_row_bytes,
                                             proj.data + k_seg_begin[seg_index(Seg::k)],
                                             proj_pitch_bytes, kv_row_bytes,
                                             static_cast<std::size_t>(t_len),
                                             cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpy2DAsync(wide->hist_v(v), kv_row_bytes,
                                             proj.data + k_seg_begin[seg_index(Seg::v)],
                                             proj_pitch_bytes, kv_row_bytes,
                                             static_cast<std::size_t>(t_len),
                                             cudaMemcpyDeviceToDevice, c.stream));
            }
            if (!layer.full) {
                const int tail_rows = kpos_rows - (k_window + t_len);
                if (tail_rows > 0) {
                    const std::size_t tail_off =
                        static_cast<std::size_t>(k_window + t_len) * k_kv_dim;
                    const std::size_t tail_bytes =
                        static_cast<std::size_t>(tail_rows) * k_kv_dim * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemsetAsync(krows.data + tail_off, 0, tail_bytes, c.stream));
                    CUDA_CHECK(cudaMemsetAsync(vrows.data + tail_off, 0, tail_bytes, c.stream));
                }
            }

            attn::Prep ap{};
            ap.proj = proj.data;
            ap.proj_ld = r_rows;
            ap.tokens = t_len;
            ap.pos0 = pos0;
            ap.full = layer.full;
            ap.q_scale = layer.q_scale;
            ap.r_scale = layer.r_scale;
            ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
            ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
            ap.conv_k_state = state_->conv_k_at(v, slot_id);
            ap.conv_v_state = state_->conv_v_at(v, slot_id);
            ap.q_out = q.data;
            ap.rel_out = rel16.data;

            attn::Prefill at{};
            at.q = q.data;
            at.tokens = t_len;
            at.pos0 = pos0;
            at.proj = proj.data;
            at.proj_ld = r_rows;
            at.out = attn_out.data;

            if (paged_full) {
                const int fi = k_full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                ap.k_out = krows.data;
                ap.v_out = vrows.data;
                ap.out_fp8 = false;
                attn::prep(ap, c.stream);

                attn::PackKvPaged pkp{};
                pkp.format = state_->kv_format;
                pkp.k = krows.data;
                pkp.v = vrows.data;
                pkp.tokens = t_len;
                pkp.pos0 = pos0;
                pkp.block_table = block_table;
                pkp.max_pages = state_->max_pages_per_slot;
                pkp.k_cache = state_->k_full[fiu];
                pkp.v_cache = state_->v_full[fiu];
                pkp.aux_cache = state_->aux_full[fiu];
                pkp.k_page_stride_bytes = state_->k_page_stride_bytes;
                pkp.v_page_stride_bytes = state_->v_page_stride_bytes;
                pkp.aux_page_stride_bytes = state_->aux_page_stride_bytes;
                pkp.k_sink = state_->k_sink_at(fi, slot_id);
                pkp.v_sink = state_->v_sink_at(fi, slot_id);
                pkp.k_win = state_->k_win_at(fi, slot_id);
                pkp.v_win = state_->v_win_at(fi, slot_id);
                attn::pack_kv_paged(pkp, c.stream);

                if (pos0 == 0) {
                    at.k = krows.data;
                    at.v = vrows.data;
                    at.aux = nullptr;
                    at.format = kv::Format::bf16;
                    at.kv_len = t_len;
                    at.window = 0;
                } else {
                    const auto& hp = state_->host_slot_pages[static_cast<std::size_t>(slot_id)];
                    const int n_pages = math::ceil_div(pos0 + t_len, k_page_tokens);
                    bool identity_pages = static_cast<int>(hp.size()) >= n_pages;
                    for (int pi = 0; pi < n_pages && identity_pages; ++pi) {
                        if (hp[static_cast<std::size_t>(pi)] != pi) identity_pages = false;
                    }
                    if (identity_pages) {
                        at.k = state_->k_full[fiu];
                        at.v = state_->v_full[fiu];
                        at.aux = state_->aux_full[fiu];
                    } else {
                        const auto kp = static_cast<std::size_t>(state_->k_page_stride_bytes);
                        const auto vp = static_cast<std::size_t>(state_->v_page_stride_bytes);
                        const auto apb = static_cast<std::size_t>(state_->aux_page_stride_bytes);
                        auto gk = c.alloc_ws(static_cast<std::size_t>(n_pages) * kp);
                        auto gv = c.alloc_ws(static_cast<std::size_t>(n_pages) * vp);
                        auto ga = apb > 0 ? c.alloc_ws(static_cast<std::size_t>(n_pages) * apb)
                                          : nn::Workspace{};
                        for (int pi = 0; pi < n_pages; ++pi) {
                            const int32_t phys = hp[static_cast<std::size_t>(pi)];
                            CUDA_CHECK(cudaMemcpyAsync(
                                static_cast<std::byte*>(gk.data) +
                                    static_cast<std::size_t>(pi) * kp,
                                static_cast<const std::byte*>(state_->k_full[fiu]) +
                                    static_cast<std::size_t>(phys) * kp,
                                kp, cudaMemcpyDeviceToDevice, c.stream));
                            CUDA_CHECK(cudaMemcpyAsync(
                                static_cast<std::byte*>(gv.data) +
                                    static_cast<std::size_t>(pi) * vp,
                                static_cast<const std::byte*>(state_->v_full[fiu]) +
                                    static_cast<std::size_t>(phys) * vp,
                                vp, cudaMemcpyDeviceToDevice, c.stream));
                            if (apb > 0 && state_->aux_full[fiu] != nullptr) {
                                CUDA_CHECK(cudaMemcpyAsync(
                                    static_cast<std::byte*>(ga.data) +
                                        static_cast<std::size_t>(pi) * apb,
                                    static_cast<const std::byte*>(state_->aux_full[fiu]) +
                                        static_cast<std::size_t>(phys) * apb,
                                    apb, cudaMemcpyDeviceToDevice, c.stream));
                            }
                        }
                        at.k = gk.data;
                        at.v = gv.data;
                        at.aux = apb > 0 ? ga.data : nullptr;
                    }
                    if (kv::is_sealed(state_->kv_format)) {
                        at.k_sink = state_->k_sink_at(fi, slot_id);
                        at.v_sink = state_->v_sink_at(fi, slot_id);
                        at.k_win = state_->k_win_at(fi, slot_id);
                        at.v_win = state_->v_win_at(fi, slot_id);
                    }
                    at.format = state_->kv_format;
                    at.kv_len = pos0 + t_len;
                    at.window = 0;
                }
            } else if (packed_lb) {
                const int fi = k_full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                ap.k_out = krows.data;
                ap.v_out = vrows.data;
                ap.out_fp8 = false;
                attn::prep(ap, c.stream);
                if (wide != nullptr && kv::is_sealed(state_->kv_format)) {
                    const std::size_t full_bytes =
                        static_cast<std::size_t>(t_len) * k_kv_dim * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(wide->full_k(fi), krows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(wide->full_v(fi), vrows.data, full_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
                attn::pack_kv(state_->kv_cache_view(), fi, krows.data, vrows.data, t_len, pos0,
                              c.stream);
                if (wide == nullptr && kv::is_sealed(state_->kv_format) && pos0 == 0) {
                    at.k = krows.data;
                    at.v = vrows.data;
                    at.aux = nullptr;
                    at.format = kv::Format::bf16;
                    at.kv_len = t_len;
                    at.window = 0;
                } else {
                    at.k = state_->k_full[fiu];
                    at.v = state_->v_full[fiu];
                    at.aux = state_->aux_full[fiu];
                    if (kv::is_sealed(state_->kv_format)) {
                        at.k_sink = state_->k_sink_at(fi);
                        at.v_sink = state_->v_sink_at(fi);
                        at.k_win = state_->k_win_at(fi);
                        at.v_win = state_->v_win_at(fi);
                    }
                    at.format = state_->kv_format;
                    at.kv_len = pos0 + t_len;
                    at.window = 0;
                }
            } else if (layer.full) {
                const auto fi = static_cast<std::size_t>(k_full_index[vu]);
                const bool fp8 = state_->kv_format == kv::Format::fp8;
                const std::size_t off = static_cast<std::size_t>(pos0) * k_kv_dim * (fp8 ? 1u : 2u);
                ap.k_out = static_cast<std::byte*>(state_->k_full[fi]) + off;
                ap.v_out = static_cast<std::byte*>(state_->v_full[fi]) + off;
                ap.out_fp8 = fp8;
                attn::prep(ap, c.stream);
                at.k = state_->k_full[fi];
                at.v = state_->v_full[fi];
                at.format = state_->kv_format;
                at.kv_len = pos0 + t_len;
                at.window = 0;
            } else {
                const int ri = k_ring_index[vu];
                uint16_t* k_ring = state_->k_ring_at(ri, slot_id);
                uint16_t* v_ring = state_->v_ring_at(ri, slot_id);
                int64_t* rpos = state_->ring_pos_at(ri, slot_id);
                attn::ring_gather(k_ring, v_ring, rpos, pos0, t_len, krows.data, vrows.data,
                                  kpos.data, kpos_rows, c.stream);
                uint16_t* const new_k = krows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                uint16_t* const new_v = vrows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                ap.k_out = new_k;
                ap.v_out = new_v;
                ap.out_fp8 = false;
                attn::prep(ap, c.stream);
                if (wide != nullptr) {
                    const std::size_t ring_bytes =
                        static_cast<std::size_t>(t_len) * k_kv_dim * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(wide->ring_k(ri), new_k, ring_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(wide->ring_v(ri), new_v, ring_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                } else {
                    attn::ring_update(krows.data, vrows.data, pos0, t_len, k_ring, v_ring, rpos,
                                      c.stream);
                }
                attn::key_tile_bounds(kpos.data, k_window + t_len, bounds.data, c.stream);
                at.k = krows.data;
                at.v = vrows.data;
                at.format = kv::Format::bf16;
                at.kpos = kpos.data;
                at.bounds = bounds.data;
                at.kv_len = k_window + t_len;
                at.window = k_window;
            }

            if (wide == nullptr) {
                dense::conv_state_update(state_->conv_k_at(v, slot_id),
                                         proj.data + k_seg_begin[seg_index(Seg::k)], r_rows, t_len,
                                         k_kv_dim, c.stream);
                dense::conv_state_update(state_->conv_v_at(v, slot_id),
                                         proj.data + k_seg_begin[seg_index(Seg::v)], r_rows, t_len,
                                         k_kv_dim, c.stream);
            }

            at.rel = rel16.data;
            at.rel_proj = layer.rel_proj;
            gpu::Paths attn_paths = paths;
            attn_paths.sliding_prefill = gpu::SlidingPrefillPath::whole_chunk;
            attn::prefill(at, cfg_.facts, attn_paths, c.stream);
        }
    }

    auto wo_out = c.alloc<uint16_t>(t_len, h);
    const DensePart wo_part{0, h, 0};
    run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_out.data, h, t_len, &wo_part, 1, false,
                      blas_ws.data, blas_ws.bytes);
    if (!c.is_measuring()) {
        dense::static_conv(wo_out.data, h, t_len, h, layer.attn_conv,
                           state_->conv_attn_at(v, slot_id), y, c.stream);
        if (wide != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(wide->hist_attn(v), wo_out.data,
                                       static_cast<std::size_t>(t_len) * h * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        } else {
            dense::conv_state_update(state_->conv_attn_at(v, slot_id), wo_out.data, h, t_len, h,
                                     c.stream);
        }
    }
}

void Inkling2Runtime::prefill_visit_moe(nn::Ctx& c, int v, int t_len, const Layer& layer,
                                        const BlockTables* bt, const float* hid, bool boundary,
                                        bool msgs, const float* msgs_buf, const float* y,
                                        float* part, float* y2, const nn::Workspace& blas_ws,
                                        const gpu::Paths& paths, const WideVerifyRuntime* wide,
                                        int slot_id) {
    auto mlp_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const int h = arch_.hidden;
    const std::size_t slab = static_cast<std::size_t>(t_len) * static_cast<std::size_t>(h);
    auto xm = c.alloc<__nv_bfloat16>(t_len, h);
    const float* mbase = boundary ? nullptr : hid;
    if (msgs) {
        auto mixm = c.alloc<float>(t_len, h);
        if (!c.is_measuring()) {
            dense::Mix mp = make_mix_args(t_len, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase,
                                          y, edit_.attn_at(v), part, layer.mlp_query, 1, nullptr,
                                          nullptr, mixm.data);
            if (arch_.is_prod()) {
                dense::block_residual_prefill(mp, c.stream);
            } else {
                dyn::mix(mp, h, c.stream);
            }
        }
        dense::GateRows grows{};
        grows.h[0] = mixm.data;
        grows.msg[0] = msgs_buf + 3 * slab;
        run_prefill_gates(c, arch_, grows, 1, t_len, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                          layer.mlp1_gate_gain, layer.mlp_norm,
                          reinterpret_cast<uint16_t*>(xm.data), blas_ws, paths, cfg_.facts.sms);
    } else if (!c.is_measuring()) {
        dense::Mix mp = make_mix_args(t_len, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                      edit_.attn_at(v), part, layer.mlp_query, 1, layer.mlp_norm,
                                      xm.data, nullptr);
        if (arch_.is_prod()) {
            dense::block_residual_prefill(mp, c.stream);
        } else {
            dyn::mix(mp, h, c.stream);
        }
    }

    auto router_logits = c.alloc<float>(t_len, arch_.experts);
    auto moe_sum = c.alloc<__nv_bfloat16>(t_len, h);
    if (!c.is_measuring()) {
        blas::bf16_gemm(xm.data, h, layer.router_bf16, h, router_logits.data, arch_.experts, true,
                        t_len, arch_.experts, h, blas_ws.data, blas_ws.bytes, c.stream,
                        paths.prefill_gemm, cfg_.facts.sms);
    }
    nn::MoE moe_layer{};
    moe_layer.experts = layer.experts;
    moe_layer.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
    moe_layer.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
    moe_layer.router_bias = layer.router_bias;
    moe_layer.facts = &cfg_.facts;
    moe_layer.paths = &paths;
    moe_layer.shape = nn::moe_shape(cfg_.model);
    moe_layer.blas_workspace_bytes = blas_ws_bytes(arch_);
    moe_layer.prefill(c, xm, router_logits.data, moe_sum);
    if (!c.is_measuring()) {
        dense::static_conv(reinterpret_cast<const uint16_t*>(moe_sum.data), h, t_len, h,
                           layer.mlp_conv, state_->conv_mlp_at(v, slot_id), y2, c.stream);
        if (wide != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(wide->hist_mlp(v), moe_sum.data,
                                       static_cast<std::size_t>(t_len) * h * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        } else {
            dense::conv_state_update(state_->conv_mlp_at(v, slot_id),
                                     reinterpret_cast<const uint16_t*>(moe_sum.data), h, t_len, h,
                                     c.stream);
        }
    }
}

bool Inkling2Runtime::run_chunk_pass(nn::Ctx& c, int max_chunk, int t_len, int pos0,
                                     bool record_taps, const std::vector<ChunkImageSpan>& chunk_imgs,
                                     std::span<const int32_t> chunk_tokens, const BlockTables* bt,
                                     const WideVerifyRuntime* wide, uint16_t*& taps_io,
                                     uint16_t*& xf_io, int slot_id, const int32_t* block_table,
                                     CancelToken cancel) {
    const int h = arch_.hidden;
    const int blk = std::max(1, arch_.block_layers);
    const ResidualBlocks rb = alloc_residual_blocks(c, max_chunk, arch_);
    auto part = c.alloc<float>(t_len, h);
    auto y = c.alloc<float>(t_len, h);
    auto y2 = c.alloc<float>(t_len, h);
    if (wide == nullptr && record_taps) {
        taps_io = c.alloc<uint16_t>(t_len, k_num_taps * h).data;
    }
    auto blas_ws = c.alloc_ws(blas_ws_bytes(arch_));

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    gpu::Paths no_pdl_paths = paths;
    no_pdl_paths.pdl = gpu::PdlMode::off;

    if (!prefill_embed_chunk(c, t_len, rb, chunk_imgs, chunk_tokens, no_pdl_paths, cancel)) {
        return false;
    }

    const int kpos_rows = math::align_up(arch_.window + t_len, attn::k_prefill_key_tile);
    SEPPIA_CHECK(kpos_rows / attn::k_prefill_key_tile <= attn::k_prefill_max_tiles,
                 "inkling2: chunk length exceeds attention key-tile limit");

    if (!c.is_measuring() && wide != nullptr && wide->is_sealed) {
        const std::size_t win_bytes = state_->seal_win_bytes();
        CUDA_CHECK(cudaMemcpyAsync(wide->seal_win_k_base, state_->k_win_full, win_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
        CUDA_CHECK(cudaMemcpyAsync(wide->seal_win_v_base, state_->v_win_full, win_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
    }

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < arch_.visits; ++v) {
        auto visit_scope = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = arch_.visit_plan[vu].layer;
        const int p = arch_.visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % blk == 0);

        auto [hid, base, write] = visit_inputs(arch_, rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};
        auto msgs_buf = msgs ? c.alloc<float>(4 * t_len, h) : nn::Tensor<float>{};

        prefill_visit_attn(c, v, l, p, t_len, pos0, kpos_rows, layer, rb, bt, part.data, y2.data,
                           hid, base, write, prev_mlp_edit, msgs, record_taps, tap, taps_io,
                           msgs_buf.data, y.data, blas_ws, paths, no_pdl_paths, wide, slot_id,
                           block_table);
        prefill_visit_moe(c, v, t_len, layer, bt, hid, boundary, msgs, msgs_buf.data, y.data,
                          part.data, y2.data, blas_ws, paths, wide, slot_id);
        prev_v = v;
    }

    if (wide == nullptr) {
        xf_io = c.alloc<uint16_t>(t_len, h).data;
    }
    if (c.is_measuring()) return true;

    dense::Mix fp = make_mix_args(t_len, bt->final_blocks_dev, 4, part.data, y2.data,
                                  edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                  weights_->final_norm, xf_io, nullptr);
    if (arch_.is_prod()) {
        dense::block_residual_prefill(fp, c.stream);
    } else {
        dyn::mix(fp, h, c.stream);
    }

    if (record_taps) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            taps_io + static_cast<std::size_t>(k_num_taps - 1) * h,
            static_cast<std::size_t>(k_num_taps) * h * sizeof(uint16_t), xf_io,
            static_cast<std::size_t>(h) * sizeof(uint16_t),
            static_cast<std::size_t>(h) * sizeof(uint16_t), static_cast<std::size_t>(t_len),
            cudaMemcpyDeviceToDevice, c.stream));
    }
    return true;
}

bool Inkling2Runtime::prefill_chunk(nn::Ctx& c, int max_chunk, int t_len, int pos0,
                                    bool record_taps, const std::vector<ChunkImageSpan>& chunk_imgs,
                                    std::span<const int32_t> chunk_tokens, draft::Drafter* drafter,
                                    bool emit_last_logits, int slot_id, const int32_t* block_table,
                                    float* logits_dst, CancelToken cancel) {
    const BlockTables* bt = c.is_measuring() ? nullptr : &scratch_->prefill_tables;
    uint16_t* taps_ptr = nullptr;
    uint16_t* xf_ptr = nullptr;
    if (!run_chunk_pass(c, max_chunk, t_len, pos0, record_taps, chunk_imgs, chunk_tokens, bt,
                        nullptr, taps_ptr, xf_ptr, slot_id, block_table, cancel)) {
        return false;
    }

    if (!c.is_measuring() && drafter != nullptr) {
        std::span<const int32_t> draft_toks = chunk_tokens;
        std::vector<int32_t> sanitized;
        if (draft::has_negative_tokens(chunk_tokens)) {
            draft::sanitize_tokens(chunk_tokens, sanitized, arch_.image_placeholder_token_id);
            draft_toks = sanitized;
        }
        if (block_table != nullptr || slot_id > 0) {
            drafter->observe_slot(slot_id, pos0, draft_toks, record_taps ? taps_ptr : nullptr,
                                  c.stream);
        } else {
            drafter->note_prompt(draft_toks, record_taps ? taps_ptr : nullptr, pos0, c.stream);
        }
    }

    if (emit_last_logits) {
        if (arch_.is_prod()) {
            if (!c.is_measuring()) {
                gpu::Paths no_pdl_paths = cfg_.profile.precision.paths;
                no_pdl_paths.pdl = gpu::PdlMode::off;
                dense::head(xf_ptr + static_cast<std::size_t>(t_len - 1) * arch_.hidden, 1,
                            weights_->unembed, logits_dst ? logits_dst : scratch_->last_logits_dev,
                            cfg_.facts, no_pdl_paths, c.stream);
            }
        } else {
            emit_dyn_head(
                c, c.is_measuring() ? nullptr : (xf_ptr + static_cast<std::size_t>(t_len - 1) * arch_.hidden),
                1, c.is_measuring() ? nullptr : (logits_dst ? logits_dst : scratch_->last_logits_dev));
        }
    }
    return true;
}

std::size_t Inkling2Runtime::measure_prefill_scratch(int max_chunk) {
    const std::vector<ChunkImageSpan> empty_imgs;
    std::size_t peak = 0;
    for (int g : nn::prefill_measure_grid(max_chunk)) {
        nn::Ctx m = nn::Ctx::measure();
        prefill_chunk(m, max_chunk, g, 0, cfg_.enable_spec, empty_imgs, {}, nullptr, true);
        peak = std::max(peak, m.total_bytes());
    }
    return peak;
}

std::size_t blas_ws_bytes(const ArchParams& arch) noexcept {
    return arch.is_prod() ? blas::k_default_workspace_bytes : (std::size_t{2} << 20);
}

}  // namespace seppia::models::inkling2
