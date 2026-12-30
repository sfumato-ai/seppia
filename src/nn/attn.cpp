#include "nn/attn.h"

#include "cuda/check.h"
#include "kernels/attn/qsa_prep.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "nn/internal.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace seppia::nn {
namespace {

void bind_kv_decode(kernels::attn::Decode& dst, const KvView& kv, int default_window,
                    bool default_log_scaling) noexcept {
    dst.k_cache = kv.k;
    dst.v_cache = kv.v;
    dst.aux_cache = kv.aux;
    dst.k_sink = kv.k_sink;
    dst.v_sink = kv.v_sink;
    dst.k_win = kv.k_win;
    dst.v_win = kv.v_win;
    dst.format = kv.format;
    dst.cache_rows = kv.capacity_rows;
    dst.kpos = kv.kpos;
    dst.window = kv.window > 0 ? kv.window : default_window;
    dst.log_scaling = default_log_scaling;
}

void bind_kv_prefill(kernels::attn::Prefill& dst, const KvView& kv, int default_window) noexcept {
    dst.k = kv.k;
    dst.v = kv.v;
    dst.aux = kv.aux;
    dst.k_sink = kv.k_sink;
    dst.v_sink = kv.v_sink;
    dst.k_win = kv.k_win;
    dst.v_win = kv.v_win;
    dst.format = kv.format;
    dst.window = kv.window > 0 ? kv.window : default_window;
}

void* offset_slot_bytes(void* base, int slot, std::int64_t stride) noexcept {
    if (base == nullptr || slot == 0 || stride == 0) return base;
    return static_cast<std::byte*>(base) + static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

int gqa_chunk_rows(const weights::Dense& w, const GqaLayerArgs& args, int rows) noexcept {
    if (args.phase != GqaPhase::prefill && args.slots_dev != nullptr &&
        args.nvfp4_batched_chunk_rows < 4096 &&
        rows > kernels::dense::k_mx_mma_max_m && rows <= 64 &&
        w.format == weights::QuantFormat::nvfp4) {
        return args.nvfp4_batched_chunk_rows;
    }
    return 4096;
}

void run_gqa_linear(Ctx& c, Tensor<const Bf16> x, const weights::Dense& w, Tensor<Bf16> out,
                    const GqaLayerArgs& args, const gpu::Facts& f, const gpu::Paths& p,
                    bool x_q8_ready) {
    if (args.q8_in != Q8Input::none) {
        run_dense_proj(c, x, w, out, f, p, x_q8_ready);
        return;
    }
    Linear lin{w, nullptr, &f, &p, gqa_chunk_rows(w, args, x.rows)};
    lin.prefer_a16_decode = args.prefer_a16_decode;
    lin.forward(c, x, out);
}

std::int64_t rope_delta_for(std::span<const std::int64_t> deltas, int slot_id) noexcept {
    if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < deltas.size()) {
        return deltas[static_cast<std::size_t>(slot_id)];
    }
    return 0;
}

void pack_full_kv_single(const GqaKvTarget& kv, kernels::attn::GqaShape shape,
                         const __nv_bfloat16* k, const __nv_bfloat16* v, int tokens,
                         std::int64_t pos0, const std::int64_t* pos_dev,
                         const std::int32_t* block_table, int max_pages, int slot_id,
                         bool use_paged_pack, Stream stream) {
    void* const ks = offset_slot_bytes(kv.k_sink, slot_id, kv.sink_slot_stride_bytes);
    void* const vs = offset_slot_bytes(kv.v_sink, slot_id, kv.sink_slot_stride_bytes);
    void* const kw = offset_slot_bytes(kv.k_win, slot_id, kv.win_slot_stride_bytes);
    void* const vw = offset_slot_bytes(kv.v_win, slot_id, kv.win_slot_stride_bytes);
    if (use_paged_pack) {
        kernels::attn::gqa_pack_kv_paged(
            {.format = kv.format,
             .k = k,
             .v = v,
             .tokens = tokens,
             .pos0 = pos0,
             .block_table = block_table,
             .max_pages = max_pages,
             .k_cache = kv.k_cache,
             .v_cache = kv.v_cache,
             .aux_cache = kv.aux_cache,
             .k_page_stride_bytes = kv.k_page_stride_bytes,
             .v_page_stride_bytes = kv.v_page_stride_bytes,
             .aux_page_stride_bytes = kv.aux_page_stride_bytes,
             .k_sink = ks,
             .v_sink = vs,
             .k_win = kw,
             .v_win = vw,
             .shape = shape},
            stream);
    } else {
        kernels::attn::gqa_pack_kv(
            {.format = kv.format,
             .k = k,
             .v = v,
             .tokens = tokens,
             .pos0 = pos0,
             .pos_dev = pos_dev,
             .k_cache = kv.k_cache,
             .v_cache = kv.v_cache,
             .aux_cache = kv.aux_cache,
             .k_sink = ks,
             .v_sink = vs,
             .k_win = kw,
             .v_win = vw,
             .block_table = block_table,
             .max_pages = max_pages,
             .shape = shape},
            stream);
    }
}

}  // namespace

kernels::attn::WorkspaceBytes Attention::workspace_bytes(int max_m,
                                                         kv::Format format) const noexcept {
    return kernels::attn::workspace_bytes(detail::resolve_facts(facts), detail::resolve_paths(paths),
                                          max_m, max_ctx_tokens, format, shape);
}

void Attention::decode(Ctx& c, const kernels::attn::Decode& args) const {
    if (args.m <= 0) return;
    if (args.m > kernels::attn::k_max_decode_m) {
        throw std::invalid_argument("Attention::decode: m exceeds k_max_decode_m");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    kernels::attn::Decode call = args;
    auto tmp = c.scope();
    const int ctx_rows = call.cache_rows > 0 ? static_cast<int>(call.cache_rows) : max_ctx_tokens;
    const auto wb = kernels::attn::workspace_bytes(f, p, call.m, ctx_rows, call.format, call.shape);
    if (!detail::bind_scratch(c, call.workspace, wb)) return;
    kernels::attn::decode(call, f, p, c.stream);
}

void Attention::decode(Ctx& c, const kernels::attn::Decode& args, const KvView& kv,
                       std::uint32_t* counters, std::size_t counter_bytes) const {
    kernels::attn::Decode call = args;
    call.shape = shape;
    bind_kv_decode(call, kv, window, log_scaling);
    if (counters != nullptr) {
        call.workspace.counters = counters;
        call.workspace.counter_bytes = counter_bytes;
    }
    decode(c, call);
}

void Attention::prefill(Ctx& c, const kernels::attn::Prefill& args) const {
    if (args.tokens <= 0 || c.is_measuring()) return;
    kernels::attn::prefill(args, detail::resolve_facts(facts), detail::resolve_paths(paths),
                           c.stream);
}

void Attention::prefill(Ctx& c, const kernels::attn::Prefill& args, const KvView& kv) const {
    kernels::attn::Prefill call = args;
    call.shape = shape;
    bind_kv_prefill(call, kv, window);
    prefill(c, call);
}

GqaQkvProjOut project_gqa_qkv(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args,
                              bool is_sliding) {
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const gpu::Paths& p = detail::resolve_paths(args.paths);
    const int tokens = args.x_norm.rows;
    const int q_heads = args.shape.q_heads;
    const int kv_heads = args.shape.kv_heads;
    const int head_dim = args.shape.head_dim;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int q_proj_rows = (args.gate_layout == GqaGateLayout::interleaved_q) ? (2 * q_dim) : q_dim;
    const int extra_gate_rows = (args.gate_layout == GqaGateLayout::separate) ? q_dim : 0;
    const int qkv_cols = q_proj_rows + 2 * kv_dim + extra_gate_rows;

    const Bf16* q_src = nullptr;
    const Bf16* k_src = nullptr;
    const Bf16* v_src = nullptr;
    const Bf16* gate_ptr = nullptr;
    int q_stride = q_proj_rows;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    int gate_head_stride = 0;
    int gate_row_stride = 0;

    if (w.has_fused_qkv()) {
        auto qkv_buf = c.alloc<Bf16>(tokens, qkv_cols);
        run_gqa_linear(c, args.x_norm, w.qkv, qkv_buf, args, f, p,
                       args.q8_in == Q8Input::ready);
        q_src = qkv_buf.data;
        k_src = qkv_buf.data + q_proj_rows;
        v_src = qkv_buf.data + q_proj_rows + kv_dim;
        q_stride = qkv_cols;
        k_stride = qkv_cols;
        v_stride = qkv_cols;
        if (args.gate_layout == GqaGateLayout::interleaved_q) {
            gate_ptr = qkv_buf.data + head_dim;
            gate_head_stride = 2 * head_dim;
            gate_row_stride = qkv_cols;
        } else if (args.gate_layout == GqaGateLayout::separate) {
            gate_ptr = qkv_buf.data + q_proj_rows + 2 * kv_dim;
            gate_head_stride = head_dim;
            gate_row_stride = qkv_cols;
        }
    } else {
        auto q_buf = c.alloc<Bf16>(tokens, q_proj_rows);
        auto k_buf = c.alloc<Bf16>(tokens, kv_dim);
        auto v_buf = c.alloc<Bf16>(tokens, kv_dim);
        Tensor<Bf16> g_buf{};
        if (args.gate_layout == GqaGateLayout::separate) {
            g_buf = c.alloc<Bf16>(tokens, q_dim);
        }
        const bool shared_q8 =
            args.q8_in != Q8Input::none &&
            (args.q8_in == Q8Input::ready ||
             prepare_shared_q8(
                 c, args.x_norm,
                 {&w.q, &w.k, &w.v, args.gate_layout == GqaGateLayout::separate ? &w.gate : nullptr}));
        run_gqa_linear(c, args.x_norm, w.q, q_buf, args, f, p, shared_q8);
        run_gqa_linear(c, args.x_norm, w.k, k_buf, args, f, p, shared_q8);
        run_gqa_linear(c, args.x_norm, w.v, v_buf, args, f, p, shared_q8);
        if (args.gate_layout == GqaGateLayout::separate) {
            run_gqa_linear(c, args.x_norm, w.gate, g_buf, args, f, p, shared_q8);
            gate_ptr = g_buf.data;
            gate_head_stride = head_dim;
            gate_row_stride = q_dim;
        } else if (args.gate_layout == GqaGateLayout::interleaved_q) {
            gate_ptr = q_buf.data + head_dim;
            gate_head_stride = 2 * head_dim;
            gate_row_stride = q_proj_rows;
        }
        q_src = q_buf.data;
        k_src = k_buf.data;
        v_src = v_buf.data;
    }

    const bool is_batched = (args.slots_dev != nullptr);
    const bool use_mrope = (args.rope.mrope_thw_dev != nullptr);
    const bool sealed = kv::is_sealed(args.kv.format);
    const bool fmt_direct_ok =
        (args.kv.format == kv::Format::bf16 || args.kv.format == kv::Format::fp8 ||
         args.kv.format == kv::Format::int8);
    const bool direct_store =
        !is_sliding && args.allow_direct_kv_store && args.pf_slices.empty() && !sealed &&
        !use_mrope && fmt_direct_ok && head_dim <= 256 &&
        (!is_batched || (args.block_table != nullptr && args.max_pages > 0));

    const bool alloc_kv = c.is_measuring() || !direct_store;
    auto q_out = c.alloc<Bf16>(tokens, q_dim);
    auto k_out = alloc_kv ? c.alloc<Bf16>(tokens, kv_dim) : Tensor<Bf16>{};
    auto v_out = alloc_kv ? c.alloc<Bf16>(tokens, kv_dim) : Tensor<Bf16>{};

    const int rotary_dim = args.rope.rotary_dim > 0 ? args.rope.rotary_dim : head_dim;
    const int q_head_stride =
        (args.gate_layout == GqaGateLayout::interleaved_q) ? 0 : head_dim;

    if (!c.is_measuring()) {
        kernels::attn::QsaDirectKvStore dks{};
        if (direct_store) {
            dks = kernels::attn::QsaDirectKvStore{
                .k_cache = args.kv.k_cache,
                .v_cache = args.kv.v_cache,
                .aux_cache = args.kv.aux_cache,
                .kv_fmt = args.kv.format,
                .kv_pos0 = args.pos0,
                .kv_pos_dev = args.pos_dev,
                .block_tables = args.block_table,
                .max_pages_per_slot = args.max_pages,
                .k_page_stride_bytes = args.kv.k_page_stride_bytes,
                .v_page_stride_bytes = args.kv.v_page_stride_bytes,
                .aux_page_stride_bytes = args.kv.aux_page_stride_bytes,
            };
        }

        if (args.phase == GqaPhase::prefill && !args.pf_slices.empty()) {
            for (const PrefillSlotSlice& sl : args.pf_slices) {
                if (sl.tokens <= 0) continue;
                const auto* sq = detail::as_bf16(q_src) + static_cast<std::size_t>(sl.offset) * q_stride;
                const auto* sk = detail::as_bf16(k_src) + static_cast<std::size_t>(sl.offset) * k_stride;
                const auto* sv = detail::as_bf16(v_src) + static_cast<std::size_t>(sl.offset) * v_stride;
                auto* dq = detail::as_bf16(q_out.data) + static_cast<std::size_t>(sl.offset) * q_dim;
                auto* dk = detail::as_bf16(k_out.data) + static_cast<std::size_t>(sl.offset) * kv_dim;
                auto* dv = detail::as_bf16(v_out.data) + static_cast<std::size_t>(sl.offset) * kv_dim;
                const std::int64_t slice_rope_pos0 =
                    static_cast<std::int64_t>(sl.start_pos) +
                    rope_delta_for(args.rope.slot_rope_deltas_host, sl.slot_id);
                kernels::attn::qsa_qkv_prep_bf16(
                    sq, q_stride, sk, k_stride, sv, v_stride, w.q_norm, w.k_norm, dq, dk, dv,
                    sl.tokens, q_heads, kv_heads, head_dim, rotary_dim, args.rms_norm_eps,
                    args.rope.theta, slice_rope_pos0, nullptr, args.rope.apply_rope && !use_mrope,
                    c.stream, nullptr, nullptr, args.rope.qk_scale_factor, args.rope.kind,
                    q_head_stride);
                if (use_mrope) {
                    kernels::rope::apply_imrope_neox_bf16(
                        dq, dk, args.rope.mrope_thw_dev + static_cast<std::size_t>(sl.offset) * 3u,
                        sl.tokens, q_heads, kv_heads, head_dim, rotary_dim, args.rope.theta,
                        c.stream);
                }
            }
        } else if (is_batched) {
            kernels::attn::qsa_qkv_prep_slots_bf16(
                detail::as_bf16(q_src), q_stride, detail::as_bf16(k_src), k_stride,
                detail::as_bf16(v_src), v_stride, w.q_norm, w.k_norm, detail::as_bf16(q_out.data),
                detail::as_bf16(k_out.data), detail::as_bf16(v_out.data), args.slots_dev,
                args.bucket_slots, tokens, q_heads, kv_heads, head_dim, rotary_dim,
                args.rms_norm_eps, args.rope.theta, args.rope.apply_rope, c.stream,
                direct_store ? &dks : nullptr, args.slot_trees_dev, args.rope.slot_rope_deltas_dev,
                args.rope.qk_scale_factor, args.rope.kind, q_head_stride);
        } else {
            const std::int64_t rope_pos0 =
                args.pos_dev != nullptr
                    ? std::int64_t{0}
                    : (args.pos0 + rope_delta_for(args.rope.slot_rope_deltas_host, args.slot_id));
            const std::int64_t* const rope_pos_dev =
                args.rope_pos_dev != nullptr ? args.rope_pos_dev : args.pos_dev;
            kernels::attn::qsa_qkv_prep_bf16(
                detail::as_bf16(q_src), q_stride, detail::as_bf16(k_src), k_stride,
                detail::as_bf16(v_src), v_stride, w.q_norm, w.k_norm, detail::as_bf16(q_out.data),
                detail::as_bf16(k_out.data), detail::as_bf16(v_out.data), tokens, q_heads,
                kv_heads, head_dim, rotary_dim, args.rms_norm_eps, args.rope.theta, rope_pos0,
                rope_pos_dev, args.rope.apply_rope && !use_mrope, c.stream,
                args.solo_tree_spec != nullptr ? args.solo_tree_spec->depth : nullptr,
                direct_store ? &dks : nullptr, args.rope.qk_scale_factor, args.rope.kind,
                q_head_stride);
            if (use_mrope) {
                kernels::rope::apply_imrope_neox_bf16(
                    detail::as_bf16(q_out.data), detail::as_bf16(k_out.data),
                    args.rope.mrope_thw_dev, tokens, q_heads, kv_heads, head_dim, rotary_dim,
                    args.rope.theta, c.stream);
            }
        }
    }

    return GqaQkvProjOut{
        .q = q_out,
        .k = k_out,
        .v = v_out,
        .gate = gate_ptr,
        .gate_head_stride = gate_head_stride,
        .gate_row_stride = gate_row_stride,
        .direct_kv_stored = direct_store,
    };
}

void run_gqa_swa_attn(Ctx& c, const GqaQkvProjOut& qkv, const GqaLayerArgs& args,
                      const GqaSwaAttnArgs& swa, Tensor<Bf16> attn_out) {
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const int tokens = qkv.q.rows;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(args.shape.head_dim));
    const bool is_batched = (args.slots_dev != nullptr);

    if (is_batched) {
        auto ws = c.alloc_ws(kernels::attn::gqa_decode_paged_scratch_bytes(tokens, args.shape));
        if (!c.is_measuring()) {
            kernels::attn::GqaDecodePaged dp{};
            dp.q = detail::as_bf16(qkv.q.data);
            dp.gate = detail::as_bf16(qkv.gate);
            dp.gate_head_stride = qkv.gate_head_stride;
            dp.gate_row_stride = qkv.gate_row_stride;
            dp.format = kv::Format::bf16;
            dp.k_cache = swa.k_cache;
            dp.v_cache = swa.v_cache;
            dp.k_win_base = swa.k_win;
            dp.v_win_base = swa.v_win;
            dp.win_slot_stride_bytes = 0;
            dp.slots_dev = args.slots_dev;
            dp.slot_trees = args.slot_trees_dev;
            dp.bucket_slots = args.bucket_slots;
            dp.max_rows = tokens;
            dp.scale = attn_scale;
            dp.scratch = ws.data;
            dp.scratch_bytes = ws.bytes;
            dp.out = detail::as_bf16(attn_out.data);
            dp.shape = args.shape;
            dp.sms = f.sms;
            dp.window = swa.window_tokens;
            dp.ring_slot_stride_bytes = swa.ring_slot_stride_bytes;
            (void)kernels::attn::gqa_decode_paged(dp, c.stream);
        }
        return;
    }

    if (!swa.use_prefill_kernel) {
        auto ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, args.shape));
        if (!c.is_measuring()) {
            kernels::attn::GqaDecode gd{};
            gd.q = detail::as_bf16(qkv.q.data);
            gd.gate = detail::as_bf16(qkv.gate);
            gd.gate_head_stride = qkv.gate_head_stride;
            gd.gate_row_stride = qkv.gate_row_stride;
            gd.m = tokens;
            gd.format = kv::Format::bf16;
            gd.k_cache = swa.k_cache;
            gd.v_cache = swa.v_cache;
            gd.k_win = swa.k_win;
            gd.v_win = swa.v_win;
            gd.pos0 = args.pos0;
            gd.pos_dev = args.pos_dev;
            gd.max_ctx_tokens = swa.window_tokens + tokens - 1;
            gd.scale = attn_scale;
            gd.scratch = ws.data;
            gd.scratch_bytes = ws.bytes;
            gd.out = detail::as_bf16(attn_out.data);
            gd.tree_attn_mask = args.solo_tree_spec != nullptr ? args.solo_tree_spec->attn_mask : nullptr;
            gd.shape = args.shape;
            gd.sms = f.sms;
            gd.window = swa.window_tokens;
            (void)kernels::attn::gqa_decode(gd, c.stream);
        }
        return;
    }

    if (!c.is_measuring()) {
        kernels::attn::GqaPrefill gp{};
        gp.q = detail::as_bf16(qkv.q.data);
        gp.gate = detail::as_bf16(qkv.gate);
        gp.gate_head_stride = qkv.gate_head_stride;
        gp.gate_row_stride = qkv.gate_row_stride;
        gp.format = kv::Format::bf16;
        gp.k_cache = swa.k_cache;
        gp.v_cache = swa.v_cache;
        gp.tokens = tokens;
        gp.pos0 = static_cast<int>(swa.staged_pos0);
        gp.pos_dev = swa.staged_pos_dev;
        gp.kv_len = swa.staged_kv_len;
        gp.scale = attn_scale;
        gp.out = detail::as_bf16(attn_out.data);
        gp.shape = args.shape;
        gp.cc = f.cc();
        gp.window = swa.window_tokens;
        kernels::attn::gqa_prefill(gp, c.stream);
    }
}

void finish_gqa_o_proj(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args,
                       Tensor<const Bf16> attn_out, bool o_q8_ready) {
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const gpu::Paths& p = detail::resolve_paths(args.paths);
    const int tokens = attn_out.rows;
    const int hidden = args.h.cols;
    const int q_dim = args.shape.q_heads * args.shape.head_dim;

    if (args.tail == GqaTail::crop_last) {
        auto attn_last = c.alloc<Bf16>(1, q_dim);
        auto h_last = c.alloc<Bf16>(1, hidden);
        if (!c.is_measuring()) {
            kernels::norm::select_row_bf16(detail::as_bf16(attn_out.data), tokens - 1, q_dim,
                                           detail::as_bf16(attn_last.data), c.stream);
            kernels::norm::select_row_bf16(detail::as_bf16(args.h.data), tokens - 1, hidden,
                                           detail::as_bf16(h_last.data), c.stream);
            CUDA_CHECK(cudaMemcpyAsync(args.h.data, h_last.data,
                                       static_cast<std::size_t>(hidden) * sizeof(Bf16),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        if (args.active_rows_out != nullptr) *args.active_rows_out = 1;
        if (args.cropped_last_out != nullptr) *args.cropped_last_out = true;
        Tensor<Bf16> sub_v{args.o_out.data, 1, hidden};
        run_gqa_linear(c, attn_last, w.o, sub_v, args, f, p, false);
        return;
    }

    Tensor<Bf16> o_dst = args.o_out.has_data() ? Tensor<Bf16>{args.o_out.data, tokens, hidden}
                                               : c.alloc<Bf16>(tokens, hidden);
    run_gqa_linear(c, attn_out, w.o, o_dst, args, f, p, o_q8_ready);

    if (args.post_norm_w != nullptr && args.post_norm_out.has_data()) {
        if (!c.is_measuring()) {
            const auto post_q8 = q8_scratch_if(c, args.q8_in != Q8Input::none && args.want_post_q8);
            const bool ready = kernels::norm::hc_post_combine(
                detail::as_bf16(args.h.data), nullptr, detail::as_bf16(o_dst.data), nullptr,
                nullptr, nullptr, args.post_norm_w, detail::as_bf16(args.post_norm_out.data),
                tokens, hidden, 1, args.rms_norm_eps, c.stream, post_q8.qs, post_q8.ds, nullptr);
            if (args.post_q8_ready_out != nullptr) *args.post_q8_ready_out = ready;
        }
    }
}

void run_gqa_layer(Ctx& c, const GqaLayerWeights& w, const GqaLayerArgs& args) {
    auto sc = c.scope();
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const int tokens = args.x_norm.rows;
    const int q_dim = args.shape.q_heads * args.shape.head_dim;
    const int kv_dim = args.shape.kv_heads * args.shape.head_dim;
    const bool is_batched = (args.slots_dev != nullptr);

    const GqaQkvProjOut qkv = project_gqa_qkv(c, w, args, false);
    const bool is_prefill = (args.phase == GqaPhase::prefill);

    if (args.tail == GqaTail::skip_last) {
        if (!c.is_measuring() && !qkv.direct_kv_stored) {
            pack_full_kv_single(args.kv, args.shape, detail::as_bf16(qkv.k.data),
                                detail::as_bf16(qkv.v.data), tokens, args.pos0, args.pos_dev,
                                args.block_table, args.max_pages, args.slot_id,
                                args.block_table != nullptr, c.stream);
        }
        return;
    }

    auto attn_out = c.alloc<Bf16>(tokens, q_dim);

    std::size_t attn_ws_bytes = 0;
    if (is_prefill) {
        const int est_kv_len =
            args.kv_len > 0 ? args.kv_len : static_cast<int>(args.pos0) + tokens;
        attn_ws_bytes = kernels::attn::gqa_prefill_scratch_bytes(
            args.kv.format, std::max(1, est_kv_len), args.shape);
    } else if (is_batched) {
        attn_ws_bytes = kernels::attn::gqa_decode_paged_scratch_bytes(tokens, args.shape);
    } else if (tokens <= kernels::attn::k_gqa_max_m) {
        attn_ws_bytes = kernels::attn::gqa_decode_scratch_bytes(tokens, args.shape);
    } else {
        const int est_kv_len = args.pos_dev != nullptr
                                   ? args.kv.max_ctx_tokens
                                   : (static_cast<int>(args.pos0) + tokens);
        attn_ws_bytes = kernels::attn::gqa_prefill_scratch_bytes(
            args.kv.format, std::max(1, est_kv_len), args.shape);
    }
    auto attn_ws = attn_ws_bytes > 0 ? c.alloc_ws(attn_ws_bytes) : Workspace{};

    const bool want_o_q8 = args.q8_in != Q8Input::none && !is_prefill &&
                           kernels::dense::can_prepare_q8_1(w.o, tokens);
    const auto o_q8 = q8_scratch_if(c, !c.is_measuring() && want_o_q8);
    bool o_q8_ready = false;

    if (!c.is_measuring()) {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(args.shape.head_dim));
        if (is_prefill && !args.pf_slices.empty()) {
            for (const PrefillSlotSlice& sl : args.pf_slices) {
                if (sl.tokens <= 0) continue;
                const auto* dq =
                    detail::as_bf16(qkv.q.data) + static_cast<std::size_t>(sl.offset) * q_dim;
                const auto* dk =
                    detail::as_bf16(qkv.k.data) + static_cast<std::size_t>(sl.offset) * kv_dim;
                const auto* dv =
                    detail::as_bf16(qkv.v.data) + static_cast<std::size_t>(sl.offset) * kv_dim;
                auto* dout =
                    detail::as_bf16(attn_out.data) + static_cast<std::size_t>(sl.offset) * q_dim;
                const auto* sgate =
                    qkv.gate != nullptr
                        ? (detail::as_bf16(qkv.gate) +
                           static_cast<std::size_t>(sl.offset) * qkv.gate_row_stride)
                        : nullptr;
                const std::int32_t* bt =
                    sl.block_table != nullptr
                        ? sl.block_table
                        : (args.block_table +
                           static_cast<std::size_t>(sl.slot_id) * args.max_pages);
                pack_full_kv_single(args.kv, args.shape, dk, dv, sl.tokens, sl.start_pos, nullptr,
                                    bt, args.max_pages, sl.slot_id, true, c.stream);
                void* const ks = offset_slot_bytes(args.kv.k_sink, sl.slot_id, args.kv.sink_slot_stride_bytes);
                void* const vs = offset_slot_bytes(args.kv.v_sink, sl.slot_id, args.kv.sink_slot_stride_bytes);
                void* const kw = offset_slot_bytes(args.kv.k_win, sl.slot_id, args.kv.win_slot_stride_bytes);
                void* const vw = offset_slot_bytes(args.kv.v_win, sl.slot_id, args.kv.win_slot_stride_bytes);
                kernels::attn::gqa_prefill(
                    {.q = dq,
                     .gate = sgate,
                     .gate_head_stride = qkv.gate_head_stride,
                     .gate_row_stride = qkv.gate_row_stride,
                     .format = args.kv.format,
                     .k_cache = args.kv.k_cache,
                     .v_cache = args.kv.v_cache,
                     .aux_cache = args.kv.aux_cache,
                     .k_sink = ks,
                     .v_sink = vs,
                     .k_win = kw,
                     .v_win = vw,
                     .tokens = sl.tokens,
                     .pos0 = sl.start_pos,
                     .pos_dev = nullptr,
                     .kv_len = sl.start_pos + sl.tokens,
                     .scale = attn_scale,
                     .out = dout,
                     .shape = args.shape,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .block_table = bt,
                     .max_pages = args.max_pages,
                     .k_page_stride_bytes = args.kv.k_page_stride_bytes,
                     .v_page_stride_bytes = args.kv.v_page_stride_bytes,
                     .aux_page_stride_bytes = args.kv.aux_page_stride_bytes,
                     .cc = f.cc()},
                    c.stream);
            }
        } else if (is_batched) {
            if (!qkv.direct_kv_stored) {
                kernels::attn::gqa_pack_kv_slots(
                    {.format = args.kv.format,
                     .k = detail::as_bf16(qkv.k.data),
                     .v = detail::as_bf16(qkv.v.data),
                     .slots_dev = args.slots_dev,
                     .bucket_slots = args.bucket_slots,
                     .max_rows = tokens,
                     .block_tables = args.block_table,
                     .max_pages_per_slot = args.max_pages,
                     .k_cache = args.kv.k_cache,
                     .v_cache = args.kv.v_cache,
                     .aux_cache = args.kv.aux_cache,
                     .k_page_stride_bytes = args.kv.k_page_stride_bytes,
                     .v_page_stride_bytes = args.kv.v_page_stride_bytes,
                     .aux_page_stride_bytes = args.kv.aux_page_stride_bytes,
                     .k_sink_base = args.kv.k_sink,
                     .v_sink_base = args.kv.v_sink,
                     .sink_slot_stride_bytes = args.kv.sink_slot_stride_bytes,
                     .k_win_base = args.kv.k_win,
                     .v_win_base = args.kv.v_win,
                     .win_slot_stride_bytes = args.kv.win_slot_stride_bytes,
                     .seal_kv_stash = args.kv.seal_kv_stash,
                     .shape = args.shape},
                    c.stream);
            }
            o_q8_ready = kernels::attn::gqa_decode_paged(
                {.q = detail::as_bf16(qkv.q.data),
                 .gate = detail::as_bf16(qkv.gate),
                 .gate_head_stride = qkv.gate_head_stride,
                 .gate_row_stride = qkv.gate_row_stride,
                 .format = args.kv.format,
                 .k_cache = args.kv.k_cache,
                 .v_cache = args.kv.v_cache,
                 .aux_cache = args.kv.aux_cache,
                 .k_page_stride_bytes = args.kv.k_page_stride_bytes,
                 .v_page_stride_bytes = args.kv.v_page_stride_bytes,
                 .aux_page_stride_bytes = args.kv.aux_page_stride_bytes,
                 .k_sink_base = args.kv.k_sink,
                 .v_sink_base = args.kv.v_sink,
                 .sink_slot_stride_bytes = args.kv.sink_slot_stride_bytes,
                 .k_win_base = args.kv.k_win,
                 .v_win_base = args.kv.v_win,
                 .win_slot_stride_bytes = args.kv.win_slot_stride_bytes,
                 .seal_kv_stash = args.kv.seal_kv_stash,
                 .block_tables = args.block_table,
                 .max_pages_per_slot = args.max_pages,
                 .slots_dev = args.slots_dev,
                 .slot_trees = args.slot_trees_dev,
                 .bucket_slots = args.bucket_slots,
                 .max_rows = tokens,
                 .scale = attn_scale,
                 .scratch = attn_ws.data,
                 .scratch_bytes = attn_ws.bytes,
                 .out = detail::as_bf16(attn_out.data),
                 .q8_qs = o_q8.qs,
                 .q8_ds = o_q8.ds,
                 .shape = args.shape,
                 .sms = f.sms},
                c.stream);
        } else {
            if (!qkv.direct_kv_stored) {
                pack_full_kv_single(args.kv, args.shape, detail::as_bf16(qkv.k.data),
                                    detail::as_bf16(qkv.v.data), tokens, args.pos0, args.pos_dev,
                                    args.block_table, args.max_pages, args.slot_id,
                                    is_prefill && args.block_table != nullptr, c.stream);
            }
            void* const ks = offset_slot_bytes(args.kv.k_sink, args.slot_id, args.kv.sink_slot_stride_bytes);
            void* const vs = offset_slot_bytes(args.kv.v_sink, args.slot_id, args.kv.sink_slot_stride_bytes);
            void* const kw = offset_slot_bytes(args.kv.k_win, args.slot_id, args.kv.win_slot_stride_bytes);
            void* const vw = offset_slot_bytes(args.kv.v_win, args.slot_id, args.kv.win_slot_stride_bytes);
            const bool use_prefill_kernel = is_prefill || tokens > kernels::attn::k_gqa_max_m;
            if (use_prefill_kernel) {
                const int eff_kv_len =
                    is_prefill
                        ? (args.kv_len > 0 ? args.kv_len : static_cast<int>(args.pos0) + tokens)
                        : (args.pos_dev != nullptr
                               ? (args.kv.mapped_ctx_tokens > 0 ? args.kv.mapped_ctx_tokens : 0)
                               : static_cast<int>(args.pos0) + tokens);
                kernels::attn::gqa_prefill(
                    {.q = detail::as_bf16(qkv.q.data),
                     .gate = detail::as_bf16(qkv.gate),
                     .gate_head_stride = qkv.gate_head_stride,
                     .gate_row_stride = qkv.gate_row_stride,
                     .format = args.kv.format,
                     .k_cache = args.kv.k_cache,
                     .v_cache = args.kv.v_cache,
                     .aux_cache = args.kv.aux_cache,
                     .k_sink = ks,
                     .v_sink = vs,
                     .k_win = kw,
                     .v_win = vw,
                     .tokens = tokens,
                     .pos0 = (args.pos_dev != nullptr && args.kv.mapped_ctx_tokens == 0)
                                 ? 0
                                 : static_cast<int>(args.pos0),
                     .pos_dev = args.pos_dev,
                     .kv_len = eff_kv_len,
                     .scale = attn_scale,
                     .out = detail::as_bf16(attn_out.data),
                     .shape = args.shape,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .block_table = args.block_table,
                     .max_pages = args.max_pages,
                     .k_page_stride_bytes = args.kv.k_page_stride_bytes,
                     .v_page_stride_bytes = args.kv.v_page_stride_bytes,
                     .aux_page_stride_bytes = args.kv.aux_page_stride_bytes,
                     .cc = f.cc()},
                    c.stream);
            } else {
                o_q8_ready = kernels::attn::gqa_decode(
                    {.q = detail::as_bf16(qkv.q.data),
                     .gate = detail::as_bf16(qkv.gate),
                     .gate_head_stride = qkv.gate_head_stride,
                     .gate_row_stride = qkv.gate_row_stride,
                     .m = tokens,
                     .format = args.kv.format,
                     .k_cache = args.kv.k_cache,
                     .v_cache = args.kv.v_cache,
                     .aux_cache = args.kv.aux_cache,
                     .k_sink = ks,
                     .v_sink = vs,
                     .k_win = kw,
                     .v_win = vw,
                     .pos0 = args.pos0,
                     .pos_dev = args.pos_dev,
                     .max_ctx_tokens = args.kv.max_ctx_tokens,
                     .scale = attn_scale,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .out = detail::as_bf16(attn_out.data),
                     .q8_qs = o_q8.qs,
                     .q8_ds = o_q8.ds,
                     .tree_attn_mask =
                         args.solo_tree_spec != nullptr ? args.solo_tree_spec->attn_mask : nullptr,
                     .block_table = args.block_table,
                     .max_pages = args.max_pages,
                     .shape = args.shape,
                     .sms = f.sms},
                    c.stream);
            }
        }
    }

    finish_gqa_o_proj(c, w, args, attn_out, o_q8_ready);
}

}  // namespace seppia::nn
