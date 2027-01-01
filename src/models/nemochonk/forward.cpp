#include "models/nemochonk/internal.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/names.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/l2_window.h"
#include "cuda/probe.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/norm/norm.h"
#include "models/common/reclaim.h"
#include "weights/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

seppia::kernels::attn::GqaShape make_gqa_shape(const ModelConfig& m) noexcept {
    return {m.q_heads, m.kv_heads, m.head_dim};
}

kernels::GdpShape make_gdp_shape(const ModelConfig& m, const ArchConfig& arch) noexcept {
    return {
        .heads = m.gdn_k_heads,
        .qk_dim = m.gdn_head_dim,
        .v_dim = arch.gdp_v_head_dim,
        .num_updates = arch.num_householder,
        .conv_k = m.gdn_conv_k,
        .rms_eps = m.rms_norm_eps,
        .decay_min = arch.gdp_decay_min,
    };
}

constexpr bool wants_sparse_dsa(int total_ctx_tokens, const ModelConfig& m) noexcept {
    return total_ctx_tokens > m.indexer_budget;
}

constexpr seppia::kernels::moe::Shape make_latent_moe_shape(const ArchConfig& arch,
                                                            const ModelConfig& model) noexcept {
    return {
        .hidden = arch.moe_latent_dim,
        .inter = arch.moe_inter_size,
        .experts = model.experts,
        .top_k = model.top_k,
        .softcap_act = false,
        .swiglu_limit = 0.0f,
        .act = Activation::squared_relu_tanh,
        .act_clamp = arch.act_clamp,
    };
}

bool can_use_cached_decode(const LatentMoeWeights& moe_w, int rows,
                           const seppia::kernels::moe::Shape& mshape) noexcept {
    if (!moe_w.cache.active()) return false;
    const int max_decode_rows = std::max(seppia::kernels::moe::decode_chunk_limit(moe_w.experts, mshape),
                                         seppia::kernels::dense::k_max_batch_decode_m);
    return rows <= max_decode_rows &&
           nn::fits_moe_decode_cache(true, moe_w.cache.min_occupied_slots,
                                     moe_w.cache.fetch_scratch_slots, mshape.experts, rows,
                                     mshape.top_k);
}

bool is_side_stream_safe_dense(const weights::Dense& w) noexcept {
    using F = weights::QuantFormat;
    if (w.format == F::exl3) return true;
    if (w.layout != weights::DenseLayout::row_major) return false;
    return w.format == F::fp8 || w.format == F::fp8_block || w.format == F::mxfp8 ||
           w.format == F::mxfp8_block32 || w.format == F::nvfp4;
}

const StackedProjGroup& mixer_in_proj_of(const LayerWeights& lw) noexcept {
    return (lw.mixer == MixerKind::gdp) ? lw.gdp.in_proj : lw.dsa.in_proj;
}

void launch_latent_router_chunked(const __nv_bfloat16* x_bf16, int rows,
                                  const __nv_bfloat16* router_w, const float* router_bias,
                                  int32_t* idx_dst, float* wts_dst, const ModelConfig& model,
                                  const State& st, const gpu::Facts& facts,
                                  const gpu::Paths& paths, Stream stream) {
    const seppia::kernels::dense::Workspace rws{st.router_scratch, st.router_scratch_bytes,
                                                st.router_counters, st.router_counter_bytes};
    constexpr int k_router_strip = seppia::kernels::dense::k_max_batch_decode_m;
    for (int off = 0; off < rows; off += k_router_strip) {
        const int slice = std::min(k_router_strip, rows - off);
        seppia::kernels::dense::router(
            {
                .x_bf16 = x_bf16 + static_cast<std::size_t>(off) * model.hidden,
                .m = slice,
                .w_bf16 = router_w,
                .bias = router_bias,
                .idx = idx_dst + static_cast<std::size_t>(off) * model.top_k,
                .wts = wts_dst + static_cast<std::size_t>(off) * model.top_k,
                .hidden = model.hidden,
                .experts = model.experts,
                .top_k = model.top_k,
                .workspace = rws,
                .score = model.router_score,
                .routed_scaling_factor = model.routed_scaling_factor,
            },
            facts, paths, stream);
    }
}

void run_sqrelu_mlp(nn::Ctx& c, const weights::Dense& w1, const weights::Dense& w2, float act_clamp,
                    nn::Tensor<const __nv_bfloat16> x, const seppia::kernels::dense::Q8Scratch* x_q8,
                    nn::Tensor<__nv_bfloat16> out, const gpu::Facts& facts,
                    const gpu::Paths& paths, bool prefer_a16_decode = false) {
    const int rows = x.rows;
    const int hidden = w1.rows;
    if (x_q8 != nullptr && x_q8->qs != nullptr && x_q8->ds != nullptr &&
        rows <= k_max_decode_m && seppia::kernels::dense::can_prepare_q8_1(w1, rows)) {
        auto sc = c.scope();
        auto h = c.alloc<__nv_bfloat16>(rows, hidden);
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_bf16_prepared(x.data, rows, x.cols, w1, h.data, *x_q8,
                                                       facts, paths, c.stream);
        }
        if ((hidden & 31) == 0 && seppia::kernels::dense::can_prepare_q8_1(w2, rows)) {
            auto q8_ws = c.alloc_ws(seppia::kernels::dense::q8_1_scratch_bytes(rows, hidden));
            if (!c.is_measuring()) {
                const auto act_q8 =
                    seppia::kernels::dense::bind_q8_1_scratch(q8_ws.data, q8_ws.bytes, rows, hidden);
                seppia::kernels::norm::squared_relu_tanh_to_q8_1(
                    h.data, rows, hidden, act_clamp, act_q8.qs, act_q8.ds,
                    seppia::kernels::dense::q8_1_needs_sum(w2.format), c.stream);
                seppia::kernels::dense::gemv_bf16_prepared(h.data, rows, hidden, w2, out.data,
                                                           act_q8, facts, paths, c.stream);
            }
            return;
        }
        if (!c.is_measuring()) {
            seppia::kernels::norm::squared_relu_tanh(h.data, h.numel(), act_clamp, c.stream);
        }
        nn::Linear{.w = w2, .facts = &facts, .paths = &paths, .prefer_a16_decode = prefer_a16_decode}
            .forward(c, h, out);
        return;
    }
    nn::Mlp{
        .fc1 = nn::Linear{.w = w1,
                          .facts = &facts,
                          .paths = &paths,
                          .prefer_a16_decode = prefer_a16_decode},
        .up = {},
        .fc2 = nn::Linear{.w = w2,
                          .facts = &facts,
                          .paths = &paths,
                          .prefer_a16_decode = prefer_a16_decode},
        .act = Activation::squared_relu_tanh,
        .chunk_rows = 4096,
        .act_clamp = act_clamp,
    }
        .forward(c, x, out);
}

struct PrefillIoLayout {
    std::size_t tok_off = 0;
    std::size_t emb_off = 0;
    std::size_t y_off = 0;
    std::size_t brk_off = 0;
    std::size_t end_off = 0;
    std::size_t st_off = 0;
    std::size_t total_bytes = 0;
};

PrefillIoLayout layout_prefill_io(int target, int hidden) {
    const int rows = std::max(target, 64);
    const std::size_t row_bytes =
        checked::mul(checked::narrow<std::size_t>(hidden), sizeof(uint16_t));
    Bump pb;
    PrefillIoLayout l{};
    l.tok_off =
        weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), sizeof(int32_t)));
    l.emb_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.y_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.brk_off = weights::bump_offset(pb, row_bytes);
    l.end_off = weights::bump_offset(pb, row_bytes);
    l.st_off = weights::bump_offset(pb, 2u * sizeof(int32_t));
    l.total_bytes = pb.offset;
    return l;
}

void release_prefill_scratch(State& st) noexcept {
    st.prefill_scratch = cuda::Arena{};
    st.prefill_io_arena = cuda::Arena{};
    st.prefill_taps_arena = cuda::Arena{};
    st.prefill_tok_dev = nullptr;
    st.prefill_emb_dev = nullptr;
    st.prefill_y_dev = nullptr;
    st.vision_break_emb_dev = nullptr;
    st.vision_end_emb_dev = nullptr;
    st.vision_special_tok_dev = nullptr;
    st.prefill_scratch_hwm = 0;
    st.dev_prefill_taps = nullptr;
    st.dev_prefill_taps_cap_rows = 0;
}

}  // namespace

void Model::stage_step_in(Stream s) {
    if (step_io_.is_mapped) {
        step_io_.emit_mapped_in(state_->step_in_dev, s);
    } else {
        step_io_.stage_in(state_->step_in_dev, s);
    }
}

void Model::embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens, int rows,
                                 nn::Tensor<__nv_bfloat16> out) {
    nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
    if (weights_->embed_on_host) {
        if (!host_tokens.empty()) {
            emb.forward_host(c, host_tokens, out);
        } else if (!c.is_measuring()) {
            const std::size_t bytes = static_cast<std::size_t>(rows) *
                                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(out.data, state_->dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        return;
    }
    emb.forward(c, tok_dev, rows, out);
}

void Model::run_gdp_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> out, int rows, bool is_prefill, bool defer_gdp,
                          const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                          int slot_id, const seppia::kernels::dense::Q8Scratch* x_q8,
                          const seppia::kernels::TreeSpec* tree_spec_dev) {
    auto sc = c.scope();
    const kernels::GdpShape gshape = make_gdp_shape(model_, weights_->arch);
    const int ch = gshape.channels();
    const int out_dim = gshape.out_dim();
    const auto gi = static_cast<std::size_t>(lw.gdp_index);

    std::array<__nv_bfloat16*, 6> sl{};
    lw.gdp.in_proj.forward(c, x, facts(), paths(), sl, 3, x_q8, !is_prefill);
    __nv_bfloat16* const qkv_raw = sl[0];
    const __nv_bfloat16* const z = sl[3];
    const __nv_bfloat16* const a = sl[4];
    const __nv_bfloat16* const b = sl[5];

    if (lw.gdp.v_needs_runtime_reorder) {
        const int v_all = gshape.v_all_dim();
        const int v_col_off = gshape.q_dim() + gshape.k_dim();
        auto v_tmp = c.alloc<__nv_bfloat16>(rows, v_all);
        auto v_ord = c.alloc<__nv_bfloat16>(rows, v_all);
        if (!c.is_measuring()) {
            kernels::strided_slice_rows_bf16(qkv_raw, ch, v_tmp.data, v_col_off, v_all, rows,
                                             c.stream);
            kernels::reorder_updates_rows_bf16(v_tmp.data, v_ord.data, rows, gshape.heads,
                                               gshape.num_updates, gshape.v_dim, c.stream);
            const std::size_t v_row_bytes = static_cast<std::size_t>(v_all) * sizeof(uint16_t);
            const std::size_t qkv_pitch = static_cast<std::size_t>(ch) * sizeof(uint16_t);
            if (rows == 1) {
                CUDA_CHECK(cudaMemcpyAsync(qkv_raw + v_col_off, v_ord.data, v_row_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(qkv_raw + v_col_off, qkv_pitch, v_ord.data,
                                             v_row_bytes, v_row_bytes,
                                             static_cast<std::size_t>(rows),
                                             cudaMemcpyDeviceToDevice, c.stream));
            }
        }
    }

    const bool enable_pdl = !is_prefill && paths().pdl;
    const bool use_fused_solo =
        !is_prefill && !defer_gdp && rows == 1 && (slots_dev == nullptr || bucket_slots == 1);
    const bool use_wo_q8 = !is_prefill && rows <= k_max_decode_m && (out_dim & 31) == 0 &&
                           seppia::kernels::dense::can_prepare_q8_1(lw.gdp.wo, rows);

    nn::Tensor<__nv_bfloat16> qkv_conv{};
    nn::Tensor<__nv_bfloat16> gdp_out{};
    nn::Tensor<float> gdp_out_f32{};
    if (!use_fused_solo) {
        qkv_conv = c.alloc<__nv_bfloat16>(rows, ch);
        if (is_prefill) {
            gdp_out = c.alloc<__nv_bfloat16>(rows, out_dim);
        } else {
            gdp_out_f32 = c.alloc<float>(rows, out_dim);
        }
    }
    auto gated = c.alloc<__nv_bfloat16>(rows, out_dim);
    const std::size_t wy_ws_bytes =
        is_prefill ? kernels::gdp_prefill_wy_scratch_bytes(
                         std::min(rows, kernels::k_wy_strip_tokens), gshape)
                   : 0u;
    auto wy_ws = wy_ws_bytes > 0 ? c.alloc_ws(wy_ws_bytes) : nn::Workspace{};
    auto wo_q8_ws = use_wo_q8
                        ? c.alloc_ws(seppia::kernels::dense::q8_1_scratch_bytes(rows, out_dim))
                        : nn::Workspace{};
    const auto wo_q8 =
        use_wo_q8 ? seppia::kernels::dense::bind_q8_1_scratch(wo_q8_ws.data, wo_q8_ws.bytes, rows,
                                                              out_dim)
                  : seppia::kernels::dense::Q8Scratch{};
    const bool wo_needs_sum = use_wo_q8 && seppia::kernels::dense::q8_1_needs_sum(lw.gdp.wo.format);

    if (!c.is_measuring()) {
        const int64_t conv_off = static_cast<int64_t>(slot_id) * state_->gdp_conv_slot_stride;
        const int64_t rec_off = static_cast<int64_t>(slot_id) * state_->gdp_rec_slot_stride;
        auto stash_ab = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->gdp_a_stash[gi], a,
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(gshape.heads) *
                    sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(
                state_->gdp_b_stash[gi], b,
                static_cast<std::size_t>(rows) *
                    static_cast<std::size_t>(gshape.num_updates * gshape.heads) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, c.stream));
        };

        if (is_prefill) {
            float* const cstate = state_->gdp_conv[gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            seppia::kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate, qkv_conv.data,
                                              rows, ch, gshape.conv_k, c.stream);
            kernels::gdp_prefill_wy(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias, rstate,
                                    gdp_out.data, rows, gshape, wy_ws.data, wy_ws.bytes, c.stream);
            kernels::gdp_mamba2_norm_gate(gdp_out.data, z, lw.gdp.o_norm, gated.data, rows,
                                          gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream);
        } else if (use_fused_solo) {
            float* const cstate =
                slots_dev != nullptr ? state_->gdp_conv[gi] : (state_->gdp_conv[gi] + conv_off);
            float* const rstate =
                slots_dev != nullptr ? state_->gdp_rec[gi] : (state_->gdp_rec[gi] + rec_off);
            const kernels::GdpFusedDecodeArgs fused{
                .z_bf16 = z,
                .o_norm = lw.gdp.o_norm,
                .conv_w = lw.gdp.conv_w,
                .conv_state = cstate,
                .q8_qs = wo_q8.qs,
                .q8_ds = wo_q8.ds,
                .slots_dev = slots_dev,
                .rec_slot_stride_elems = state_->gdp_rec_slot_stride,
                .conv_slot_stride_elems = state_->gdp_conv_slot_stride,
                .q8_needs_sum = wo_needs_sum,
                .enable_pdl = enable_pdl,
            };
            kernels::gdp_decode(qkv_raw, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias, rstate, gated.data,
                                1, gshape, true, nullptr, c.stream, &fused);
        } else if (slots_dev != nullptr) {
            if (defer_gdp) {
                seppia::kernels::gdn::conv1d_silu_deferred_slots(
                    qkv_raw, ch, lw.gdp.conv_w, state_->gdp_conv[gi], state_->gdp_conv_slot_stride,
                    qkv_conv.data, state_->gdp_conv_in_stash[gi], slots_dev, bucket_slots, ch,
                    gshape.conv_k, c.stream);
                stash_ab();
            } else {
                seppia::kernels::gdn::conv1d_silu_slots(
                    qkv_raw, ch, lw.gdp.conv_w, state_->gdp_conv[gi], state_->gdp_conv_slot_stride,
                    qkv_conv.data, slots_dev, bucket_slots, ch, gshape.conv_k, c.stream);
            }
            kernels::gdp_decode_slots(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias,
                                      state_->gdp_rec[gi], state_->gdp_rec_slot_stride, slots_dev,
                                      bucket_slots, gdp_out_f32.data, gshape, !defer_gdp, c.stream,
                                      enable_pdl, true);
            kernels::gdp_mamba2_norm_gate(gdp_out_f32.data, z, lw.gdp.o_norm, gated.data, rows,
                                          gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream,
                                          wo_q8.qs, wo_q8.ds, wo_needs_sum, enable_pdl, true);
        } else {
            float* const cstate = state_->gdp_conv[gi] + conv_off;
            float* const rstate = state_->gdp_rec[gi] + rec_off;
            const kernels::GdpFusedDecodeArgs pdl_only{.enable_pdl = enable_pdl};
            if (defer_gdp) {
                seppia::kernels::gdn::conv1d_silu_deferred(
                    qkv_raw, ch, lw.gdp.conv_w, cstate, qkv_conv.data,
                    state_->gdp_conv_in_stash[gi], rows, ch, gshape.conv_k, tree_spec_dev,
                    c.stream);
                stash_ab();
            } else {
                seppia::kernels::gdn::conv1d_silu(qkv_raw, lw.gdp.conv_w, cstate, cstate,
                                                  qkv_conv.data, rows, ch, gshape.conv_k, c.stream);
            }
            const uint8_t* const tree_parent_dev =
                (defer_gdp && tree_spec_dev != nullptr)
                    ? reinterpret_cast<const uint8_t*>(tree_spec_dev->parent)
                    : nullptr;
            kernels::gdp_decode(qkv_conv.data, a, b, lw.gdp.neg_exp_a, lw.gdp.dt_bias, rstate,
                                gdp_out_f32.data, rows, gshape, !defer_gdp, tree_parent_dev,
                                c.stream, &pdl_only, true);
            kernels::gdp_mamba2_norm_gate(gdp_out_f32.data, z, lw.gdp.o_norm, gated.data, rows,
                                          gshape.heads, gshape.v_dim, gshape.rms_eps, c.stream,
                                          wo_q8.qs, wo_q8.ds, wo_needs_sum, enable_pdl, true);
        }
    }

    if (use_wo_q8) {
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_bf16_prepared(gated.data, rows, out_dim, lw.gdp.wo,
                                                       out.data, wo_q8, facts(), paths(), c.stream);
        }
        return;
    }
    nn::Linear{.w = lw.gdp.wo, .facts = &facts(), .paths = &paths(), .prefer_a16_decode = !is_prefill}
        .forward(c, gated, out);
}

void Model::run_dsa_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> out, int rows, int pos0, const int64_t* pos_dev,
                          bool is_prefill, bool sparse_dsa, const int32_t* block_table,
                          int max_pages, const seppia::kernels::SlotInput* slots_dev,
                          int bucket_slots, int slot_id,
                          const seppia::kernels::dense::Q8Scratch* x_q8,
                          const seppia::kernels::TreeSpec* tree_spec_dev) {
    auto sc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const auto fi = static_cast<std::size_t>(lw.dsa_index);
    const seppia::kernels::attn::GqaShape gshape = make_gqa_shape(model_);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(model_.head_dim));
    const float idx_score_scale =
        1.0f / std::sqrt(static_cast<float>(model_.indexer_head_dim) *
                         static_cast<float>(model_.indexer_q_heads));

    std::array<__nv_bfloat16*, 5> sl{};
    lw.dsa.in_proj.forward(c, x, facts(), paths(), sl, 0, x_q8, !is_prefill);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];
    const __nv_bfloat16* const k_idx_raw = sl[3];
    const __nv_bfloat16* const q_weights = sl[4];

    const auto sink_stride = static_cast<int64_t>(kv_.sink_slot_stride_bytes);
    const auto win_stride = static_cast<int64_t>(kv_.win_slot_stride_bytes);
    const auto k_page_stride = static_cast<int64_t>(kv_.k_page_bytes);
    const auto v_page_stride = static_cast<int64_t>(kv_.v_page_bytes);
    const auto aux_page_stride = static_cast<int64_t>(kv_.aux_page_bytes);
    auto* const idx_pool_fi = static_cast<uint8_t*>(kv_.index_ptrs[fi]);

    auto slot_ptr = [&](void* base, int64_t stride) -> void* {
        return base != nullptr ? static_cast<std::byte*>(base) + static_cast<int64_t>(slot_id) * stride
                               : nullptr;
    };
    void* const k_sink_slot = slot_ptr(kv_.k_sink_ptrs[fi], sink_stride);
    void* const v_sink_slot = slot_ptr(kv_.v_sink_ptrs[fi], sink_stride);
    void* const k_win_slot = slot_ptr(kv_.k_win_ptrs[fi], win_stride);
    void* const v_win_slot = slot_ptr(kv_.v_win_ptrs[fi], win_stride);

    if (!c.is_measuring()) {
        if (slots_dev != nullptr) {
            seppia::kernels::attn::GqaPackKvSlots pk{
                .format = kv_.format,
                .k = k,
                .v = v,
                .slots_dev = slots_dev,
                .bucket_slots = bucket_slots,
                .max_rows = rows,
                .block_tables = slots_.dev_block_tables,
                .max_pages_per_slot = slots_.max_pages_per_slot,
                .k_cache = kv_.k_ptrs[fi],
                .v_cache = kv_.v_ptrs[fi],
                .aux_cache = kv_.aux_ptrs[fi],
                .k_page_stride_bytes = k_page_stride,
                .v_page_stride_bytes = v_page_stride,
                .aux_page_stride_bytes = aux_page_stride,
                .k_sink_base = kv_.k_sink_ptrs[fi],
                .v_sink_base = kv_.v_sink_ptrs[fi],
                .sink_slot_stride_bytes = sink_stride,
                .k_win_base = kv_.k_win_ptrs[fi],
                .v_win_base = kv_.v_win_ptrs[fi],
                .win_slot_stride_bytes = win_stride,
                .shape = gshape,
            };
            if (kv_.resident.is_active()) kv_.resident.fill_pack_fields(static_cast<int>(fi), pk);
            seppia::kernels::attn::gqa_pack_kv_slots(pk, c.stream);

            seppia::kernels::attn::QsaIndexAppendSlots ap{};
            ap.layers = 1;
            ap.k_raw[0] = k_idx_raw;
            ap.k_norm_weight[0] = lw.dsa.idx_k_norm_w;
            ap.k_norm_bias[0] = lw.dsa.idx_k_norm_b;
            ap.k_pool_fp8[0] = idx_pool_fi;
            ap.block_tables = slots_.dev_block_tables;
            ap.max_pages_per_slot = slots_.max_pages_per_slot;
            ap.slots_dev = slots_dev;
            ap.bucket_slots = bucket_slots;
            ap.norm_eps = arch.indexer_norm_eps;
            ap.rope_theta = model_.rope_theta;
            ap.head_dim = model_.indexer_head_dim;
            ap.compress_ratio = model_.indexer_compress_ratio;
            seppia::kernels::attn::qsa_index_append_slots(ap, c.stream);
        } else if (block_table != nullptr &&
                   (is_prefill || (kv_.resident.is_active() && pos_dev == nullptr))) {
            if (kv_.resident.is_active() && rows > seppia::kernels::attn::k_kv_page_tokens) {
                kv_.resident.prefill_pack_and_d2h(
                    static_cast<int>(fi), kv_.format, gshape, k, v, rows, pos0, block_table,
                    slots_.host_slot_pages[static_cast<std::size_t>(slot_id)], kv_.k_ptrs[fi],
                    kv_.v_ptrs[fi], kv_.aux_ptrs[fi], c.stream);
            } else {
                seppia::kernels::attn::GqaPackKvPaged pk{
                    .format = kv_.format,
                    .k = k,
                    .v = v,
                    .tokens = rows,
                    .pos0 = pos0,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_page_stride_bytes = k_page_stride,
                    .v_page_stride_bytes = v_page_stride,
                    .aux_page_stride_bytes = aux_page_stride,
                    .k_sink = k_sink_slot,
                    .v_sink = v_sink_slot,
                    .k_win = k_win_slot,
                    .v_win = v_win_slot,
                    .shape = gshape,
                };
                if (kv_.resident.is_active()) {
                    kv_.resident.fill_pack_fields(static_cast<int>(fi), pk);
                }
                seppia::kernels::attn::gqa_pack_kv_paged(pk, c.stream);
            }
            seppia::kernels::attn::qsa_index_append_paged(
                {
                    .k_raw = k_idx_raw,
                    .k_norm_weight = lw.dsa.idx_k_norm_w,
                    .norm_eps = arch.indexer_norm_eps,
                    .rotary_dim = 0,
                    .rope_theta = model_.rope_theta,
                    .head_dim = model_.indexer_head_dim,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .tokens = rows,
                    .pos0 = pos0,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .k_raw_tail = nullptr,
                    .k_pool_fp8 = idx_pool_fi,
                    .save_tail = false,
                    .k_norm_bias = lw.dsa.idx_k_norm_b,
                },
                c.stream);
        } else {
            seppia::kernels::attn::gqa_pack_and_index_append(
                {
                    .format = kv_.format,
                    .k = k,
                    .v = v,
                    .tokens = rows,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_sink = k_sink_slot,
                    .v_sink = v_sink_slot,
                    .k_win = k_win_slot,
                    .v_win = v_win_slot,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .shape = gshape,
                },
                {
                    .k_raw = k_idx_raw,
                    .k_norm_weight = lw.dsa.idx_k_norm_w,
                    .norm_eps = arch.indexer_norm_eps,
                    .rotary_dim = 0,
                    .rope_theta = model_.rope_theta,
                    .head_dim = model_.indexer_head_dim,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .tokens = rows,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .k_raw_tail = nullptr,
                    .k_pool_fp8 = idx_pool_fi,
                    .save_tail = false,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .k_norm_bias = lw.dsa.idx_k_norm_b,
                },
                c.stream);
        }
    }

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    const int idx_budget = model_.indexer_budget;
    const int max_blocks = math::ceil_div(kv_.max_ctx, model_.indexer_compress_ratio);
    if (sparse_dsa) {
        top_blocks = idx_budget;
        auto q_norm = c.alloc<__nv_bfloat16>(rows, model_.hidden);
        nn::LayerNorm<Bf16, float>{lw.dsa.idx_q_norm_w, lw.dsa.idx_q_norm_b, arch.indexer_norm_eps}
            .forward(c, x, q_norm);
        auto q_idx =
            c.alloc<__nv_bfloat16>(rows, model_.indexer_q_heads * model_.indexer_head_dim);
        nn::Linear{.w = lw.dsa.idx_wq_b,
                   .facts = &facts(),
                   .paths = &paths(),
                   .prefer_a16_decode = !is_prefill}
            .forward(c, q_norm, q_idx);

        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        if (slots_dev != nullptr) {
            auto sel_ws = c.alloc_ws(
                seppia::kernels::attn::qsa_index_select_slots_scratch_bytes(rows, max_blocks));
            if (!c.is_measuring()) {
                seppia::kernels::attn::qsa_index_select_slots(
                    {
                        .q_idx = q_idx.data,
                        .k_pool_fp8 = idx_pool_fi,
                        .block_tables = slots_.dev_block_tables,
                        .max_pages_per_slot = slots_.max_pages_per_slot,
                        .slots_dev = slots_dev,
                        .bucket_slots = bucket_slots,
                        .max_rows = rows,
                        .q_heads = model_.indexer_q_heads,
                        .head_dim = model_.indexer_head_dim,
                        .compress_ratio = model_.indexer_compress_ratio,
                        .budget_tokens = idx_budget,
                        .max_blocks = max_blocks,
                        .read_only_verify = false,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks = sel_blocks.data,
                        .selected_counts = sel_counts.data,
                        .sort_output = false,
                        .q_weights_bf16 = reinterpret_cast<const uint16_t*>(q_weights),
                        .score_scale = idx_score_scale,
                    },
                    c.stream);
            }
        } else {
            const int sub = is_prefill ? std::min(rows, k_dsa_select_subchunk) : rows;
            auto sel_ws = c.alloc_ws(
                seppia::kernels::attn::qsa_index_select_scratch_bytes(sub, max_blocks));
            if (!c.is_measuring()) {
                const int q_idx_stride = model_.indexer_q_heads * model_.indexer_head_dim;
                for (int off = 0; off < rows; off += sub) {
                    const int cur = std::min(sub, rows - off);
                    seppia::kernels::attn::qsa_index_select(
                        {
                            .q_idx = q_idx.data + static_cast<std::size_t>(off) * q_idx_stride,
                            .k_pool_fp8 = idx_pool_fi,
                            .m = cur,
                            .q_heads = model_.indexer_q_heads,
                            .head_dim = model_.indexer_head_dim,
                            .compress_ratio = model_.indexer_compress_ratio,
                            .budget_tokens = idx_budget,
                            .pos0 = static_cast<int64_t>(pos0 + off),
                            .pos_dev = is_prefill ? nullptr : pos_dev,
                            .max_blocks = max_blocks,
                            .scratch = sel_ws.data,
                            .scratch_bytes = sel_ws.bytes,
                            .selected_blocks =
                                sel_blocks.data + static_cast<std::size_t>(off) * top_blocks,
                            .selected_counts = sel_counts.data + off,
                            .tree_mode = !is_prefill && (tree_spec_dev != nullptr),
                            .sort_output = false,
                            .block_table = block_table,
                            .max_pages = max_pages,
                            .q_weights_bf16 = reinterpret_cast<const uint16_t*>(
                                q_weights + static_cast<std::size_t>(off) * model_.indexer_q_heads),
                            .score_scale = idx_score_scale,
                        },
                        c.stream);
                }
            }
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, model_.q_heads * model_.head_dim);
    const int32_t* const res_table =
        kv_.resident.is_active() ? kv_.resident.res_table(static_cast<int>(fi)) : nullptr;
    const int res_pages = kv_.resident.is_active() ? kv_.resident.max_pages() : 0;
    if (is_prefill) {
        const int kv_len = pos0 + rows;
        auto pf_ws = c.alloc_ws(
            seppia::kernels::attn::gqa_prefill_scratch_bytes(kv_.format, kv_len, gshape));
        if (c.is_measuring()) {
            if (kv_.resident.is_active()) kv_.resident.measure_prefill_stage(static_cast<int>(fi), c);
        } else {
            const seppia::kernels::attn::GqaPrefill pf{
                .q = q,
                .format = kv_.format,
                .k_cache = kv_.k_ptrs[fi],
                .v_cache = kv_.v_ptrs[fi],
                .aux_cache = kv_.aux_ptrs[fi],
                .k_sink = k_sink_slot,
                .v_sink = v_sink_slot,
                .k_win = k_win_slot,
                .v_win = v_win_slot,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = nullptr,
                .kv_len = kv_len,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = model_.indexer_compress_ratio,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .out = attn_out.data,
                .shape = gshape,
                .scratch = pf_ws.data,
                .scratch_bytes = pf_ws.bytes,
                .block_table = block_table,
                .max_pages = max_pages,
                .k_page_stride_bytes = k_page_stride,
                .v_page_stride_bytes = v_page_stride,
                .aux_page_stride_bytes = aux_page_stride,
            };
            if (kv_.resident.is_active() && block_table != nullptr) {
                kv_.resident.run_prefill(static_cast<int>(fi), pf, kv_.k_ptrs[fi], kv_.v_ptrs[fi],
                                         kv_.aux_ptrs[fi], c);
            } else {
                seppia::kernels::attn::gqa_prefill(pf, c.stream);
            }
        }
    } else if (slots_dev != nullptr) {
        auto dec_ws = c.alloc_ws(seppia::kernels::attn::gqa_decode_paged_scratch_bytes(rows, gshape));
        if (!c.is_measuring()) {
            if (kv_.resident.is_active()) {
                kv_.resident.resolve_and_copy(
                    static_cast<int>(fi), slots_dev, bucket_slots, slots_.dev_block_tables,
                    slots_.max_pages_per_slot, selected_blocks_ptr, top_blocks, false,
                    kv_.k_ptrs[fi], kv_.v_ptrs[fi], kv_.aux_ptrs[fi], c.stream);
            }
            (void)seppia::kernels::attn::gqa_decode_paged(
                {
                    .q = q,
                    .format = kv_.format,
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_page_stride_bytes = k_page_stride,
                    .v_page_stride_bytes = v_page_stride,
                    .aux_page_stride_bytes = aux_page_stride,
                    .k_sink_base = kv_.k_sink_ptrs[fi],
                    .v_sink_base = kv_.v_sink_ptrs[fi],
                    .sink_slot_stride_bytes = sink_stride,
                    .k_win_base = kv_.k_win_ptrs[fi],
                    .v_win_base = kv_.v_win_ptrs[fi],
                    .win_slot_stride_bytes = win_stride,
                    .block_tables = slots_.dev_block_tables,
                    .max_pages_per_slot = slots_.max_pages_per_slot,
                    .slots_dev = slots_dev,
                    .bucket_slots = bucket_slots,
                    .max_rows = rows,
                    .selected_blocks = selected_blocks_ptr,
                    .top_blocks = top_blocks,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .budget_tokens = idx_budget,
                    .scale = attn_scale,
                    .scratch = dec_ws.data,
                    .scratch_bytes = dec_ws.bytes,
                    .out = attn_out.data,
                    .shape = gshape,
                    .sms = facts().sms,
                    .res_table = res_table,
                    .res_table_pages = res_pages,
                },
                c.stream);
        }
    } else {
        auto dec_ws = c.alloc_ws(seppia::kernels::attn::gqa_decode_scratch_bytes(rows, gshape));
        if (!c.is_measuring()) {
            if (kv_.resident.is_active() && block_table != nullptr && pos_dev == nullptr) {
                kv_.resident.resolve_and_copy_solo(
                    static_cast<int>(fi), pos0, rows, block_table, max_pages, selected_blocks_ptr,
                    top_blocks, false, kv_.k_ptrs[fi], kv_.v_ptrs[fi], kv_.aux_ptrs[fi], c.stream);
            }
            (void)seppia::kernels::attn::gqa_decode(
                {
                    .q = q,
                    .m = rows,
                    .format = kv_.format,
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_sink = k_sink_slot,
                    .v_sink = v_sink_slot,
                    .k_win = k_win_slot,
                    .v_win = v_win_slot,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .max_ctx_tokens = kv_.max_ctx,
                    .selected_blocks = selected_blocks_ptr,
                    .top_blocks = top_blocks,
                    .compress_ratio = model_.indexer_compress_ratio,
                    .budget_tokens = idx_budget,
                    .scale = attn_scale,
                    .scratch = dec_ws.data,
                    .scratch_bytes = dec_ws.bytes,
                    .out = attn_out.data,
                    .tree_attn_mask = (tree_spec_dev != nullptr) ? tree_spec_dev->attn_mask : nullptr,
                    .block_table = block_table,
                    .max_pages = max_pages,
                    .shape = gshape,
                    .sms = facts().sms,
                    .res_table = res_table,
                    .res_table_pages = res_pages,
                },
                c.stream);
        }
    }

    nn::Linear{.w = lw.dsa.wo, .facts = &facts(), .paths = &paths(), .prefer_a16_decode = !is_prefill}
        .forward(c, attn_out, out);
}

void Model::fork_latent_moe(nn::Ctx& c, const LatentMoeWeights& moe_w,
                            nn::Tensor<const __nv_bfloat16> x_routed, int rows, bool is_prefill,
                            LatentMoeFork& out) {
    if (is_prefill) return;
    const ArchConfig& arch = weights_->arch;
    const bool enable_pdl = paths().pdl;
    const bool use_spill_moe = (weights_->spill_moe != nullptr && moe_w.spill_index >= 0);
    const seppia::kernels::moe::Shape mshape = make_latent_moe_shape(arch, model_);
    const int max_resident = std::max(seppia::kernels::moe::decode_chunk_limit(moe_w.experts, mshape),
                                      seppia::kernels::dense::k_max_batch_decode_m);
    const bool has_shared_stream = c.is_measuring() || (state_->shared_stream_.get() != nullptr);
    const bool has_prefetch_stream =
        c.is_measuring() ? (weights_->moe_host_layers > 0 && weights_->spill_moe == nullptr)
                         : (state_->prefetch_stream_.get() != nullptr);
    const bool overlap_spill = use_spill_moe && rows <= moe::k_spill_max_decode_rows;
    const bool overlap_resident =
        !use_spill_moe && !moe_w.cache.active() && rows <= max_resident && has_shared_stream;
    const bool overlap_prefetch =
        !overlap_spill && !overlap_resident && has_prefetch_stream &&
        can_use_cached_decode(moe_w, rows, mshape);
    if (!overlap_spill && !overlap_resident && !overlap_prefetch) return;

    out.idx_raw = c.alloc<int32_t>(rows, model_.top_k);
    out.wts = c.alloc<float>(rows, model_.top_k);
    if (overlap_spill || overlap_prefetch) {
        out.idx_remap = c.alloc<int32_t>(rows, model_.top_k);
        out.use_remapped_idx = true;
    }

    if (overlap_spill || overlap_resident) {
        out.x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        nn::Linear{.w = moe_w.latent_down,
                   .facts = &facts(),
                   .paths = &paths(),
                   .prefer_a16_decode = true}
            .forward(c, x_routed, out.x_lat);
        if (!c.is_measuring()) {
            launch_latent_router_chunked(x_routed.data, rows, moe_w.router_w, moe_w.router_bias,
                                         out.idx_raw.data, out.wts.data, model_, *state_, facts(),
                                         paths(), c.stream);
            if (overlap_spill) {
                weights_->spill_moe->record_layer_ring(
                    moe_w.spill_index, rows, out.idx_raw.data, out.idx_remap.data,
                    reinterpret_cast<const uint16_t*>(out.x_lat.data), c.stream, enable_pdl);
            }
        }
        if (has_shared_stream) {
            out.lat_out_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
            const seppia::kernels::moe::Workspace mws{
                state_->moe_scratch, state_->moe_scratch_bytes, state_->moe_counters,
                state_->moe_counter_bytes};
            nn::MoE moe{
                .experts = moe_w.experts,
                .router_bias = moe_w.router_bias,
                .facts = &facts(),
                .paths = &paths(),
                .shape = mshape,
                .router_score = model_.router_score,
                .routed_scaling_factor = model_.routed_scaling_factor,
            };
            const nn::MoeDecodeArgs dargs{
                .x = out.x_lat,
                .idx = overlap_spill ? out.idx_remap.data : out.idx_raw.data,
                .wts = out.wts.data,
                .out_f32 = out.lat_out_f32.data,
                .ws = mws,
            };
            nn::Ctx side_m = nn::Ctx::measure();
            moe.decode_chunked(side_m, dargs);
            auto side_ws = c.alloc_ws(side_m.peak_bytes);
            if (!c.is_measuring()) {
                out.fork.emplace(c.stream, state_->shared_stream_.get(), state_->ev_shared_start_,
                                 state_->ev_shared_done_);
                nn::Ctx c_side =
                    nn::Ctx::over(side_ws.data, side_ws.bytes, out.fork->stream());
                moe.decode_chunked(c_side, dargs);
                out.fork->mark_done();
            }
        }
        return;
    }

    if (!c.is_measuring()) {
        launch_latent_router_chunked(x_routed.data, rows, moe_w.router_w, moe_w.router_bias,
                                     out.idx_raw.data, out.wts.data, model_, *state_, facts(),
                                     paths(), c.stream);
        seppia::kernels::moe::cache::remap(moe_w.cache, out.idx_raw.data, rows * model_.top_k,
                                           out.idx_remap.data, c.stream);
        out.fork.emplace(c.stream, state_->prefetch_stream_.get(), state_->ev_pre_moe_ready_,
                         state_->ev_prefetch_done_);
        seppia::kernels::moe::cache::fill(moe_w.cache, facts().sms, out.fork->stream(), false);
        out.fork->mark_done();
    }
}

void Model::run_latent_moe_exec(nn::Ctx& c, const LatentMoeWeights& moe_w,
                                nn::Tensor<const __nv_bfloat16> x_shared,
                                nn::Tensor<const __nv_bfloat16> x_routed,
                                nn::Tensor<__nv_bfloat16> shared_out,
                                nn::Tensor<__nv_bfloat16> routed_out, int rows, bool is_prefill,
                                LatentMoeFork* pre,
                                const seppia::kernels::dense::Q8Scratch* x_shared_q8,
                                const void* next_dense_weight, std::size_t next_dense_bytes) {
    auto sc = c.scope();
    const nn::Tensor<const int32_t> pre_idx_remapped =
        (pre != nullptr) ? (pre->use_remapped_idx ? nn::Tensor<const int32_t>(pre->idx_remap)
                                                  : nn::Tensor<const int32_t>(pre->idx_raw))
                         : nn::Tensor<const int32_t>{};
    const nn::Tensor<const int32_t> pre_idx_raw =
        (pre != nullptr) ? nn::Tensor<const int32_t>(pre->idx_raw) : nn::Tensor<const int32_t>{};
    const nn::Tensor<const float> pre_wts =
        (pre != nullptr) ? nn::Tensor<const float>(pre->wts) : nn::Tensor<const float>{};
    const nn::Tensor<const __nv_bfloat16> pre_x_lat =
        (pre != nullptr) ? nn::Tensor<const __nv_bfloat16>(pre->x_lat)
                         : nn::Tensor<const __nv_bfloat16>{};
    const nn::Tensor<float> pre_lat_out_f32 =
        (pre != nullptr) ? pre->lat_out_f32 : nn::Tensor<float>{};
    cuda::StreamFork* const pre_fork =
        (pre != nullptr && pre->fork.has_value()) ? &(*pre->fork) : nullptr;
    const ArchConfig& arch = weights_->arch;
    const bool enable_pdl = !is_prefill && paths().pdl;
    const bool use_spill_moe = (weights_->spill_moe != nullptr && moe_w.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && !c.is_measuring() && state_->active_spill_prefill != nullptr &&
        state_->active_spill_prefill->is_staged();

    const seppia::kernels::moe::Shape mshape = make_latent_moe_shape(arch, model_);
    const int max_resident_rows = std::max(seppia::kernels::moe::decode_chunk_limit(moe_w.experts, mshape),
                                           seppia::kernels::dense::k_max_batch_decode_m);
    const bool cached_dec =
        !is_prefill && !use_spill_moe && can_use_cached_decode(moe_w, rows, mshape);
    const int cache_wave_rows =
        (!is_prefill && !use_spill_moe && moe_w.cache.active() && mshape.top_k > 0)
            ? std::min(max_resident_rows,
                       (moe_w.cache.min_occupied_slots + moe_w.cache.fetch_scratch_slots) /
                           mshape.top_k)
            : 0;
    const bool cached_wave_decode =
        !is_prefill && !use_spill_moe && !cached_dec && pre_idx_remapped.empty() &&
        cache_wave_rows >= 1 && rows <= max_resident_rows;
    const bool resident_dec =
        !is_prefill && !use_spill_moe && !moe_w.cache.active() && rows <= k_max_step_rows;
    const bool non_spill_decode =
        (!pre_idx_remapped.empty() && !pre_wts.empty()) || resident_dec || cached_dec ||
        cached_wave_decode;
    const nn::SpillRoute route =
        use_spill_moe
            ? nn::route_spill_moe(c, is_prefill, rows, state_->active_spill_prefill)
            : nn::SpillRoute{.run_decode = non_spill_decode, .run_prefill = !non_spill_decode};
    const bool spill_decode_path = use_spill_moe && route.run_decode;
    const bool spill_wave_decode = spill_decode_path && rows > moe::k_spill_max_decode_rows;
    const bool has_shared_stream = c.is_measuring() || (state_->shared_stream_.get() != nullptr);
    const bool overlap_shared =
        !is_prefill && route.run_decode && !use_spill_moe && pre_lat_out_f32.empty() &&
        has_shared_stream && is_side_stream_safe_dense(moe_w.shared_w1) &&
        is_side_stream_safe_dense(moe_w.shared_w2);

    std::optional<cuda::StreamFork> shared_fork;
    if (overlap_shared) {
        nn::Ctx shared_m = nn::Ctx::measure();
        run_sqrelu_mlp(shared_m, moe_w.shared_w1, moe_w.shared_w2, arch.act_clamp, x_shared,
                       x_shared_q8, shared_out, facts(), paths(), !is_prefill);
        auto shared_ws = c.alloc_ws(shared_m.peak_bytes);
        if (!c.is_measuring()) {
            shared_fork.emplace(c.stream, state_->shared_stream_.get(), state_->ev_shared_start_,
                                state_->ev_shared_done_);
            nn::Ctx c_shared =
                nn::Ctx::over(shared_ws.data, shared_ws.bytes, shared_fork->stream());
            run_sqrelu_mlp(c_shared, moe_w.shared_w1, moe_w.shared_w2, arch.act_clamp, x_shared,
                           x_shared_q8, shared_out, facts(), paths(), !is_prefill);
            shared_fork->mark_done();
        }
    }

    nn::Tensor<const __nv_bfloat16> x_lat_view{};
    nn::Tensor<__nv_bfloat16> x_lat_buf{};
    auto ensure_x_lat = [&]() {
        if (!x_lat_view.empty()) return;
        if (!pre_x_lat.empty()) {
            x_lat_view = pre_x_lat;
        } else {
            x_lat_buf = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
            nn::Linear{.w = moe_w.latent_down,
                       .facts = &facts(),
                       .paths = &paths(),
                       .prefer_a16_decode = !is_prefill}
                .forward(c, x_routed, x_lat_buf);
            x_lat_view = x_lat_buf;
        }
    };
    ensure_x_lat();

    const seppia::kernels::moe::Workspace mws{
        state_->moe_scratch, state_->moe_scratch_bytes, state_->moe_counters,
        state_->moe_counter_bytes};
    nn::MoE moe{
        .experts = moe_w.experts,
        .router_bias = moe_w.router_bias,
        .facts = &facts(),
        .paths = &paths(),
        .shape = mshape,
        .lora = moe_w.expert_lora.empty() ? nullptr : &moe_w.expert_lora,
        .router_score = model_.router_score,
        .routed_scaling_factor = model_.routed_scaling_factor,
    };

    auto lat_norm = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);

    if (route.run_decode) {
        auto dec_sc = c.scope();
        nn::Tensor<int32_t> inline_spill_raw{};
        nn::Tensor<int32_t> inline_spill_remap{};
        nn::Tensor<float> inline_spill_wts{};
        const bool inline_spill_ring =
            spill_decode_path && (pre_idx_remapped.empty() || pre_wts.empty() ||
                                  pre_idx_raw.empty() || pre_x_lat.empty());
        if (inline_spill_ring) {
            inline_spill_raw = c.alloc<int32_t>(rows, model_.top_k);
            inline_spill_remap = c.alloc<int32_t>(rows, model_.top_k);
            inline_spill_wts = c.alloc<float>(rows, model_.top_k);
            if (!c.is_measuring()) {
                launch_latent_router_chunked(x_routed.data, rows, moe_w.router_w, moe_w.router_bias,
                                             inline_spill_raw.data, inline_spill_wts.data, model_,
                                             *state_, facts(), paths(), c.stream);
                if (!spill_wave_decode) {
                    weights_->spill_moe->record_layer_ring(
                        moe_w.spill_index, rows, inline_spill_raw.data, inline_spill_remap.data,
                        reinterpret_cast<const uint16_t*>(x_lat_view.data), c.stream, enable_pdl);
                }
            }
        }
        if (!overlap_shared) {
            run_sqrelu_mlp(c, moe_w.shared_w1, moe_w.shared_w2, arch.act_clamp, x_shared,
                           x_shared_q8, shared_out, facts(), paths(), !is_prefill);
        }

        nn::Tensor<float> lat_out_f32_buf{};
        float* lat_out_f32_ptr = pre_lat_out_f32.data;
        if (pre_lat_out_f32.empty()) {
            lat_out_f32_buf = c.alloc<float>(rows, arch.moe_latent_dim);
            lat_out_f32_ptr = lat_out_f32_buf.data;
        }
        const nn::Tensor<const int32_t> idx_for_decode_t =
            inline_spill_ring ? nn::Tensor<const int32_t>(inline_spill_remap) : pre_idx_remapped;
        const nn::Tensor<const int32_t> raw_idx_t =
            inline_spill_ring ? nn::Tensor<const int32_t>(inline_spill_raw) : pre_idx_raw;
        const nn::Tensor<const float> wts_for_decode_t =
            inline_spill_ring ? nn::Tensor<const float>(inline_spill_wts) : pre_wts;
        const int32_t* idx_for_decode = idx_for_decode_t.data;
        const int32_t* raw_idx_for_merge = raw_idx_t.data;
        const float* wts_for_decode = wts_for_decode_t.data;
        if (!pre_lat_out_f32.empty()) {
            if (pre_fork != nullptr && !c.is_measuring()) pre_fork->join();
        } else {
            int32_t* cached_wave_remap = nullptr;
            if (idx_for_decode_t.empty() || wts_for_decode_t.empty()) {
                auto idx = c.alloc<int32_t>(rows, model_.top_k);
                auto wts = c.alloc<float>(rows, model_.top_k);
                nn::Tensor<int32_t> idx_remap{};
                if (cached_dec || cached_wave_decode) {
                    idx_remap = c.alloc<int32_t>(rows, model_.top_k);
                    cached_wave_remap = idx_remap.data;
                }
                if (!c.is_measuring()) {
                    launch_latent_router_chunked(x_routed.data, rows, moe_w.router_w,
                                                 moe_w.router_bias, idx.data, wts.data, model_,
                                                 *state_, facts(), paths(), c.stream);
                    if (cached_dec) {
                        seppia::kernels::moe::cache::remap(moe_w.cache, idx.data,
                                                           rows * model_.top_k, idx_remap.data,
                                                           c.stream);
                        seppia::kernels::moe::cache::fill(moe_w.cache, facts().sms, c.stream, false);
                    }
                }
                idx_for_decode = (cached_dec || cached_wave_decode) ? idx_remap.data : idx.data;
                raw_idx_for_merge = idx.data;
                wts_for_decode = wts.data;
            }
            if (pre_fork != nullptr && !c.is_measuring()) pre_fork->join();
            if (spill_wave_decode || cached_wave_decode) {
                const int max_wave =
                    spill_wave_decode ? moe::k_spill_max_decode_rows : std::min(rows, cache_wave_rows);
                if (c.is_measuring()) {
                    moe.decode_chunked(
                        c, {.x = {nullptr, max_wave, arch.moe_latent_dim}, .ws = mws});
                } else {
                    const auto* x_lat_u16 = reinterpret_cast<const uint16_t*>(x_lat_view.data);
                    for (int row0 = 0; row0 < rows; row0 += max_wave) {
                        const int wave = spill_wave_decode
                                             ? moe::spill_decode_wave_rows(rows, row0)
                                             : std::min(max_wave, rows - row0);
                        const std::size_t lat_off =
                            static_cast<std::size_t>(row0) * arch.moe_latent_dim;
                        const std::size_t k_off = static_cast<std::size_t>(row0) * model_.top_k;
                        const int32_t* wave_idx = nullptr;
                        if (spill_wave_decode) {
                            weights_->spill_moe->record_layer_ring(
                                moe_w.spill_index, wave, inline_spill_raw.data + k_off,
                                inline_spill_remap.data + k_off, x_lat_u16 + lat_off, c.stream,
                                enable_pdl, row0 == 0);
                            wave_idx = inline_spill_remap.data + k_off;
                        } else {
                            seppia::kernels::moe::cache::remap(
                                moe_w.cache, raw_idx_for_merge + k_off, wave * model_.top_k,
                                cached_wave_remap + k_off, c.stream);
                            seppia::kernels::moe::cache::fill(moe_w.cache, facts().sms, c.stream,
                                                              false);
                            wave_idx = cached_wave_remap + k_off;
                        }
                        moe.decode_chunked(
                            c, {
                                   .x = {x_lat_view.data + lat_off, wave, arch.moe_latent_dim},
                                   .idx = wave_idx,
                                   .wts = (spill_wave_decode ? inline_spill_wts.data
                                                             : wts_for_decode) +
                                          k_off,
                                   .out_f32 = lat_out_f32_ptr + lat_off,
                                   .ws = mws,
                               });
                        if (spill_wave_decode) {
                            const bool is_last_wave = (row0 + wave >= rows);
                            weights_->spill_moe->record_layer_merge(
                                moe_w.spill_index, wave, inline_spill_raw.data + k_off,
                                inline_spill_wts.data + k_off, lat_out_f32_ptr + lat_off, false,
                                is_last_wave ? next_dense_weight : nullptr,
                                is_last_wave ? next_dense_bytes : 0, c.stream, enable_pdl,
                                is_last_wave);
                        }
                    }
                }
            } else {
                moe.decode_chunked(c, {
                                          .x = x_lat_view,
                                          .idx = idx_for_decode,
                                          .wts = wts_for_decode,
                                          .out_f32 = lat_out_f32_ptr,
                                          .ws = mws,
                                      });
            }
        }
        if (use_spill_moe && !spill_wave_decode && !c.is_measuring()) {
            weights_->spill_moe->record_layer_merge(
                moe_w.spill_index, rows, raw_idx_for_merge, wts_for_decode, lat_out_f32_ptr, false,
                next_dense_weight, next_dense_bytes, c.stream, enable_pdl);
        }
        if (!c.is_measuring()) {
            seppia::kernels::norm::rms_norm(lat_out_f32_ptr, moe_w.routed_norm, rows,
                                            arch.moe_latent_dim, model_.rms_norm_eps, lat_norm.data,
                                            c.stream);
        }
    }
    if (route.run_prefill) {
        auto pf_sc = c.scope();
        run_sqrelu_mlp(c, moe_w.shared_w1, moe_w.shared_w2, arch.act_clamp, x_shared, x_shared_q8,
                       shared_out, facts(), paths(), !is_prefill);
        auto lat_out_bf16 = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        auto router_logits = c.alloc<float>(rows, model_.experts);
        {
            auto bsc = c.scope();
            auto blas_ws = c.alloc_ws(seppia::kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring()) {
                seppia::kernels::blas::bf16_gemm(x_routed.data, model_.hidden, moe_w.router_w,
                                                 model_.hidden, router_logits.data, model_.experts,
                                                 true, rows, model_.experts, model_.hidden,
                                                 blas_ws.data, blas_ws.bytes, c.stream,
                                                 paths().prefill_gemm, facts().sms);
            }
        }
        const seppia::kernels::moe::cache::Table* cache_ptr =
            (!use_spill_moe && moe_w.cache.is_backed()) ? &moe_w.cache : nullptr;
        nn::SpillPrefill spill_prefill{};
        if (use_spill_moe) {
            spill_prefill = nn::stage_spill_prefill(c, state_->active_spill_prefill,
                                                    moe_w.spill_index, rows, mshape.top_k);
        }
        moe.prefill(c, {
                           .x = x_lat_view,
                           .router_logits = router_logits,
                           .out = lat_out_bf16,
                           .ws = mws,
                           .cache = cache_ptr,
                           .score = model_.router_score,
                           .prefill_miss_stage = spill_prefill.stage_ptr(),
                           .top_idx_out = spill_prefill.top_idx,
                       });
        if (spill_staged_prefill) {
            state_->active_spill_prefill->record_pe128(moe_w.spill_index, rows,
                                                       spill_prefill.top_idx.data, c.stream);
        }
        nn::RmsNorm<Bf16, float>{moe_w.routed_norm, model_.rms_norm_eps}.forward(c, lat_out_bf16,
                                                                                 lat_norm);
    }

    nn::Linear{.w = moe_w.latent_up,
               .facts = &facts(),
               .paths = &paths(),
               .prefer_a16_decode = !is_prefill}
        .forward(c, lat_norm, routed_out);
    if (shared_fork) shared_fork->join();
}

void Model::emit_transformer_block(
    nn::Ctx& c, int block_idx, nn::Tensor<float> streams, nn::Tensor<__nv_bfloat16> x_mixer,
    nn::Tensor<__nv_bfloat16> mixer_out, nn::Tensor<__nv_bfloat16> x_ffn,
    nn::Tensor<__nv_bfloat16> x_moe_pre, nn::Tensor<__nv_bfloat16> ffn_out,
    nn::Tensor<__nv_bfloat16> moe_routed_out, int rows, int pos0, const int64_t* pos_dev,
    bool is_prefill, bool defer_gdp, bool sparse_dsa, const int32_t* block_table, int max_pages,
    const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int slot_id, bool pre_loaded_x,
    const seppia::kernels::dense::Q8Scratch* x_q8_buf, const LayerWeights* next_lw,
    nn::Tensor<__nv_bfloat16> final_y_out, __nv_bfloat16* taps_out,
    const seppia::kernels::TreeSpec* tree_spec_dev) {
    auto bsc = c.scope();
    const ArchConfig& arch = weights_->arch;
    const int dim = model_.hidden;
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(block_idx)];
    const bool pre_moe_shortcut = (lw.ffn == FfnKind::moe && arch.shortcut_moe_pos1);
    const bool enable_pdl = !is_prefill && paths().pdl;
    const bool use_clusters = !is_prefill && (facts().max_cluster_size >= 4);

    const StackedProjGroup& in_proj = mixer_in_proj_of(lw);
    const bool mixer_uses_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr && !is_prefill &&
                                in_proj.any_run_uses_q8(rows));

    if (!pre_loaded_x && !c.is_measuring()) {
        kernels::WideResOutSpec o0{
            .read_w3 = lw.hc_attn.read,
            .norm_w = lw.attn_norm,
            .out_bf16 = x_mixer.data,
            .q8_qs = mixer_uses_q8 ? x_q8_buf->qs : nullptr,
            .q8_ds = mixer_uses_q8 ? x_q8_buf->ds : nullptr,
            .q8_needs_sum = mixer_uses_q8 && in_proj.any_run_needs_sum(rows),
        };
        if (pre_moe_shortcut) {
            kernels::WideResOutSpec o1{
                .read_w3 = lw.hc_moe_read,
                .norm_w = lw.ffn_pre_exp_norm,
                .out_bf16 = x_moe_pre.data,
            };
            kernels::wide_res_read_norm_dual(streams.data, o0, o1, rows, dim, model_.rms_norm_eps,
                                             c.stream, enable_pdl, use_clusters);
        } else {
            kernels::wide_res_read_norm(streams.data, o0.read_w3, o0.norm_w, o0.out_bf16, rows, dim,
                                        model_.rms_norm_eps, c.stream, o0.q8_qs, o0.q8_ds,
                                        o0.q8_needs_sum, enable_pdl, use_clusters);
        }
    }

    LatentMoeFork moe_fork{};
    if (pre_moe_shortcut) {
        fork_latent_moe(c, lw.moe, x_moe_pre, rows, is_prefill, moe_fork);
    }

    {
        auto mixer_sc = c.scope();
        const seppia::kernels::dense::Q8Scratch* const mixer_q8 = mixer_uses_q8 ? x_q8_buf : nullptr;
        if (lw.mixer == MixerKind::gdp) {
            run_gdp_block(c, lw, x_mixer, mixer_out, rows, is_prefill, defer_gdp, slots_dev,
                          bucket_slots, slot_id, mixer_q8, tree_spec_dev);
        } else {
            run_dsa_block(c, lw, x_mixer, mixer_out, rows, pos0, pos_dev, is_prefill, sparse_dsa,
                          block_table, max_pages, slots_dev, bucket_slots, slot_id, mixer_q8,
                          tree_spec_dev);
        }
    }

    const int tslot =
        (taps_out != nullptr && num_taps_ > 0 && block_idx < static_cast<int>(tap_slot_.size()))
            ? tap_slot_[static_cast<std::size_t>(block_idx)]
            : -1;
    void* const tap_ptr =
        tslot >= 0
            ? static_cast<void*>(taps_out + static_cast<std::size_t>(tslot) * dim)
            : nullptr;
    const int tap_stride = tslot >= 0 ? (num_taps_ * dim) : 0;

    auto emit_post_block_write = [&](const void* upd, const void* extra_upd,
                                     const float* steer_f32) {
        const WideResWeights& hc = (lw.ffn == FfnKind::none) ? lw.hc_attn : lw.hc_ffn;
        if (next_lw != nullptr) {
            const StackedProjGroup& next_in = mixer_in_proj_of(*next_lw);
            const bool next_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr && !is_prefill &&
                                  next_in.any_run_uses_q8(rows));
            const kernels::WideResOutSpec o0{
                .read_w3 = next_lw->hc_attn.read,
                .norm_w = next_lw->attn_norm,
                .out_bf16 = x_mixer.data,
                .q8_qs = next_q8 ? x_q8_buf->qs : nullptr,
                .q8_ds = next_q8 ? x_q8_buf->ds : nullptr,
                .q8_needs_sum = next_q8 && next_in.any_run_needs_sum(rows),
                .tap_bf16 = tap_ptr,
                .tap_stride_elems = tap_stride,
            };
            const bool next_shortcut = (next_lw->ffn == FfnKind::moe && arch.shortcut_moe_pos1);
            kernels::WideResOutSpec o1{
                .read_w3 = next_lw->hc_moe_read,
                .norm_w = next_lw->ffn_pre_exp_norm,
                .out_bf16 = x_moe_pre.data,
            };
            kernels::wide_res_write_mix_read_norm(
                streams.data, hc.mix, hc.write, upd, extra_upd, steer_f32, o0,
                next_shortcut ? &o1 : nullptr, rows, dim, model_.rms_norm_eps, c.stream, enable_pdl,
                use_clusters);
        } else if (final_y_out.data != nullptr) {
            const kernels::WideResOutSpec o0{
                .read_w3 = weights_->hc_head_read,
                .norm_w = weights_->output_norm,
                .out_bf16 = final_y_out.data,
                .tap_bf16 = tap_ptr,
                .tap_stride_elems = tap_stride,
            };
            kernels::wide_res_write_mix_read_norm(streams.data, hc.mix, hc.write, upd, extra_upd,
                                                  steer_f32, o0, nullptr, rows, dim,
                                                  model_.rms_norm_eps, c.stream, enable_pdl,
                                                  use_clusters);
        } else {
            kernels::wide_res_write_mix(streams.data, hc.mix, hc.write, upd, extra_upd, rows, dim,
                                        c.stream, steer_f32, enable_pdl);
            if (tap_ptr != nullptr) {
                const float* const read_w3 =
                    (block_idx + 1 < static_cast<int>(weights_->layers.size()))
                        ? weights_->layers[static_cast<std::size_t>(block_idx + 1)].hc_attn.read
                        : weights_->hc_head_read;
                kernels::wide_res_read_bf16(streams.data, read_w3, tap_ptr, tap_stride, rows, dim,
                                            c.stream, enable_pdl);
            }
        }
    };

    if (lw.ffn == FfnKind::none) {
        if (!c.is_measuring()) emit_post_block_write(mixer_out.data, nullptr, nullptr);
        return;
    }

    const weights::Dense& ffn_w1 =
        (lw.ffn == FfnKind::dense) ? lw.dense_ffn.w1 : lw.moe.shared_w1;
    const bool ffn_uses_q8 = (x_q8_buf != nullptr && x_q8_buf->qs != nullptr && !is_prefill &&
                              rows <= k_max_decode_m &&
                              seppia::kernels::dense::can_prepare_q8_1(ffn_w1, rows));
    if (!c.is_measuring()) {
        const kernels::WideResOutSpec ffn_o0{
            .read_w3 = lw.hc_ffn.read,
            .norm_w = lw.ffn_norm,
            .out_bf16 = x_ffn.data,
            .q8_qs = ffn_uses_q8 ? x_q8_buf->qs : nullptr,
            .q8_ds = ffn_uses_q8 ? x_q8_buf->ds : nullptr,
            .q8_needs_sum = ffn_uses_q8 && seppia::kernels::dense::q8_1_needs_sum(ffn_w1.format),
        };
        kernels::wide_res_write_mix_read_norm(streams.data, lw.hc_attn.mix, lw.hc_attn.write,
                                              mixer_out.data, nullptr, nullptr, ffn_o0, nullptr,
                                              rows, dim, model_.rms_norm_eps, c.stream, enable_pdl,
                                              use_clusters);
    }

    const seppia::kernels::dense::Q8Scratch* const ffn_q8 = ffn_uses_q8 ? x_q8_buf : nullptr;
    const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(block_idx);
    const float* const steer_f32 = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
    if (lw.ffn == FfnKind::dense) {
        run_sqrelu_mlp(c, lw.dense_ffn.w1, lw.dense_ffn.w2, arch.act_clamp, x_ffn, ffn_q8, ffn_out,
                       facts(), paths(), !is_prefill);
        if (!c.is_measuring()) emit_post_block_write(ffn_out.data, nullptr, steer_f32);
    } else if (lw.ffn == FfnKind::moe) {
        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        const std::size_t l2_warm_b = nn::dense_l2_warm_bytes(lw.moe.latent_up);
        run_latent_moe_exec(c, lw.moe, x_ffn, x_routed, ffn_out, moe_routed_out, rows, is_prefill,
                            &moe_fork, ffn_q8, l2_warm_b > 0 ? lw.moe.latent_up.data : nullptr,
                            l2_warm_b);
        if (!c.is_measuring()) {
            emit_post_block_write(ffn_out.data, moe_routed_out.data, steer_f32);
        }
    }
}

void Model::emit_step_body(nn::Ctx& c, const nn::StepKey& key, int rows, int pos0,
                           const int64_t* pos_dev, const int32_t* tok_dev,
                           const __nv_bfloat16* embed_override,
                           const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                           bool is_prefill, bool defer_gdp, const int32_t* block_table,
                           int max_pages, float* logits_out, __nv_bfloat16* y_final_out,
                           int slot_id, __nv_bfloat16* taps_out,
                           const seppia::kernels::TreeSpec* tree_spec_dev) {
    SEPPIA_CHECK(defer_gdp == ((key.flags & k_step_defer_gdp) != 0),
                 "nemochonk::emit_step_body: defer_gdp flag mismatch");
    SEPPIA_CHECK((tree_spec_dev != nullptr) == ((key.flags & k_step_tree_verify) != 0),
                 "nemochonk::emit_step_body: tree_verify flag mismatch");
    auto sc = c.scope();
    const int dim = model_.hidden;
    const bool sparse_dsa = (key.flags & k_step_sparse_dsa) != 0;

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (embed_override != nullptr) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(emb.data, embed_override,
                                       static_cast<std::size_t>(rows) * dim * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    } else {
        embed_tokens_to_bf16(c, tok_dev, {}, rows, emb);
    }

    auto streams = c.alloc<float>(rows * model_.hc_count, dim);
    if (!c.is_measuring()) kernels::wide_res_init(emb.data, streams.data, rows, dim, c.stream);

    auto x_mixer = c.alloc<__nv_bfloat16>(rows, dim);
    auto mixer_out = c.alloc<__nv_bfloat16>(rows, dim);
    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    auto x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
    auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
    auto moe_routed_out = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Tensor<__nv_bfloat16> y_final =
        y_final_out != nullptr ? nn::Tensor<__nv_bfloat16>{y_final_out, rows, dim}
                               : c.alloc<__nv_bfloat16>(rows, dim);

    const bool alloc_x_q8 = !is_prefill && rows <= k_max_decode_m && (dim & 31) == 0;
    auto x_q8_ws = alloc_x_q8
                       ? c.alloc_ws(seppia::kernels::dense::q8_1_scratch_bytes(rows, dim))
                       : nn::Workspace{};
    const auto x_q8_buf =
        alloc_x_q8 ? seppia::kernels::dense::bind_q8_1_scratch(x_q8_ws.data, x_q8_ws.bytes, rows,
                                                               dim)
                   : seppia::kernels::dense::Q8Scratch{};

    const int n_blocks = static_cast<int>(weights_->layers.size());
    __nv_bfloat16* const block_taps = ((key.flags & k_step_record_taps) != 0) ? taps_out : nullptr;
    const seppia::kernels::TreeSpec* const block_tree =
        ((key.flags & k_step_tree_verify) != 0) ? tree_spec_dev : nullptr;
    for (int b = 0; b < n_blocks; ++b) {
        const LayerWeights* next_lw =
            (b + 1 < n_blocks) ? &weights_->layers[static_cast<std::size_t>(b + 1)] : nullptr;
        const nn::Tensor<__nv_bfloat16> tail_y =
            (b + 1 == n_blocks) ? y_final : nn::Tensor<__nv_bfloat16>{};
        emit_transformer_block(c, b, streams, x_mixer, mixer_out, x_ffn, x_moe_pre, ffn_out,
                               moe_routed_out, rows, pos0, pos_dev, is_prefill, defer_gdp,
                               sparse_dsa, block_table, max_pages, slots_dev, bucket_slots, slot_id,
                               b > 0, alloc_x_q8 ? &x_q8_buf : nullptr, next_lw, tail_y, block_taps,
                               block_tree);
    }

    if (!c.is_measuring() && kv::is_sealed(kv_.format) && !is_prefill && state_->num_dsa > 0 &&
        slots_dev == nullptr && (key.flags & (k_step_tree_verify | k_step_defer_gdp)) == 0) {
        spec::commit_gqa_solo(make_gqa_commit_target(), pos0, pos_dev, rows, false, true, nullptr,
                              block_table, max_pages, c.stream);
    }

    if (!c.is_measuring() && n_blocks == 0) {
        kernels::wide_res_read_norm(streams.data, weights_->hc_head_read, weights_->output_norm,
                                    y_final.data, rows, dim, model_.rms_norm_eps, c.stream);
    }

    if (key.head_kind == k_head_none) return;

    const nn::LmHead head = make_lm_head();
    if (key.head_kind == k_head_prefill_last) {
        nn::Tensor<__nv_bfloat16> last_row{
            y_final.data + static_cast<std::size_t>(rows - 1) * dim, 1, dim};
        emit_lm_head(c, head, last_row,
                     {.path = nn::HeadSamplePath::dense_logits, .logits_dev = logits_out});
        return;
    }

    const auto head_path = static_cast<nn::HeadSamplePath>(key.head_kind);
    const int top_k = (head_path == nn::HeadSamplePath::pruned_topk) ? k_graph_top_k : 1;
    emit_lm_head(c, head, y_final,
                 {
                     .path = head_path,
                     .top_k = top_k,
                     .slots_dev = slots_dev,
                     .capture_slots = bucket_slots,
                     .pruned = &pruned_head_,
                     .round_bf16_out = (head_path == nn::HeadSamplePath::pruned_topk),
                     .logits_dev = logits_out,
                     .solo_ids_out = (top_k == 1) ? state_->dev_argmax : state_->dev_topk_ids,
                     .solo_vals_out = (top_k > 1) ? state_->dev_topk_vals : nullptr,
                 });
}

void Model::measure_and_alloc_decode_scratch() {
    std::size_t peak = 0;
    const int max_r = std::clamp(
        std::max({k_max_wide_verify_m, slots_.max_slots, state_->batch_logits_rows}),
        k_max_wide_verify_m, k_max_step_rows);
    const std::array<int, 4> probe_rows{1, k_max_decode_m,
                                        std::min(moe::k_spill_max_decode_rows, max_r), max_r};
    const auto* const dummy_slots = sampler_.slot_inputs_dev();
    for (int r : probe_rows) {
        for (bool sp : {false, true}) {
            for (bool paged : {false, true}) {
                if (paged && dummy_slots == nullptr) continue;
                const int b_slots = paged ? std::min(r, slots_.max_slots) : 1;
                const nn::StepKind sk =
                    paged ? nn::StepKind::batch_verify
                          : (r > 1 ? nn::StepKind::wide_verify : nn::StepKind::linear_decode);
                const auto measure_with = [&](nn::HeadSamplePath hp) {
                    const nn::StepKey key = make_step_key(
                        r, b_slots, static_cast<uint8_t>(hp), static_cast<uint8_t>(sk),
                        sp ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0});
                    nn::Ctx m = nn::Ctx::measure();
                    emit_step_body(m, key, r, 0, nullptr, nullptr, nullptr,
                                   paged ? dummy_slots : nullptr, b_slots, false, false, nullptr, 0,
                                   state_->dev_logits, state_->dev_y_final, 0);
                    peak = std::max(peak, m.total_bytes());
                };
                measure_with(nn::HeadSamplePath::dense_logits);
                if (r > k_max_decode_m && pruned_head_.ready) {
                    measure_with(nn::HeadSamplePath::pruned_argmax);
                }
            }
        }
    }
    const std::size_t alloc_bytes = std::max<std::size_t>(peak, 4096);
    if (state_->decode_scratch.capacity_bytes() < alloc_bytes) {
        state_->decode_scratch.resize(alloc_bytes, stream_.get());
    }
}

cuda::GraphOutcome Model::run_step_graphed(const nn::StepKey& key, bool allow_graph,
                                           bool emit_step_io,
                                           FunctionRef<void(nn::Ctx&)> emit) {
    Stream s = stream_.get();
    if (kv_.resident.is_active()) kv_.resident.wait_d2h_on_compute(s);
    const bool use_spill = (weights_->spill_moe != nullptr);
    models::StepLaunch launch{
        .graphs = &step_graphs_,
        .stream = s,
        .scratch_ptr = state_->decode_scratch.data(),
        .scratch_bytes = state_->decode_scratch.capacity_bytes(),
        .q8_ws = {state_->q8_workspace.data(), state_->q8_workspace.bytes()},
        .step_io = emit_step_io ? step_io_.ref(state_->step_in_dev) : models::StepIoRef{},
        .spill_moe = use_spill ? weights_->spill_moe.get() : nullptr,
        .pending_spill_settle_rows = use_spill ? &state_->pending_spill_settle_rows : nullptr,
        .next_spill_settle_rows = use_spill ? std::max(1, static_cast<int>(key.bucket_rows)) : 0,
        .l2_persist = &state_->l2_persist,
        .suspend_l2_window = key.bucket_slots > 1,
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .metric = (key.step_kind == static_cast<uint8_t>(nn::StepKind::wide_verify))
                      ? models::StepMetric::spec
                      : models::StepMetric::decode,
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "nemochonk: step graph capture failed",
    };
    return models::run_graphed_step(launch, key, emit);
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_wide_verify_m, "nemochonk::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= kv_.max_ctx,
                 "nemochonk::set_inputs: position exceeds max_ctx");

    step_io_.wait_in_consumed();
    StepInDev& in = *step_io_.in_host();
    in = {};
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tok;
        in.tokens[i] = tok;
    }
    in.pos[0] = static_cast<int64_t>(position);
    in.pos[1] = static_cast<int64_t>(position);
    in.active_rows = m;
    in.active_slots = 1;
    state_->cur_pos = position;
}

const float* Model::run_step(int m) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "nemochonk::run_step: invalid width");
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    ensure_mapped_ctx(state_->cur_pos + m, s);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}.forward_host(
            c, {state_->last_set_tokens.data(), static_cast<std::size_t>(m)},
            {state_->dev_embed_stage, m, model_.hidden});
    }

    const int32_t* const bt = slot0_block_table();
    const uint8_t flags =
        (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
        (wants_sparse_dsa(state_->cur_pos + m, model_) ? static_cast<uint8_t>(k_step_sparse_dsa)
                                                       : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0});
    const nn::StepKey key = make_step_key(
        m, 1, static_cast<uint8_t>(nn::HeadSamplePath::dense_logits),
        static_cast<uint8_t>(nn::StepKind::linear_decode), flags);

    auto emit_step = [&](nn::Ctx& c) {
        emit_step_body(c, key, m, state_->cur_pos, state_->step_in_dev->pos,
                       state_->step_in_dev->tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                       false, false, bt, bt != nullptr ? slots_.max_pages_per_slot : 0,
                       state_->dev_logits, state_->dev_y_final, 0);
    };
    (void)run_step_graphed(key, true, true, emit_step);
    return state_->dev_logits;
}

const float* Model::step_logits(std::span<const int32_t> tokens, int pos) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    set_inputs(tokens, pos);
    const float* logits = run_step(static_cast<int>(tokens.size()));
    if (tokens.size() == 1) {
        state_->cur_pos = pos + 1;
        if (!slots_.host_slot_pos.empty()) slots_.host_slot_pos[0] = state_->cur_pos;
    }
    return logits;
}

std::size_t Model::measure_prefill_scratch_bytes(int target) {
    const int t = std::max(target, 64);
    std::size_t need = 4096;
    for (int p : nn::prefill_measure_grid(t)) {
        const int probe_pos0 = kv::is_sealed(kv_.format) ? std::max(0, kv_.max_ctx - p) : 0;
        for (bool sp : {false, true}) {
            const nn::StepKey key = make_step_key(
                0, 1, k_head_prefill_last, static_cast<uint8_t>(nn::StepKind::linear_decode),
                sp ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0});
            nn::Ctx m = nn::Ctx::measure();
            emit_step_body(m, key, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true,
                           false, nullptr, 0, state_->dev_logits, nullptr, 0);
            need = std::max(need, m.total_bytes());
        }
    }
    return need;
}

void Model::ensure_prefill_scratch(int chunk_tokens) {
    const int target = std::max(chunk_tokens, 64);
    if (state_->prefill_tok_ring.capacity_tokens() < target) {
        state_->prefill_tok_ring.init(
            target, "nemochonk::prefill: token upload fell back to pageable H2D");
    }
    if (chunk_tokens <= state_->prefill_scratch_hwm && state_->prefill_scratch.data() != nullptr &&
        state_->prefill_io_arena.data() != nullptr) {
        return;
    }
    const std::size_t need = measure_prefill_scratch_bytes(target);
    const PrefillIoLayout io = layout_prefill_io(target, model_.hidden);
    if (state_->prefill_scratch.capacity_bytes() < need) {
        state_->prefill_scratch.resize(need, stream_.get());
    }
    if (state_->prefill_io_arena.capacity_bytes() < io.total_bytes) {
        state_->prefill_io_arena.resize(io.total_bytes, stream_.get());
    }
    auto* base = static_cast<std::byte*>(state_->prefill_io_arena.data());
    state_->prefill_tok_dev = reinterpret_cast<int32_t*>(base + io.tok_off);
    state_->prefill_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + io.emb_off);
    state_->prefill_y_dev = reinterpret_cast<__nv_bfloat16*>(base + io.y_off);
    state_->vision_break_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + io.brk_off);
    state_->vision_end_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + io.end_off);
    state_->vision_special_tok_dev = reinterpret_cast<int32_t*>(base + io.st_off);
    state_->prefill_scratch_hwm = target;
}

void Model::prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                    spec::Drafter* drafter) {
    SEPPIA_CHECK(out.size() >= reqs.size(), "nemochonk::prefill: output span too small");
    for (std::size_t i = 0; i < reqs.size(); ++i) out[i] = prefill_one(reqs[i], drafter);
}

PrefillOut Model::prefill_one(const PrefillRequest& req, spec::Drafter* drafter) {
    SEPPIA_CHECK(state_ != nullptr && state_->batch_pool_initialized,
                 "nemochonk: init_batch_pool must be called first");
    PrefillOut out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < slots_.max_slots, "nemochonk::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= kv_.max_ctx,
                 "nemochonk::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    cuda::L2SuspendScope l2_suspend(s);
    flush_pending_gdp_if_needed(s);

    auto make_reclaim_targets = [&](bool include_scratch) -> ReclaimTargets {
        ReclaimTargets t{};
        t.stream = s;
        t.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        t.mode = cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        t.reservoir = &kv_.reservoir;
        if (include_scratch) {
            t.scratch_arenas = {&state_->prefill_scratch, &state_->prefill_io_arena,
                                &state_->prefill_taps_arena, nullptr};
        }
        t.moe_cache = &weights_->moe_cache;
        t.spill_moe = weights_->spill_moe.get();
        t.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
        t.model = this;
        t.drafter = drafter_;
        return t;
    };

    VramLoan vis_loan;
    std::vector<PromptImage> active_imgs;
    std::vector<vision::EncodedImage> enc_imgs;
    if (!req.images.empty()) {
        active_imgs = vision::filter_active_prompt_images(req.images, vision_grid(), req.start_pos,
                                                          req.start_pos + n_tok);
    }
    if (!active_imgs.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "nemochonk::prefill: image supplied but vision encoder is not loaded");
        vis_loan = reclaim_vram(make_reclaim_targets(true), vision_encode_scratch_bytes(active_imgs));
        if (state_->prefill_io_arena.capacity_bytes() == 0) release_prefill_scratch(*state_);
        vision::ScratchScope vis_guard(
            vision_.get(), s,
            models::should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                                  vis_loan.did_reclaim()));
        enc_imgs.reserve(active_imgs.size());
        for (const PromptImage& img : active_imgs) {
            if (req.cancel.is_requested()) {
                out.cancelled = true;
                return out;
            }
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "nemochonk::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(
                img.rgb->data(), img.height_px, img.width_px,
                {state_->q8_workspace.data(), state_->q8_workspace.bytes()}));
        }
    }

    if (req.page_ids.empty()) ensure_mapped_ctx(req.start_pos + n_tok, s);

    const bool capture_dflash_taps = (num_taps_ > 0 && (drafter != nullptr || req.record_taps));
    const auto prefill_demand = [&](int chunk) -> PrefillArenaDemand {
        const int target = std::max(chunk, 64);
        const std::size_t est_taps =
            capture_dflash_taps
                ? (static_cast<std::size_t>(std::max(chunk, 1)) * num_taps_ * model_.hidden *
                   sizeof(uint16_t))
                : std::size_t{0};
        return {
            .need_scratch_bytes = measure_prefill_scratch_bytes(target),
            .cur_scratch_bytes = state_->prefill_scratch.capacity_bytes(),
            .need_io_bytes = layout_prefill_io(target, model_.hidden).total_bytes,
            .cur_io_bytes = state_->prefill_io_arena.capacity_bytes(),
            .need_taps_bytes = est_taps,
            .cur_taps_bytes = state_->prefill_taps_arena.capacity_bytes(),
        };
    };

    constexpr int k_spill_staged_prefill_chunk_tokens = 4096;
    int staged_chunk_cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    if (weights_->spill_moe != nullptr) {
        staged_chunk_cap =
            std::min(kv_.max_ctx, std::max(staged_chunk_cap, k_spill_staged_prefill_chunk_tokens));
    }
    VramLoan scratch_loan;
    moe::Spill::PrefillScope spill_scope;
    struct SpillPrefillCleanup {
        State* st = nullptr;
        Stream stream = nullptr;
        bool release_scratch = false;
        ~SpillPrefillCleanup() noexcept {
            if (st == nullptr) return;
            st->active_spill_prefill = nullptr;
            if (release_scratch && (st->prefill_scratch.capacity_bytes() > 0 ||
                                    st->prefill_io_arena.capacity_bytes() > 0 ||
                                    st->prefill_taps_arena.capacity_bytes() > 0)) {
                cuda::drain_teardown(stream);
                release_prefill_scratch(*st);
            }
        }
    } spill_cleanup{state_.get(), s, weights_->spill_moe != nullptr};

    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        const std::size_t state_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * model_.hidden * sizeof(float) +
            (capture_dflash_taps
                 ? (static_cast<std::size_t>(num_taps_) * model_.hidden * sizeof(uint16_t))
                 : 0u);
        int est_chunk = std::min(n_tok, staged_chunk_cap);
        while (true) {
            spill_scope = weights_->spill_moe->start_prefill(
                n_tok, prefill_arena_reclaim_bytes(prefill_demand(est_chunk)), s, est_chunk,
                state_bytes_per_tok);
            if (spill_scope.is_staged() || est_chunk <= 512 ||
                n_tok <= weights_->spill_moe->crossover_tokens()) {
                staged_chunk_cap = est_chunk;
                break;
            }
            est_chunk = std::max(512, est_chunk / 2);
        }
        state_->active_spill_prefill = &spill_scope;
    }

    if (!req.page_ids.empty()) set_slot_pages(slot_id, req.page_ids);
    const int32_t* const block_table =
        (state_->batch_pool_initialized &&
         !slots_.host_slot_pages[static_cast<std::size_t>(slot_id)].empty())
            ? (slots_.dev_block_tables + static_cast<int64_t>(slot_id) * slots_.max_pages_per_slot)
            : nullptr;
    const int max_pages = block_table != nullptr ? slots_.max_pages_per_slot : 0;

    const bool unstaged_spill = (weights_->spill_moe != nullptr && !spill_scope.is_staged());
    const int effective_profile_cap =
        (weights_->spill_moe != nullptr && spill_scope.is_staged())
            ? std::max(64, staged_chunk_cap)
            : std::max(64, cfg_.profile.prefill_chunk_tokens);
    const int cur_ceiling = state_->prefill_chunk_ceiling.load(std::memory_order_acquire);
    const PrefillChunkDecision chunk_dec = resolve_prefill_chunk_decision(
        effective_profile_cap, effective_profile_cap, cur_ceiling, unstaged_spill,
        moe::k_spill_max_decode_rows);
    if (chunk_dec.updated_ceiling != cur_ceiling) {
        state_->prefill_chunk_ceiling.store(chunk_dec.updated_ceiling, std::memory_order_release);
        const int base = std::max(1, cfg_.profile.prefill_chunk_tokens);
        set_effective_prefill_chunk_tokens(
            chunk_dec.updated_ceiling > 0 ? std::min(base, chunk_dec.updated_ceiling) : base);
    }
    const int chunk_cap = chunk_dec.exec_chunk_cap;
    const int exec_chunk = std::min(n_tok, chunk_cap);
    const std::size_t scratch_reclaim = prefill_arena_reclaim_bytes(prefill_demand(exec_chunk));
    if (scratch_reclaim > 0 && !spill_scope.is_staged()) {
        scratch_loan = reclaim_vram(make_reclaim_targets(false), scratch_reclaim);
    }
    ensure_prefill_scratch(exec_chunk);
    if (capture_dflash_taps) ensure_prefill_taps_cap(exec_chunk);

    if (!active_imgs.empty()) {
        state_->host_special_ids_pinned[0] = weights_->arch.vision.image_break_id;
        state_->host_special_ids_pinned[1] = weights_->arch.vision.image_end_id;
        CUDA_CHECK(cudaMemcpyAsync(state_->vision_special_tok_dev, state_->host_special_ids_pinned,
                                   2u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        if (weights_->embed_on_host) {
            emb.forward_host(c, {state_->host_special_ids_pinned, 1},
                             {state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward_host(c, {state_->host_special_ids_pinned + 1, 1},
                             {state_->vision_end_emb_dev, 1, model_.hidden});
        } else {
            emb.forward(c, state_->vision_special_tok_dev, 1,
                        {state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward(c, state_->vision_special_tok_dev + 1, 1,
                        {state_->vision_end_emb_dev, 1, model_.hidden});
        }
    }

    const bool capture_mtp_h =
        !capture_dflash_taps && ((drafter != nullptr && drafter->has_taps()) || req.record_taps);
    int32_t* const chunk_tok_dev = state_->prefill_tok_dev;
    __nv_bfloat16* const chunk_emb_dev = state_->prefill_emb_dev;
    __nv_bfloat16* const chunk_y_dev = state_->prefill_y_dev;
    float* const slot_logits_dst =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits + static_cast<int64_t>(slot_id) * model_.vocab_size)
            : state_->dev_logits;

    auto embed_chunk = [&](std::span<const int32_t> chunk_host, int pos0,
                           nn::Tensor<__nv_bfloat16> dst_emb) {
        const int cur = static_cast<int>(chunk_host.size());
        nn::Ctx ec = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        if (weights_->embed_on_host) {
            embed_tokens_to_bf16(ec, nullptr, chunk_host, cur, dst_emb);
        } else {
            state_->prefill_tok_ring.upload(
                chunk_tok_dev, chunk_host, s,
                "nemochonk::prefill: token upload fell back to pageable H2D");
            embed_tokens_to_bf16(ec, chunk_tok_dev, {}, cur, dst_emb);
        }
        for (std::size_t ii = 0; ii < active_imgs.size(); ++ii) {
            const PromptImage& pi = active_imgs[ii];
            const vision::EncodedImage& ev = enc_imgs[ii];
            const int img_begin = pi.token_pos;
            const int ov_begin = std::max(pos0, img_begin);
            const int ov_end = std::min(pos0 + cur, img_begin + ev.total_tokens);
            if (ov_begin < ov_end) {
                kernels::pixtral_scatter_image_tokens(
                    dst_emb.data, ev.embeddings.data(), state_->vision_break_emb_dev,
                    state_->vision_end_emb_dev, ov_begin - pos0, ov_begin - img_begin,
                    ov_end - ov_begin, ev.merged_h, ev.merged_w, model_.hidden, s);
            }
        }
    };

    auto finish_chunk_taps = [&](std::span<const int32_t> chunk_host, int pos0, bool is_last,
                                 const __nv_bfloat16* y_dev, const __nv_bfloat16* taps_dev) {
        const int cur = static_cast<int>(chunk_host.size());
        const uint16_t* const notify_taps =
            capture_dflash_taps
                ? reinterpret_cast<const uint16_t*>(taps_dev)
                : (capture_mtp_h ? reinterpret_cast<const uint16_t*>(y_dev) : nullptr);
        if (drafter != nullptr) {
            models::notify_drafter_prefill({
                .drafter = drafter,
                .tokens = chunk_host,
                .taps_dev = notify_taps,
                .tap_row_elems = capture_dflash_taps ? (num_taps_ * model_.hidden) : model_.hidden,
                .slot_id = slot_id,
                .pos0 = pos0,
                .stream = s,
            });
        }
        if (capture_mtp_h) {
            const std::size_t row_bytes = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            const __nv_bfloat16* last_h =
                y_dev + static_cast<std::size_t>(cur - 1) * model_.hidden;
            CUDA_CHECK(cudaMemcpyAsync(
                state_->prev_chunk_last_h + static_cast<std::size_t>(slot_id) * model_.hidden,
                last_h, row_bytes, cudaMemcpyDeviceToDevice, s));
            state_->prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = pos0 + cur - 1;
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_y_final, last_h, row_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    };

    const bool can_multi_chunk_spilled =
        weights_->moe_host_layers > 0 && n_tok > chunk_cap &&
        (weights_->spill_moe == nullptr || spill_scope.is_staged());
    if (can_multi_chunk_spilled) {
        const int dim = model_.hidden;
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * dim * sizeof(float);
        const std::size_t taps_bytes_per_tok =
            capture_dflash_taps
                ? (static_cast<std::size_t>(num_taps_) * dim * sizeof(uint16_t))
                : 0u;

        std::size_t avail_span_bytes = 0;
        if (const auto avail =
                cuda::try_available_vram_above_floor(-1, cfg_.inference_vram_floor_bytes())) {
            avail_span_bytes =
                (weights_->spill_moe != nullptr && spill_scope.is_staged())
                    ? std::min(spill_scope.span_plan().state_bytes, *avail)
                    : (*avail / 2u);
        }
        const moe::PrefillSpanPlan span_plan = moe::plan_prefill_span(
            n_tok, chunk_cap, stream_bytes_per_tok + taps_bytes_per_tok, avail_span_bytes);

        if (span_plan.chunks_per_span >= 2) {
            cuda::Arena pass_streams_arena(
                static_cast<std::size_t>(span_plan.span_tokens) * stream_bytes_per_tok);
            cuda::Arena pass_taps_arena;
            __nv_bfloat16* pass_taps = nullptr;
            if (capture_dflash_taps) {
                pass_taps_arena.resize(
                    static_cast<std::size_t>(span_plan.span_tokens) * taps_bytes_per_tok, s);
                pass_taps = static_cast<__nv_bfloat16*>(pass_taps_arena.data());
            }
            cuda::StreamDrain drain_pass(s);
            auto* pass_streams = static_cast<float*>(pass_streams_arena.data());

            const int n_blocks = static_cast<int>(weights_->layers.size());
            int done = 0;
            while (done < n_tok) {
                if (req.cancel.is_requested()) {
                    out.cancelled = true;
                    out.processed_tokens = done;
                    return out;
                }
                if (done > 0 && weights_->spill_moe != nullptr && spill_scope.is_staged()) {
                    spill_scope.prefetch_pass_start(s);
                }
                const int pass_toks = std::min(n_tok - done, span_plan.span_tokens);
                const int num_chunks = math::ceil_div(pass_toks, chunk_cap);

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int chunk_offset = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                    const int pos0 = req.start_pos + done + chunk_offset;
                    nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, dim};
                    embed_chunk(req.tokens.subspan(static_cast<std::size_t>(done + chunk_offset),
                                                   static_cast<std::size_t>(cur)),
                                pos0, emb_t);
                    float* st_ptr =
                        pass_streams +
                        static_cast<std::size_t>(chunk_offset) * model_.hc_count * dim;
                    kernels::wide_res_init(emb_t.data, st_ptr, cur, dim, s);
                }

                for (int b = 0; b < n_blocks; ++b) {
                    if (req.cancel.is_requested()) {
                        out.cancelled = true;
                        out.processed_tokens = done;
                        return out;
                    }
                    for (int ci = 0; ci < num_chunks; ++ci) {
                        const int chunk_offset = ci * chunk_cap;
                        const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                        const int pos0 = req.start_pos + done + chunk_offset;
                        float* st_ptr =
                            pass_streams +
                            static_cast<std::size_t>(chunk_offset) * model_.hc_count * dim;
                        nn::Ctx pc = nn::Ctx::over(
                            state_->prefill_scratch.data(),
                            state_->prefill_scratch.capacity_bytes(), s, {},
                            {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                        nn::Tensor<float> streams_t{st_ptr, cur * model_.hc_count, dim};
                        auto x_mixer = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto mixer_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto x_ffn = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto x_moe_pre = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto ffn_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto moe_routed_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        __nv_bfloat16* const chunk_taps =
                            pass_taps != nullptr
                                ? (pass_taps +
                                   static_cast<std::size_t>(chunk_offset) * num_taps_ * dim)
                                : nullptr;
                        emit_transformer_block(
                            pc, b, streams_t, x_mixer, mixer_out, x_ffn, x_moe_pre, ffn_out,
                            moe_routed_out, cur, pos0, nullptr, true, false,
                            wants_sparse_dsa(pos0 + cur, model_), block_table, max_pages, nullptr,
                            1, slot_id, false, nullptr, nullptr, {}, chunk_taps, nullptr);
                    }
                }

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int chunk_offset = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                    const int pos0 = req.start_pos + done + chunk_offset;
                    const bool is_last = (done + chunk_offset + cur == n_tok);
                    float* st_ptr =
                        pass_streams +
                        static_cast<std::size_t>(chunk_offset) * model_.hc_count * dim;
                    kernels::wide_res_read_norm(st_ptr, weights_->hc_head_read,
                                                weights_->output_norm, chunk_y_dev, cur, dim,
                                                model_.rms_norm_eps, s);
                    if (is_last && req.wants_logits) {
                        nn::Ctx pc = nn::Ctx::over(
                            state_->prefill_scratch.data(),
                            state_->prefill_scratch.capacity_bytes(), s, {},
                            {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                        make_lm_head().forward(
                            pc,
                            {chunk_y_dev + static_cast<std::size_t>(cur - 1) * dim, 1, dim},
                            {slot_logits_dst, 1, model_.vocab_size});
                    }
                    const __nv_bfloat16* const chunk_taps =
                        pass_taps != nullptr
                            ? (pass_taps + static_cast<std::size_t>(chunk_offset) * num_taps_ * dim)
                            : nullptr;
                    finish_chunk_taps(req.tokens.subspan(
                                          static_cast<std::size_t>(done + chunk_offset),
                                          static_cast<std::size_t>(cur)),
                                      pos0, is_last, chunk_y_dev, chunk_taps);
                }

                done += pass_toks;
                slots_.host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
                if (slot_id == 0) state_->cur_pos = req.start_pos + done;
            }

            out.processed_tokens = done;
            out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
            return out;
        }
    }

    int done = 0;
    while (done < n_tok) {
        if (req.cancel.is_requested()) {
            out.cancelled = true;
            out.processed_tokens = done;
            return out;
        }
        const int cur = std::min(chunk_cap, n_tok - done);
        const int pos0 = req.start_pos + done;
        const bool is_last = (done + cur == n_tok);
        const auto chunk_host =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(cur));
        const __nv_bfloat16* emb_override = nullptr;

        if (!req.images.empty() || weights_->embed_on_host) {
            nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, model_.hidden};
            embed_chunk(chunk_host, pos0, emb_t);
            emb_override = emb_t.data;
        } else {
            state_->prefill_tok_ring.upload(
                chunk_tok_dev, chunk_host, s,
                "nemochonk::prefill: token upload fell back to pageable H2D");
        }

        const uint8_t flags =
            (block_table != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
            (wants_sparse_dsa(pos0 + cur, model_) ? static_cast<uint8_t>(k_step_sparse_dsa)
                                                  : uint8_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
            (capture_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0});
        const nn::StepKey key = make_step_key(
            0, 1, (is_last && req.wants_logits) ? k_head_prefill_last : k_head_none,
            static_cast<uint8_t>(nn::StepKind::linear_decode), flags);

        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s, {},
                                   {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_scope.is_staged();
        {
            moe::SpillWindow spill_win(spill_decode_chunk ? weights_->spill_moe.get() : nullptr, s);
            emit_step_body(pc, key, cur, pos0, nullptr, chunk_tok_dev, emb_override, nullptr, 1,
                           true, false, block_table, max_pages,
                           (is_last && req.wants_logits) ? slot_logits_dst : nullptr,
                           capture_mtp_h ? chunk_y_dev : nullptr, slot_id,
                           capture_dflash_taps ? state_->dev_prefill_taps : nullptr, nullptr);
            spill_win.commit(0);
        }
        if (spill_decode_chunk) weights_->spill_moe->settle_accepted(cur);

        finish_chunk_taps(chunk_host, pos0, is_last, chunk_y_dev, state_->dev_prefill_taps);

        done += cur;
        slots_.host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
        if (slot_id == 0) state_->cur_pos = req.start_pos + done;
    }

    out.processed_tokens = done;
    out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
    moe_tier_.refresh_stats();
    return out;
}

}  // namespace seppia::models::nemochonk
