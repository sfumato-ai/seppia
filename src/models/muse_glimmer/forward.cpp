#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/graph.h"
#include "models/common/hybrid.h"
#include "models/common/vision_vram.h"
#include "models/common/weight_layout.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;

kernels::attn::GqaShape make_gqa_shape(const ArchParams& arch) noexcept {
    return kernels::attn::GqaShape{
        .q_heads = arch.q_heads,
        .kv_heads = arch.kv_heads,
        .head_dim = arch.head_dim,
    };
}

const int32_t* slot0_block_table_of(const State& st) noexcept {
    if (!st.batch_pool_initialized || st.dev_block_tables == nullptr ||
        st.max_pages_per_slot <= 0 || st.host_slot_pages.empty() ||
        st.host_slot_pages[0].empty()) {
        return nullptr;
    }
    return st.dev_block_tables;
}

struct PrefillIoLayout {
    std::size_t tok_off = 0;
    std::size_t emb_off = 0;
    std::size_t total_bytes = 0;
};

PrefillIoLayout layout_prefill_io(int target, int hidden) noexcept {
    const int rows = std::max(target, 64);
    const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    Bump pb;
    PrefillIoLayout l{};
    l.tok_off = model::bump_offset(pb, static_cast<std::size_t>(rows) * sizeof(int32_t));
    l.emb_off = model::bump_offset(pb, static_cast<std::size_t>(rows) * row_bytes);
    l.total_bytes = pb.offset;
    return l;
}

}  // namespace

void Runtime::stage_step_in(Stream s) {
    CUDA_CHECK(cudaMemcpyAsync(state_->step_in_dev, state_->step_io.in_host(), sizeof(StepInDev),
                               cudaMemcpyHostToDevice, s));
}

void Runtime::embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                                   std::span<const int32_t> host_tokens, int rows,
                                   nn::Tensor<__nv_bfloat16> out) const {
    nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
    if (weights_->embed_on_host) {
        if (!host_tokens.empty()) {
            emb.forward_host(c, host_tokens, out);
        } else if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(weights_->arch.hidden) *
                sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(out.data, state_->dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        return;
    }
    emb.forward(c, tok_dev, rows, out);
}

void Runtime::forward_step(nn::Ctx& c, const StepGraphKey& key, int rows, int pos0,
                           const int64_t* pos_dev, const int32_t* tok_dev,
                           const __nv_bfloat16* embed_override, const kernels::SlotInput* slots_dev,
                           int bucket_slots, bool is_prefill, bool defer_swa,
                           const int32_t* block_table, int max_pages, float* logits_out,
                           __nv_bfloat16* y_final_out, int slot_id, __nv_bfloat16* taps_out,
                           const kernels::TreeSpec* tree_spec_dev, bool embed_already_normed) const {
    auto outer = c.scope();
    const ArchParams& arch = weights_->arch;
    State& st = *state_;
    const int hidden = arch.hidden;
    const int q_dim = arch.q_dim();
    const int kv_dim = arch.kv_dim();
    const int qkvg_dim = arch.qkvg_dim();
    const kernels::attn::GqaShape gqa_shape = make_gqa_shape(arch);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(arch.head_dim));
    const int cc = cfg_.facts.cc_major * 10 + cfg_.facts.cc_minor;
    const bool is_batched = (slots_dev != nullptr);

    auto h = c.alloc<__nv_bfloat16>(rows, hidden);
    if (embed_override != nullptr) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(h.data, embed_override,
                                       static_cast<std::size_t>(rows) *
                                           static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    } else {
        embed_tokens_to_bf16(c, tok_dev, {}, rows, h);
    }
    if (!embed_already_normed) {
        nn::RmsNorm<__nv_bfloat16, float>{nullptr, arch.rms_norm_eps}.forward(c, h, h);
    }

    auto x_norm = c.alloc<__nv_bfloat16>(rows, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(rows, hidden);
    bool cropped_last = false;
    int active_rows = rows;

    const int8_t* const tree_depth_dev =
        (tree_spec_dev != nullptr && !is_batched) ? tree_spec_dev->depth : nullptr;
    const uint64_t* const tree_mask_dev =
        (tree_spec_dev != nullptr && !is_batched) ? tree_spec_dev->attn_mask : nullptr;
    const bool use_fused_sandwich =
        !edit_plan_.is_active() && hidden <= 8192 && ((hidden & 3) == 0);
    if (use_fused_sandwich && arch.num_layers > 0) {
        nn::Tensor<const __nv_bfloat16> h0_view{h.data, rows, hidden};
        nn::Tensor<__nv_bfloat16> xn0_view{x_norm.data, rows, hidden};
        nn::RmsNorm<__nv_bfloat16, float>{weights_->blocks[0].attn_norm, arch.rms_norm_eps}.forward(
            c, h0_view, xn0_view);
    }

    auto apply_nvfp4_step_mode = [&](weights::Dense& dw, int cur_rows,
                                     int& chunk_rows) noexcept {
        const bool use_a16 = cur_rows <= kernels::dense::k_mx_mma_max_m ||
                             (!is_prefill && is_batched && cur_rows <= 64);
        if (use_a16 && dw.format == weights::DenseFormat::nvfp4) {
            dw.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
            if (cur_rows > kernels::dense::k_mx_mma_max_m) {
                chunk_rows = kernels::dense::k_mx_mma_max_m;
            }
        }
    };

    auto make_step_linear = [&](const weights::Dense& w, int cur_rows) noexcept -> nn::Linear {
        weights::Dense dw = w;
        int chunk = 4096;
        apply_nvfp4_step_mode(dw, cur_rows, chunk);
        return nn::Linear{dw, nullptr, &facts(), &paths(), chunk};
    };

    auto stash_swa_kv = [&](std::size_t si, const __nv_bfloat16* k_data,
                            const __nv_bfloat16* v_data, int count_rows) {
        const std::size_t kv_bytes = static_cast<std::size_t>(count_rows) *
                                     static_cast<std::size_t>(kv_dim) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(st.swa_k_stash[si], k_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(st.swa_v_stash[si], v_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
    };

    auto pack_full_kv = [&](std::size_t fi, const __nv_bfloat16* k_data,
                            const __nv_bfloat16* v_data, int count_rows, void* k_sink_slot,
                            void* v_sink_slot, void* k_win_slot, void* v_win_slot,
                            bool use_paged) {
        if (use_paged) {
            kernels::attn::GqaPackKvPaged pk{};
            pk.format = st.kv_fmt;
            pk.k = k_data;
            pk.v = v_data;
            pk.tokens = count_rows;
            pk.pos0 = pos0;
            pk.block_table = block_table;
            pk.max_pages = max_pages;
            pk.k_cache = st.kv_k[fi];
            pk.v_cache = st.kv_v[fi];
            pk.aux_cache = st.kv_aux[fi];
            pk.k_page_stride_bytes = st.kv_k_page_stride;
            pk.v_page_stride_bytes = st.kv_v_page_stride;
            pk.aux_page_stride_bytes = st.kv_aux_page_stride;
            pk.k_sink = k_sink_slot;
            pk.v_sink = v_sink_slot;
            pk.k_win = k_win_slot;
            pk.v_win = v_win_slot;
            pk.shape = gqa_shape;
            kernels::attn::gqa_pack_kv_paged(pk, c.stream);
        } else {
            kernels::attn::GqaPackKv pk{};
            pk.format = st.kv_fmt;
            pk.k = k_data;
            pk.v = v_data;
            pk.tokens = count_rows;
            pk.pos0 = pos0;
            pk.pos_dev = pos_dev;
            pk.k_cache = st.kv_k[fi];
            pk.v_cache = st.kv_v[fi];
            pk.aux_cache = st.kv_aux[fi];
            pk.k_sink = k_sink_slot;
            pk.v_sink = v_sink_slot;
            pk.k_win = k_win_slot;
            pk.v_win = v_win_slot;
            pk.block_table = block_table;
            pk.max_pages = max_pages;
            pk.shape = gqa_shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);
        }
    };

    for (int l = 0; l < arch.num_layers; ++l) {
        const BlockWeights& blk = weights_->blocks[static_cast<std::size_t>(l)];
        const bool is_last_layer = (l == arch.num_layers - 1);
        const bool layer_needs_tap =
            (taps_out != nullptr && static_cast<std::size_t>(l) < tap_slot_.size() &&
             tap_slot_[static_cast<std::size_t>(l)] >= 0);
        const bool skip_last_tail =
            is_last_layer && is_prefill && key.head_kind == StepHeadKind::none && !layer_needs_tap;
        const bool can_crop_last =
            is_last_layer && is_prefill && rows > 1 &&
            key.head_kind == StepHeadKind::prefill_last && !layer_needs_tap;

        {
            auto lsc = c.scope();
            nn::Tensor<const __nv_bfloat16> h_view{h.data, active_rows, hidden};
            nn::Tensor<__nv_bfloat16> xn_view{x_norm.data, active_rows, hidden};
            if (!use_fused_sandwich) {
                nn::RmsNorm<__nv_bfloat16, float>{blk.attn_norm, arch.rms_norm_eps}.forward(
                    c, h_view, xn_view);
            }

            const __nv_bfloat16* q_src = nullptr;
            const __nv_bfloat16* k_src = nullptr;
            const __nv_bfloat16* v_src = nullptr;
            const __nv_bfloat16* gate_ptr = nullptr;
            int q_stride = q_dim;
            int k_stride = kv_dim;
            int v_stride = kv_dim;
            int gate_row_stride = q_dim;

            if (blk.qkvg.data != nullptr) {
                auto qkvg = c.alloc<__nv_bfloat16>(active_rows, qkvg_dim);
                make_step_linear(blk.qkvg, active_rows).forward(c, xn_view, qkvg);
                q_src = qkvg.data;
                k_src = qkvg.data + q_dim;
                v_src = qkvg.data + q_dim + kv_dim;
                gate_ptr = qkvg.data + q_dim + 2 * kv_dim;
                q_stride = qkvg_dim;
                k_stride = qkvg_dim;
                v_stride = qkvg_dim;
                gate_row_stride = qkvg_dim;
            } else {
                auto q_raw = c.alloc<__nv_bfloat16>(active_rows, q_dim);
                auto k_raw = c.alloc<__nv_bfloat16>(active_rows, kv_dim);
                auto v_raw = c.alloc<__nv_bfloat16>(active_rows, kv_dim);
                auto g_raw = c.alloc<__nv_bfloat16>(active_rows, q_dim);
                make_step_linear(blk.w_q, active_rows).forward(c, xn_view, q_raw);
                make_step_linear(blk.w_k, active_rows).forward(c, xn_view, k_raw);
                make_step_linear(blk.w_v, active_rows).forward(c, xn_view, v_raw);
                make_step_linear(blk.w_gate, active_rows).forward(c, xn_view, g_raw);
                q_src = q_raw.data;
                k_src = k_raw.data;
                v_src = v_raw.data;
                gate_ptr = g_raw.data;
            }

            const bool direct_full_kv =
                !blk.is_sliding && !kv::is_sealed(st.kv_fmt) && arch.head_dim <= 256 &&
                (!is_batched || (block_table != nullptr && max_pages > 0));
            auto q_buf = c.alloc<__nv_bfloat16>(active_rows, q_dim);
            auto k_buf = direct_full_kv ? nn::Tensor<__nv_bfloat16>{}
                                        : c.alloc<__nv_bfloat16>(active_rows, kv_dim);
            auto v_buf = direct_full_kv ? nn::Tensor<__nv_bfloat16>{}
                                        : c.alloc<__nv_bfloat16>(active_rows, kv_dim);
            if (!c.is_measuring()) {
                hybrid_ops::QsaDirectKvStore kv_store{};
                if (direct_full_kv) {
                    const auto fi = static_cast<std::size_t>(blk.full_idx);
                    kv_store.k_cache = st.kv_k[fi];
                    kv_store.v_cache = st.kv_v[fi];
                    kv_store.aux_cache = st.kv_aux[fi];
                    kv_store.kv_fmt = st.kv_fmt;
                    kv_store.kv_pos0 = pos0;
                    kv_store.kv_pos_dev = pos_dev;
                    kv_store.block_tables = block_table;
                    kv_store.max_pages_per_slot = max_pages;
                    kv_store.k_page_stride_bytes = st.kv_k_page_stride;
                    kv_store.v_page_stride_bytes = st.kv_v_page_stride;
                    kv_store.aux_page_stride_bytes = st.kv_aux_page_stride;
                }
                if (is_batched) {
                    hybrid_ops::qsa_qkv_prep_slots_bf16(
                        q_src, q_stride, k_src, k_stride, v_src, v_stride, nullptr, nullptr,
                        q_buf.data, k_buf.data, v_buf.data, slots_dev, bucket_slots, active_rows,
                        arch.q_heads, arch.kv_heads, arch.head_dim, arch.head_dim,
                        arch.rms_norm_eps, blk.rope_theta, blk.is_sliding, c.stream,
                        direct_full_kv ? &kv_store : nullptr, tree_spec_dev, nullptr,
                        arch.qk_scale_factor, arch.rope_kind, arch.head_dim);
                } else {
                    hybrid_ops::qsa_qkv_prep_bf16(
                        q_src, q_stride, k_src, k_stride, v_src, v_stride, nullptr, nullptr,
                        q_buf.data, k_buf.data, v_buf.data, active_rows, arch.q_heads,
                        arch.kv_heads, arch.head_dim, arch.head_dim, arch.rms_norm_eps,
                        blk.rope_theta, pos0, pos_dev, blk.is_sliding, c.stream, tree_depth_dev,
                        direct_full_kv ? &kv_store : nullptr, arch.qk_scale_factor, arch.rope_kind,
                        arch.head_dim);
                }
            }

            if (skip_last_tail) {
                if (!c.is_measuring()) {
                    if (blk.is_sliding) {
                        const auto si = static_cast<std::size_t>(blk.swa_idx);
                        auto* const k_ring_slot =
                            static_cast<std::byte*>(st.swa_k_ring[si]) +
                            static_cast<int64_t>(slot_id) * st.swa_ring_slot_stride_bytes;
                        auto* const v_ring_slot =
                            static_cast<std::byte*>(st.swa_v_ring[si]) +
                            static_cast<int64_t>(slot_id) * st.swa_ring_slot_stride_bytes;
                        kernels_mg::swa_ring_commit_range(
                            k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                            active_rows, nullptr, arch.sliding_window_tokens, arch.kv_heads,
                            arch.head_dim, c.stream);
                    } else if (!direct_full_kv) {
                        const auto fi = static_cast<std::size_t>(blk.full_idx);
                        void* const k_sink_slot =
                            st.kv_k_sink[fi] != nullptr
                                ? static_cast<std::byte*>(st.kv_k_sink[fi]) +
                                      static_cast<int64_t>(slot_id) * st.sink_slot_stride
                                : nullptr;
                        void* const v_sink_slot =
                            st.kv_v_sink[fi] != nullptr
                                ? static_cast<std::byte*>(st.kv_v_sink[fi]) +
                                      static_cast<int64_t>(slot_id) * st.sink_slot_stride
                                : nullptr;
                        void* const k_win_slot =
                            st.kv_k_win[fi] != nullptr
                                ? static_cast<std::byte*>(st.kv_k_win[fi]) +
                                      static_cast<int64_t>(slot_id) * st.win_slot_stride
                                : nullptr;
                        void* const v_win_slot =
                            st.kv_v_win[fi] != nullptr
                                ? static_cast<std::byte*>(st.kv_v_win[fi]) +
                                      static_cast<int64_t>(slot_id) * st.win_slot_stride
                                : nullptr;
                        pack_full_kv(fi, k_buf.data, v_buf.data, active_rows, k_sink_slot,
                                     v_sink_slot, k_win_slot, v_win_slot, block_table != nullptr);
                    }
                }
                return;
            }

            auto attn_out = c.alloc<__nv_bfloat16>(active_rows, q_dim);

            if (blk.is_sliding) {
                const auto si = static_cast<std::size_t>(blk.swa_idx);
                const int win = arch.sliding_window_tokens;
                if (is_batched) {
                    if (!c.is_measuring()) {
                        if (defer_swa) {
                            stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                        } else {
                            kernels_mg::swa_ring_write_slots(
                                k_buf.data, v_buf.data, st.swa_k_ring[si], st.swa_v_ring[si],
                                st.swa_ring_slot_stride_bytes, slots_dev, bucket_slots, active_rows,
                                win, arch.kv_heads, arch.head_dim, c.stream);
                        }
                    }
                    const std::size_t ws_b =
                        kernels::attn::gqa_decode_paged_scratch_bytes(active_rows, gqa_shape);
                    auto ws = c.alloc_ws(ws_b);
                    if (!c.is_measuring()) {
                        kernels::attn::GqaDecodePaged dp{};
                        dp.q = q_buf.data;
                        dp.gate = gate_ptr;
                        dp.gate_head_stride = arch.head_dim;
                        dp.gate_row_stride = gate_row_stride;
                        dp.format = kv::Format::bf16;
                        dp.k_cache = st.swa_k_ring[si];
                        dp.v_cache = st.swa_v_ring[si];
                        dp.k_win_base = defer_swa ? k_buf.data : nullptr;
                        dp.v_win_base = defer_swa ? v_buf.data : nullptr;
                        dp.win_slot_stride_bytes = 0;
                        dp.slots_dev = slots_dev;
                        dp.slot_trees = tree_spec_dev;
                        dp.bucket_slots = bucket_slots;
                        dp.max_rows = active_rows;
                        dp.scale = attn_scale;
                        dp.scratch = ws.data;
                        dp.scratch_bytes = ws.bytes;
                        dp.out = attn_out.data;
                        dp.shape = gqa_shape;
                        dp.sms = cfg_.facts.sms;
                        dp.window = win;
                        dp.ring_slot_stride_bytes = st.swa_ring_slot_stride_bytes;
                        (void)kernels::attn::gqa_decode_paged(dp, c.stream);
                    }
                } else {
                    auto* const k_ring_slot =
                        static_cast<std::byte*>(st.swa_k_ring[si]) +
                        static_cast<int64_t>(slot_id) * st.swa_ring_slot_stride_bytes;
                    auto* const v_ring_slot =
                        static_cast<std::byte*>(st.swa_v_ring[si]) +
                        static_cast<int64_t>(slot_id) * st.swa_ring_slot_stride_bytes;

                    if (!is_prefill && active_rows <= kernels::attn::k_gqa_max_m) {
                        const std::size_t ws_b =
                            kernels::attn::gqa_decode_scratch_bytes(active_rows, gqa_shape);
                        auto ws = c.alloc_ws(ws_b);
                        if (!c.is_measuring()) {
                            const bool use_overlay = defer_swa || (active_rows > 1);
                            if (!use_overlay) {
                                kernels_mg::swa_ring_write_one(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    win, arch.kv_heads, arch.head_dim, c.stream);
                            }
                            kernels::attn::GqaDecode gd{};
                            gd.q = q_buf.data;
                            gd.gate = gate_ptr;
                            gd.gate_head_stride = arch.head_dim;
                            gd.gate_row_stride = gate_row_stride;
                            gd.m = active_rows;
                            gd.format = kv::Format::bf16;
                            gd.k_cache = k_ring_slot;
                            gd.v_cache = v_ring_slot;
                            gd.k_win = use_overlay ? k_buf.data : nullptr;
                            gd.v_win = use_overlay ? v_buf.data : nullptr;
                            gd.pos0 = pos0;
                            gd.pos_dev = pos_dev;
                            gd.max_ctx_tokens = win + active_rows - 1;
                            gd.scale = attn_scale;
                            gd.scratch = ws.data;
                            gd.scratch_bytes = ws.bytes;
                            gd.out = attn_out.data;
                            gd.tree_attn_mask = tree_mask_dev;
                            gd.shape = gqa_shape;
                            gd.sms = cfg_.facts.sms;
                            gd.window = win;
                            (void)kernels::attn::gqa_decode(gd, c.stream);
                            if (defer_swa) {
                                stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                            } else if (use_overlay) {
                                kernels_mg::swa_ring_commit_range(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    active_rows, nullptr, win, arch.kv_heads, arch.head_dim,
                                    c.stream);
                            }
                        }
                    } else {
                        const int max_tail =
                            (pos_dev != nullptr) ? (win - 1) : std::min(pos0, win - 1);
                        const int stage_rows = max_tail + active_rows;
                        auto k_stage = c.alloc<__nv_bfloat16>(stage_rows, kv_dim);
                        auto v_stage = c.alloc<__nv_bfloat16>(stage_rows, kv_dim);
                        if (!c.is_measuring()) {
                            int64_t* const staged_pos =
                                (pos_dev != nullptr) ? st.dev_swa_staged_pos : nullptr;
                            kernels_mg::swa_ring_stage_tail_and_new(
                                k_ring_slot, v_ring_slot, k_buf.data, v_buf.data, k_stage.data,
                                v_stage.data, pos0, pos_dev, staged_pos, active_rows, win,
                                arch.kv_heads, arch.head_dim, c.stream);
                            kernels::attn::GqaPrefill gp{};
                            gp.q = q_buf.data;
                            gp.gate = gate_ptr;
                            gp.gate_head_stride = arch.head_dim;
                            gp.gate_row_stride = gate_row_stride;
                            gp.format = kv::Format::bf16;
                            gp.k_cache = k_stage.data;
                            gp.v_cache = v_stage.data;
                            gp.tokens = active_rows;
                            gp.pos0 = (pos_dev != nullptr) ? 0 : max_tail;
                            gp.pos_dev = staged_pos;
                            gp.kv_len = stage_rows;
                            gp.scale = attn_scale;
                            gp.out = attn_out.data;
                            gp.shape = gqa_shape;
                            gp.cc = cc;
                            gp.window = win;
                            kernels::attn::gqa_prefill(gp, c.stream);
                            if (defer_swa) {
                                stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                            } else {
                                kernels_mg::swa_ring_commit_range(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    active_rows, nullptr, win, arch.kv_heads, arch.head_dim,
                                    c.stream);
                            }
                        }
                    }
                }
            } else {
                const auto fi = static_cast<std::size_t>(blk.full_idx);
                void* const k_sink_slot =
                    st.kv_k_sink[fi] != nullptr
                        ? static_cast<std::byte*>(st.kv_k_sink[fi]) +
                              static_cast<int64_t>(slot_id) * st.sink_slot_stride
                        : nullptr;
                void* const v_sink_slot =
                    st.kv_v_sink[fi] != nullptr
                        ? static_cast<std::byte*>(st.kv_v_sink[fi]) +
                              static_cast<int64_t>(slot_id) * st.sink_slot_stride
                        : nullptr;
                void* const k_win_slot =
                    st.kv_k_win[fi] != nullptr
                        ? static_cast<std::byte*>(st.kv_k_win[fi]) +
                              static_cast<int64_t>(slot_id) * st.win_slot_stride
                        : nullptr;
                void* const v_win_slot =
                    st.kv_v_win[fi] != nullptr
                        ? static_cast<std::byte*>(st.kv_v_win[fi]) +
                              static_cast<int64_t>(slot_id) * st.win_slot_stride
                        : nullptr;

                if (is_batched) {
                    const std::size_t ws_b =
                        kernels::attn::gqa_decode_paged_scratch_bytes(active_rows, gqa_shape);
                    auto ws = c.alloc_ws(ws_b);
                    if (!c.is_measuring()) {
                        void* const seal_stash =
                            kv::is_sealed(st.kv_fmt) ? st.seal_kv_stash[fi] : nullptr;
                        if (!direct_full_kv) {
                            kernels::attn::GqaPackKvSlots pk{};
                            pk.format = st.kv_fmt;
                            pk.k = k_buf.data;
                            pk.v = v_buf.data;
                            pk.slots_dev = slots_dev;
                            pk.bucket_slots = bucket_slots;
                            pk.max_rows = active_rows;
                            pk.block_tables = block_table;
                            pk.max_pages_per_slot = max_pages;
                            pk.k_cache = st.kv_k[fi];
                            pk.v_cache = st.kv_v[fi];
                            pk.aux_cache = st.kv_aux[fi];
                            pk.k_page_stride_bytes = st.kv_k_page_stride;
                            pk.v_page_stride_bytes = st.kv_v_page_stride;
                            pk.aux_page_stride_bytes = st.kv_aux_page_stride;
                            pk.k_sink_base = st.kv_k_sink[fi];
                            pk.v_sink_base = st.kv_v_sink[fi];
                            pk.sink_slot_stride_bytes = st.sink_slot_stride;
                            pk.k_win_base = st.kv_k_win[fi];
                            pk.v_win_base = st.kv_v_win[fi];
                            pk.win_slot_stride_bytes = st.win_slot_stride;
                            pk.seal_kv_stash = seal_stash;
                            pk.shape = gqa_shape;
                            kernels::attn::gqa_pack_kv_slots(pk, c.stream);
                        }

                        kernels::attn::GqaDecodePaged dp{};
                        dp.q = q_buf.data;
                        dp.gate = gate_ptr;
                        dp.gate_head_stride = arch.head_dim;
                        dp.gate_row_stride = gate_row_stride;
                        dp.format = st.kv_fmt;
                        dp.k_cache = st.kv_k[fi];
                        dp.v_cache = st.kv_v[fi];
                        dp.aux_cache = st.kv_aux[fi];
                        dp.k_page_stride_bytes = st.kv_k_page_stride;
                        dp.v_page_stride_bytes = st.kv_v_page_stride;
                        dp.aux_page_stride_bytes = st.kv_aux_page_stride;
                        dp.k_sink_base = st.kv_k_sink[fi];
                        dp.v_sink_base = st.kv_v_sink[fi];
                        dp.sink_slot_stride_bytes = st.sink_slot_stride;
                        dp.k_win_base = st.kv_k_win[fi];
                        dp.v_win_base = st.kv_v_win[fi];
                        dp.win_slot_stride_bytes = st.win_slot_stride;
                        dp.seal_kv_stash = seal_stash;
                        dp.block_tables = block_table;
                        dp.max_pages_per_slot = max_pages;
                        dp.slots_dev = slots_dev;
                        dp.slot_trees = tree_spec_dev;
                        dp.bucket_slots = bucket_slots;
                        dp.max_rows = active_rows;
                        dp.scale = attn_scale;
                        dp.scratch = ws.data;
                        dp.scratch_bytes = ws.bytes;
                        dp.out = attn_out.data;
                        dp.shape = gqa_shape;
                        dp.sms = cfg_.facts.sms;
                        (void)kernels::attn::gqa_decode_paged(dp, c.stream);
                    }
                } else {
                    const bool use_prefill_kernel =
                        is_prefill || active_rows > kernels::attn::k_gqa_max_m;
                    const int est_kv_len =
                        pos_dev != nullptr ? st.max_ctx : (pos0 + active_rows);
                    const std::size_t ws_b =
                        use_prefill_kernel
                            ? kernels::attn::gqa_prefill_scratch_bytes(
                                  st.kv_fmt,
                                  std::min(est_kv_len, kernels::attn::k_gqa_prefill_unpack_max_kv),
                                  gqa_shape)
                            : kernels::attn::gqa_decode_scratch_bytes(active_rows, gqa_shape);
                    auto ws = ws_b > 0 ? c.alloc_ws(ws_b) : nn::Workspace{};
                    if (!c.is_measuring()) {
                        if (!direct_full_kv) {
                            pack_full_kv(fi, k_buf.data, v_buf.data, active_rows, k_sink_slot,
                                         v_sink_slot, k_win_slot, v_win_slot,
                                         block_table != nullptr && is_prefill);
                        }

                        if (use_prefill_kernel) {
                            kernels::attn::GqaPrefill gp{};
                            gp.q = q_buf.data;
                            gp.gate = gate_ptr;
                            gp.gate_head_stride = arch.head_dim;
                            gp.gate_row_stride = gate_row_stride;
                            gp.format = st.kv_fmt;
                            gp.k_cache = st.kv_k[fi];
                            gp.v_cache = st.kv_v[fi];
                            gp.aux_cache = st.kv_aux[fi];
                            gp.k_sink = k_sink_slot;
                            gp.v_sink = v_sink_slot;
                            gp.k_win = k_win_slot;
                            gp.v_win = v_win_slot;
                            gp.tokens = active_rows;
                            gp.pos0 = pos0;
                            gp.pos_dev = pos_dev;
                            gp.kv_len = pos_dev != nullptr
                                            ? (st.mapped_ctx > 0 ? st.mapped_ctx : (pos0 + active_rows))
                                            : (pos0 + active_rows);
                            gp.scale = attn_scale;
                            gp.out = attn_out.data;
                            gp.shape = gqa_shape;
                            gp.scratch = ws.data;
                            gp.scratch_bytes = ws.bytes;
                            gp.block_table = block_table;
                            gp.max_pages = max_pages;
                            gp.k_page_stride_bytes = st.kv_k_page_stride;
                            gp.v_page_stride_bytes = st.kv_v_page_stride;
                            gp.aux_page_stride_bytes = st.kv_aux_page_stride;
                            gp.cc = cc;
                            kernels::attn::gqa_prefill(gp, c.stream);
                        } else {
                            kernels::attn::GqaDecode gd{};
                            gd.q = q_buf.data;
                            gd.gate = gate_ptr;
                            gd.gate_head_stride = arch.head_dim;
                            gd.gate_row_stride = gate_row_stride;
                            gd.m = active_rows;
                            gd.format = st.kv_fmt;
                            gd.k_cache = st.kv_k[fi];
                            gd.v_cache = st.kv_v[fi];
                            gd.aux_cache = st.kv_aux[fi];
                            gd.k_sink = k_sink_slot;
                            gd.v_sink = v_sink_slot;
                            gd.k_win = k_win_slot;
                            gd.v_win = v_win_slot;
                            gd.pos0 = pos0;
                            gd.pos_dev = pos_dev;
                            gd.max_ctx_tokens = st.max_ctx;
                            gd.scale = attn_scale;
                            gd.scratch = ws.data;
                            gd.scratch_bytes = ws.bytes;
                            gd.out = attn_out.data;
                            gd.tree_attn_mask = tree_mask_dev;
                            gd.block_table = block_table;
                            gd.max_pages = max_pages;
                            gd.shape = gqa_shape;
                            gd.sms = cfg_.facts.sms;
                            (void)kernels::attn::gqa_decode(gd, c.stream);
                        }
                    }
                }
            }

            if (can_crop_last) {
                auto attn_last = c.alloc<__nv_bfloat16>(1, q_dim);
                auto h_last = c.alloc<__nv_bfloat16>(1, hidden);
                if (!c.is_measuring()) {
                    hybrid_ops::select_row_bf16(attn_out.data, active_rows - 1, q_dim,
                                                attn_last.data, c.stream);
                    hybrid_ops::select_row_bf16(h.data, active_rows - 1, hidden, h_last.data,
                                                c.stream);
                    CUDA_CHECK(cudaMemcpyAsync(h.data, h_last.data,
                                               static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
                active_rows = 1;
                cropped_last = true;
                nn::Tensor<__nv_bfloat16> sub_v{sub_out.data, 1, hidden};
                make_step_linear(blk.o_proj, 1).forward(c, attn_last, sub_v);
            } else {
                nn::Tensor<__nv_bfloat16> sub_v{sub_out.data, active_rows, hidden};
                make_step_linear(blk.o_proj, active_rows).forward(c, attn_out, sub_v);
            }
        }

        nn::Tensor<__nv_bfloat16> h_act{h.data, active_rows, hidden};
        nn::Tensor<__nv_bfloat16> xn_act{x_norm.data, active_rows, hidden};
        nn::Tensor<__nv_bfloat16> sub_act{sub_out.data, active_rows, hidden};
        nn::Mlp mlp_run = blk.mlp;
        apply_nvfp4_step_mode(mlp_run.fc1.w, active_rows, mlp_run.chunk_rows);
        apply_nvfp4_step_mode(mlp_run.up.w, active_rows, mlp_run.chunk_rows);
        apply_nvfp4_step_mode(mlp_run.fc2.w, active_rows, mlp_run.chunk_rows);

        if (use_fused_sandwich) {
            if (!c.is_measuring()) {
                kernels_mg::post_norm_add_pre_norm_bf16(
                    sub_act.data, h_act.data, xn_act.data, blk.post_attn_norm, arch.post_norm_eps,
                    blk.ffn_norm, arch.rms_norm_eps, active_rows, hidden, c.stream);
            }
            mlp_run.forward(c, xn_act, sub_act);
            if (!c.is_measuring()) {
                const float* const next_w =
                    is_last_layer ? weights_->output_norm
                                  : weights_->blocks[static_cast<std::size_t>(l + 1)].attn_norm;
                __nv_bfloat16* const next_dst =
                    (is_last_layer && y_final_out != nullptr) ? y_final_out : xn_act.data;
                kernels_mg::post_norm_add_pre_norm_bf16(
                    sub_act.data, h_act.data, next_dst, blk.post_ffn_norm, arch.post_norm_eps,
                    next_w, arch.rms_norm_eps, active_rows, hidden, c.stream);
            }
        } else {
            nn::RmsNorm<__nv_bfloat16, float>{blk.post_attn_norm, arch.post_norm_eps}.forward(
                c, sub_act, sub_act);
            if (!c.is_measuring()) {
                const edit::Visit attn_edit = edit_plan_.attn_at(l);
                if (attn_edit.is_active()) {
                    kernels_mg::apply_edit_bf16(sub_act.data, active_rows, hidden, attn_edit,
                                                c.stream);
                }
            }
            nn::add_inplace(c, h_act, sub_act);

            nn::RmsNorm<__nv_bfloat16, float>{blk.ffn_norm, arch.rms_norm_eps}.forward(
                c, h_act, xn_act);
            mlp_run.forward(c, xn_act, sub_act);
            nn::RmsNorm<__nv_bfloat16, float>{blk.post_ffn_norm, arch.post_norm_eps}.forward(
                c, sub_act, sub_act);
            if (!c.is_measuring()) {
                const edit::Visit mlp_edit = edit_plan_.mlp_at(l);
                if (mlp_edit.is_active()) {
                    kernels_mg::apply_edit_bf16(sub_act.data, active_rows, hidden, mlp_edit,
                                                c.stream);
                }
            }
            nn::add_inplace(c, h_act, sub_act);
        }

        if (!c.is_measuring() && taps_out != nullptr &&
            static_cast<std::size_t>(l) < tap_slot_.size() &&
            tap_slot_[static_cast<std::size_t>(l)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(l)];
            hybrid_ops::copy_strided_bf16(
                h_act.data, hidden, taps_out + static_cast<std::size_t>(slot) * hidden,
                num_taps_ * hidden, active_rows, hidden, c.stream);
        }
    }

    if (!c.is_measuring() && kv::is_sealed(st.kv_fmt) && !is_prefill && !is_batched &&
        st.num_full > 0 && !defer_swa && (key.flags & k_step_tree_verify) == 0 &&
        pos_dev != nullptr) {
        kernels::attn::GqaSealStep seal{};
        seal.format = st.kv_fmt;
        seal.pos = pos_dev;
        seal.m = rows;
        seal.layers = st.num_full;
        std::copy_n(st.kv_k, st.num_full, seal.k_cache);
        std::copy_n(st.kv_v, st.num_full, seal.v_cache);
        std::copy_n(st.kv_aux, st.num_full, seal.aux_cache);
        for (int f = 0; f < st.num_full; ++f) {
            seal.k_win[f] = static_cast<const std::byte*>(st.kv_k_win[f]) +
                            static_cast<int64_t>(slot_id) * st.win_slot_stride;
            seal.v_win[f] = static_cast<const std::byte*>(st.kv_v_win[f]) +
                            static_cast<int64_t>(slot_id) * st.win_slot_stride;
        }
        seal.block_table = block_table;
        seal.max_pages = max_pages;
        seal.shape = gqa_shape;
        kernels::attn::gqa_seal_step(seal, c.stream);
    }

    const int out_rows = (key.head_kind == StepHeadKind::prefill_last) ? 1 : active_rows;
    const bool sandwich_last_tail = use_fused_sandwich && arch.num_layers > 0 &&
                                    key.head_kind == StepHeadKind::prefill_last && !cropped_last &&
                                    active_rows > 1;
    nn::Tensor<__nv_bfloat16> y_final =
        (y_final_out != nullptr)
            ? nn::Tensor<__nv_bfloat16>{y_final_out, out_rows, hidden}
            : (use_fused_sandwich && arch.num_layers > 0
                   ? nn::Tensor<__nv_bfloat16>{
                         x_norm.data + (sandwich_last_tail
                                            ? static_cast<std::size_t>(active_rows - 1) *
                                                  static_cast<std::size_t>(hidden)
                                            : std::size_t{0}),
                         out_rows, hidden}
                   : c.alloc<__nv_bfloat16>(out_rows, hidden));
    if (!(use_fused_sandwich && arch.num_layers > 0)) {
        if (key.head_kind == StepHeadKind::prefill_last && !cropped_last && active_rows > 1) {
            auto h_last = c.alloc<__nv_bfloat16>(1, hidden);
            if (!c.is_measuring()) {
                hybrid_ops::select_row_bf16(h.data, active_rows - 1, hidden, h_last.data, c.stream);
            }
            nn::RmsNorm<__nv_bfloat16, float>{weights_->output_norm, arch.rms_norm_eps}.forward(
                c, h_last, y_final);
        } else {
            nn::Tensor<const __nv_bfloat16> h_in{h.data, out_rows, hidden};
            nn::RmsNorm<__nv_bfloat16, float>{weights_->output_norm, arch.rms_norm_eps}.forward(
                c, h_in, y_final);
        }
    }

    if (key.head_kind == StepHeadKind::none) return;

    if (key.head_kind == StepHeadKind::pruned_argmax) {
        if (!c.is_measuring()) {
            for (int r0 = 0; r0 < out_rows; r0 += kernels::head::pruned::k_max_rows) {
                const int cur = std::min(kernels::head::pruned::k_max_rows, out_rows - r0);
                kernels::head::pruned::argmax(
                    y_final.data +
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                    cur, st.pruned_unembed.weights, st.pruned_unembed.index, st.dev_argmax + r0,
                    st.pruned_unembed.ws, c.stream, nullptr, 0.0f);
            }
        }
        return;
    }

    if (key.head_kind == StepHeadKind::pruned_topk) {
        if (!c.is_measuring()) {
            for (int r0 = 0; r0 < out_rows; r0 += kernels::head::pruned::k_max_rows) {
                const int cur = std::min(kernels::head::pruned::k_max_rows, out_rows - r0);
                const std::size_t tk_off =
                    static_cast<std::size_t>(r0) * static_cast<std::size_t>(k_graph_top_k);
                kernels::head::pruned::topk(
                    y_final.data +
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                    cur, k_graph_top_k, st.pruned_unembed.weights, st.pruned_unembed.index,
                    st.dev_topk_ids + tk_off, st.dev_topk_vals + tk_off, st.pruned_unembed.ws,
                    c.stream, nullptr, false);
            }
            kernels::head::apply_logit_softcap(
                st.dev_topk_vals,
                static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(k_graph_top_k),
                arch.output_multiplier, arch.final_logit_softcapping, c.stream);
        }
        return;
    }

    nn::Tensor<float> lout{logits_out, out_rows, arch.vocab_size};
    nn::LmHead{weights_->lm_head, &facts(), &paths()}.forward(c, y_final, lout);
    if (!c.is_measuring()) {
        kernels::head::apply_logit_softcap(lout.data, lout.numel(), arch.output_multiplier,
                                           arch.final_logit_softcapping, c.stream);
    }
}

void Runtime::measure_and_alloc_decode_scratch() {
    std::size_t peak = 4096;
    const int max_r = std::clamp(
        std::max({k_max_decode_m, state_->max_slots, state_->batch_logits_rows}), k_max_decode_m,
        k_max_step_rows);
    const std::array<int, 8> probe_rows{1, 8, 12, k_max_decode_m, 32, 64, max_r, k_max_step_rows};
    const int64_t dummy_pos = 0;
    const kernels::SlotInput* const measure_slots = state_->batch_sampler.slot_inputs_dev();
    for (int r : probe_rows) {
        for (bool paged : {false, true}) {
            if (paged && (measure_slots == nullptr || r > state_->batch_logits_rows)) {
                continue;
            }
            StepGraphKey key{};
            key.bucket_rows = static_cast<uint8_t>(r);
            key.bucket_slots = static_cast<uint8_t>(std::min(r, state_->max_slots));
            key.head_kind = (!paged && r > k_max_decode_m) ? StepHeadKind::pruned_argmax
                                                           : StepHeadKind::dense_logits;
            key.step_kind = paged ? StepKind::batch_decode
                                  : (r > 1 ? StepKind::wide_verify : StepKind::linear_decode);
            nn::Ctx m = nn::Ctx::measure();
            forward_step(m, key, r, 0, paged ? nullptr : &dummy_pos, nullptr, nullptr,
                         paged ? measure_slots : nullptr,
                         static_cast<int>(key.bucket_slots), false, false, nullptr, 0,
                         state_->dev_logits, state_->dev_y_final, 0);
            peak = std::max(peak, m.total_bytes());
        }
    }
    const int chunk_sz = prefill_chunk_cap(true);
    peak = std::max(peak, measure_prefill_scratch_bytes(chunk_sz));
    if (state_->decode_scratch.capacity_bytes() < peak) {
        invalidate_step_graphs();
        state_->decode_scratch = cuda::Arena{};
        state_->decode_scratch = cuda::Arena(peak);
    }
}

std::size_t Runtime::measure_prefill_scratch_bytes(int target) const {
    const int t = std::max(target, 64);
    StepGraphKey key{};
    key.head_kind = StepHeadKind::prefill_last;
    std::size_t need = 4096;
    const std::array<int, 9> probe_lens{t,
                                        std::min(t, 256),
                                        std::min(t, 128),
                                        std::min(t, 127),
                                        std::min(t, 64),
                                        std::min(t, 33),
                                        std::min(t, 17),
                                        16,
                                        1};
    for (int p : probe_lens) {
        const int probe_pos0 = weights_->arch.sliding_window_tokens;
        nn::Ctx m = nn::Ctx::measure();
        forward_step(m, key, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true, false,
                     nullptr, 0, state_->dev_logits, nullptr, 0);
        need = std::max(need, m.total_bytes());
    }
    return need;
}

void Runtime::ensure_prefill_scratch(int chunk_tokens) {
    if (chunk_tokens <= state_->prefill_chunk_cap && state_->decode_scratch.data() != nullptr &&
        state_->prefill_io_arena.data() != nullptr) {
        return;
    }
    const int target = std::max(chunk_tokens, 64);
    const std::size_t need = measure_prefill_scratch_bytes(target);
    if (state_->decode_scratch.capacity_bytes() < need) {
        invalidate_step_graphs();
        state_->decode_scratch = cuda::Arena{};
        state_->decode_scratch = cuda::Arena(need);
    }
    const PrefillIoLayout io = layout_prefill_io(target, model_.hidden);
    if (state_->prefill_io_arena.capacity_bytes() < io.total_bytes) {
        state_->prefill_io_arena = cuda::Arena{};
        state_->prefill_io_arena = cuda::Arena(io.total_bytes);
    }
    auto* base = static_cast<std::byte*>(state_->prefill_io_arena.data());
    state_->prefill_tok_dev = reinterpret_cast<int32_t*>(base + io.tok_off);
    state_->prefill_emb_dev = reinterpret_cast<__nv_bfloat16*>(base + io.emb_off);
    state_->prefill_chunk_cap = target;
}

void Runtime::run_or_replay_step(const StepGraphKey& key,
                                 const std::function<void(nn::Ctx&)>& emit) {
    record_perf_gates();
    Stream s = stream_.get();
    const bool is_spec_metric = (key.step_kind == StepKind::wide_verify);
    auto& metric = is_spec_metric ? perf::state().spec_graph : perf::state().decode_graph;
    if (!graphs_enabled_) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        metric.record_off("graphs_disabled", false);
        return;
    }
    const auto res = model::capture_or_replay(step_graphs_, key, s, [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
    });
    if (res.status == model::GraphReplay::fallback) {
        const char* const reason =
            res.error ? res.error : "muse_glimmer: step graph capture failed";
        perf::state().note("decode_graph_fallback", reason);
        model::record_graph_result(metric, res, reason);
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        emit(c);
        return;
    }
    if (res.status == model::GraphReplay::captured) ++step_graph_captures_;
    model::record_graph_result(metric, res);
}

void Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_step_rows, "muse_glimmer::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "muse_glimmer::set_inputs: position exceeds max_ctx");
    StepInDev& in = *state_->step_io.in_host();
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

const float* Runtime::run_step(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "muse_glimmer::run_step: invalid width");
    Stream s = stream_.get();
    record_perf_gates();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(state_->cur_pos + m);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(state_->last_set_tokens.data(), static_cast<std::size_t>(m)),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, model_.hidden});
    }
    stage_step_in(s);

    const int32_t* const bt = slot0_block_table_of(*state_);
    StepGraphKey key{};
    key.bucket_rows = static_cast<uint8_t>(m);
    key.bucket_slots = 1;
    key.head_kind = StepHeadKind::dense_logits;
    key.step_kind = (m > 1) ? StepKind::wide_verify : StepKind::linear_decode;
    key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                (m > 1 ? static_cast<uint16_t>(k_step_swa_staged) : uint16_t{0});
    key.kv_generation = state_->kv_generation;
    key.edit_plan_hash = edit_plan_.hash;

    run_or_replay_step(key, [&](nn::Ctx& c) {
        forward_step(c, key, m, state_->cur_pos, state_->step_in_dev->pos,
                     state_->step_in_dev->tokens,
                     weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                     false, false, bt, bt != nullptr ? state_->max_pages_per_slot : 0,
                     state_->dev_logits, state_->dev_y_final, 0);
    });
    return state_->dev_logits;
}

const float* Runtime::run_step_eager(int m) {
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } guard{graphs_enabled_, prev};
    return run_step(m);
}

void Runtime::run_greedy_step1() {
    Stream s = stream_.get();
    record_perf_gates();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(state_->cur_pos + 1);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
        emb.forward_host(c, std::span<const int32_t>(state_->last_set_tokens.data(), 1),
                         nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, 1, model_.hidden});
    }
    stage_step_in(s);

    const int32_t* const bt = slot0_block_table_of(*state_);
    const bool fast_greedy = state_->pruned_unembed.ready;
    StepGraphKey key{};
    key.bucket_rows = 1;
    key.bucket_slots = 1;
    key.head_kind = fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
    key.step_kind = StepKind::linear_decode;
    key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0});
    key.kv_generation = state_->kv_generation;
    key.edit_plan_hash = edit_plan_.hash;

    run_or_replay_step(key, [&](nn::Ctx& c) {
        forward_step(c, key, 1, state_->cur_pos, state_->step_in_dev->pos,
                     state_->step_in_dev->tokens,
                     weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                     false, false, bt, bt != nullptr ? state_->max_pages_per_slot : 0,
                     state_->dev_logits, state_->dev_y_final, 0);
    });
    if (!fast_greedy) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Sampler sampler{};
        const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        sampler.argmax(c, {state_->dev_logits, 1, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
    }
}

const float* Runtime::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->cur_pos = position + 1;
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
    return logits;
}

PrefillResult Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "muse_glimmer::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= state_->max_ctx,
                 "muse_glimmer::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    record_perf_gates();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(req.start_pos + n_tok);

    const int32_t* bt = nullptr;
    int max_pages = 0;
    if (!req.page_ids.empty()) {
        set_slot_pages(slot_id, req.page_ids);
        bt = state_->dev_block_tables +
             static_cast<int64_t>(slot_id) * state_->max_pages_per_slot;
        max_pages = state_->max_pages_per_slot;
    } else if (slot_id == 0) {
        bt = slot0_block_table_of(*state_);
        max_pages = bt != nullptr ? state_->max_pages_per_slot : 0;
    }

    std::vector<EncodedVisionImage> enc_imgs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "muse_glimmer::prefill: image supplied but vision encoder is not loaded");
        VisionVramReclaimContext vis_ctx{};
        vis_ctx.stream = s;
        vis_ctx.reservoir = &state_->kv_reservoir;
        vis_ctx.release_prefill_scratch = [&]() {
            state_->prefill_io_arena = cuda::Arena{};
            state_->prefill_tok_dev = nullptr;
            state_->prefill_emb_dev = nullptr;
            state_->prefill_chunk_cap = 0;
            state_->prefill_taps_arena = cuda::Arena{};
            state_->dev_prefill_taps = nullptr;
            state_->dev_prefill_taps_cap_rows = 0;
        };
        VisionVramGuard vis_guard =
            VisionVramGuard::acquire(vis_ctx, vision_encode_scratch_bytes(req.images));
        enc_imgs.reserve(req.images.size());
        for (const PromptImage& img : req.images) {
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "muse_glimmer::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px));
        }
    }

    const int chunk_sz = prefill_chunk_cap();
    ensure_prefill_scratch(std::min(n_tok, chunk_sz));

    const bool want_taps = req.record_taps && drafter != nullptr && num_taps_ > 0;
    const int total_prompt = req.total_seq_tokens > 0 ? req.total_seq_tokens : (req.start_pos + n_tok);
    const int swa_win = weights_->arch.sliding_window_tokens;
    const int tail_begin = std::max(0, total_prompt - swa_win);
    if (want_taps) {
        ensure_prefill_taps_cap(std::min(n_tok, chunk_sz));
    }

    float* const slot_logits =
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;

    for (int off = 0; off < n_tok; off += chunk_sz) {
        if (req.cancel.is_requested()) {
            out.cancelled = true;
            return out;
        }
        const int len = std::min(chunk_sz, n_tok - off);
        const int c0 = req.start_pos + off;
        const int c1 = c0 + len;
        const bool is_last_chunk = (off + len >= n_tok);
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(len));

        bool chunk_has_image = false;
        for (std::size_t ii = 0; ii < req.images.size(); ++ii) {
            const int img_begin = req.images[ii].token_pos;
            const int img_end = img_begin + enc_imgs[ii].total_tokens;
            if (std::max(c0, img_begin) < std::min(c1, img_end)) {
                chunk_has_image = true;
                break;
            }
        }

        const __nv_bfloat16* emb_override = nullptr;
        bool emb_already_normed = false;
        if (chunk_has_image) {
            nn::Ctx ec = nn::Ctx::over(state_->decode_scratch.data(),
                                       state_->decode_scratch.capacity_bytes(), s);
            nn::Tensor<__nv_bfloat16> dst_emb{state_->prefill_emb_dev, len, model_.hidden};
            nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
            if (weights_->embed_on_host) {
                emb.forward_host(ec, chunk_toks, dst_emb);
            } else {
                upload_i32_pinned(state_->prefill_tok_dev, chunk_toks, s);
                emb.forward(ec, state_->prefill_tok_dev, len, dst_emb);
            }
            nn::RmsNorm<__nv_bfloat16, float>{nullptr, weights_->arch.rms_norm_eps}.forward(
                ec, dst_emb, dst_emb);
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            for (std::size_t ii = 0; ii < req.images.size(); ++ii) {
                const int img_begin = req.images[ii].token_pos;
                const int img_end = img_begin + enc_imgs[ii].total_tokens;
                const int ov_begin = std::max(c0, img_begin);
                const int ov_end = std::min(c1, img_end);
                if (ov_begin < ov_end) {
                    const std::size_t copy_rows = static_cast<std::size_t>(ov_end - ov_begin);
                    const std::size_t src_row = static_cast<std::size_t>(ov_begin - img_begin);
                    const std::size_t dst_row = static_cast<std::size_t>(ov_begin - c0);
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(static_cast<void*>(state_->prefill_emb_dev)) +
                            dst_row * row_bytes,
                        static_cast<const std::byte*>(enc_imgs[ii].embeddings.data()) +
                            src_row * row_bytes,
                        copy_rows * row_bytes, cudaMemcpyDeviceToDevice, s));
                }
            }
            emb_override = state_->prefill_emb_dev;
            emb_already_normed = true;
        } else if (weights_->embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(state_->decode_scratch.data(),
                                       state_->decode_scratch.capacity_bytes(), s);
            nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
            emb.forward_host(ec, chunk_toks,
                             nn::Tensor<__nv_bfloat16>{state_->prefill_emb_dev, len, model_.hidden});
            emb_override = state_->prefill_emb_dev;
        } else {
            upload_i32_pinned(state_->prefill_tok_dev, chunk_toks, s);
        }

        const bool chunk_needs_taps = want_taps && (c1 > tail_begin);
        StepGraphKey key{};
        key.head_kind = (is_last_chunk && req.wants_logits) ? StepHeadKind::prefill_last
                                                            : StepHeadKind::none;
        key.kv_generation = state_->kv_generation;
        key.edit_plan_hash = edit_plan_.hash;

        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        forward_step(c, key, len, c0, nullptr, state_->prefill_tok_dev, emb_override, nullptr, 1,
                     true, false, bt, max_pages, slot_logits, nullptr, slot_id,
                     chunk_needs_taps ? state_->dev_prefill_taps : nullptr, nullptr,
                     emb_already_normed);

        if (want_taps && drafter != nullptr) {
            const bool use_slot_api = (slot_id > 0 || state_->batch_pool_initialized);
            auto feed_drafter = [&](std::span<const int32_t> toks, const uint16_t* taps_ptr,
                                    int start_p) {
                if (use_slot_api) {
                    drafter->observe_slot(slot_id, start_p, toks, taps_ptr, s);
                } else {
                    drafter->note_prompt(toks, taps_ptr, start_p, s);
                }
            };
            if (c1 <= tail_begin) {
                feed_drafter(chunk_toks, nullptr, c0);
            } else if (c0 < tail_begin) {
                const int skip = tail_begin - c0;
                const int keep = len - skip;
                if (skip > 0) {
                    feed_drafter(chunk_toks.subspan(0, static_cast<std::size_t>(skip)), nullptr,
                                 c0);
                }
                const uint16_t* const sliced_taps =
                    reinterpret_cast<const uint16_t*>(state_->dev_prefill_taps) +
                    static_cast<std::size_t>(skip) * static_cast<std::size_t>(num_taps_) *
                        static_cast<std::size_t>(model_.hidden);
                feed_drafter(chunk_toks.subspan(static_cast<std::size_t>(skip),
                                                static_cast<std::size_t>(keep)),
                             sliced_taps, tail_begin);
            } else {
                feed_drafter(chunk_toks,
                             reinterpret_cast<const uint16_t*>(state_->dev_prefill_taps), c0);
            }
        }
    }

    state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + n_tok;
    if (slot_id == 0) state_->cur_pos = req.start_pos + n_tok;

    out.last_logits_dev = req.wants_logits ? slot_logits : nullptr;
    out.processed_tokens = n_tok;
    return out;
}

void Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    if (out_host.empty()) return;
    SEPPIA_CHECK(logits_dev != nullptr, "muse_glimmer::copy_logits_to_host: null logits_dev");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

void Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                std::span<const int> verify_row_buckets,
                                std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;
    constexpr std::size_t k_min_free = std::size_t{256} << 20;
    const std::size_t stop_floor = std::max(vram_floor_bytes, k_min_free);
    auto has_headroom = [&]() -> bool {
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return free_b >= stop_floor;
    };

    const bool has_pruned = state_->pruned_unembed.ready;
    const StepHeadKind def_head = has_pruned ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
    const bool rec_taps = (drafter_ != nullptr && num_taps_ > 0 && state_->dev_taps != nullptr);
    const Stream s = stream_.get();
    const uint16_t edit_flag =
        edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0};

    auto warm = [&](int rows, int slots, StepHeadKind hk, bool defer, bool tree) -> bool {
        const uint8_t br = pick_step_row_bucket(rows);
        const int bs = std::min<int>(br, models::pick_slot_bucket(slots, state_->max_slots));
        if (static_cast<int>(br) > state_->batch_logits_rows || bs <= 0) return true;
        if (step_graphs_.entries.size() >= k_step_graph_cache_cap) return false;
        StepGraphKey key{};
        key.bucket_rows = br;
        key.bucket_slots = static_cast<uint8_t>(bs);
        key.head_kind = hk;
        key.step_kind = StepKind::batch_decode;
        key.flags = static_cast<uint16_t>(k_step_paged_kv) | edit_flag |
                    (defer ? static_cast<uint16_t>(k_step_defer_swa) : uint16_t{0}) |
                    (rec_taps ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0}) |
                    (tree ? static_cast<uint16_t>(k_step_batch_tree) : uint16_t{0});
        key.kv_generation = state_->kv_generation;
        key.edit_plan_hash = edit_plan_.hash;
        if (step_graphs_.contains(key)) return true;
        if (!has_headroom()) return false;
        const kernels::TreeSpec* const trees_dev = tree ? state_->dev_batch_slot_trees : nullptr;
        (void)model::capture_only(step_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), s);
            forward_step(c, key, static_cast<int>(br), 0, nullptr, state_->dev_batch_tokens,
                         weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                         state_->batch_sampler.slot_inputs_dev(), bs, false, defer,
                         state_->dev_block_tables, state_->max_pages_per_slot,
                         state_->dev_batch_logits, state_->dev_y_final, 0,
                         rec_taps ? state_->dev_taps : nullptr, trees_dev);
        });
        return true;
    };

    for (int sb : slot_buckets) {
        if (sb <= 0 || sb > state_->max_slots) continue;
        if (!warm(sb, sb, def_head, false, false)) return;
        if (has_pruned && !warm(sb, sb, StepHeadKind::pruned_topk, false, false)) return;
    }
    if (drafter_ != nullptr && batch_spec().supports_batch_trees) {
        for (int sb : slot_buckets) {
            if (sb < 2 || sb > kernels::k_max_batch_tree_slots || sb > state_->max_slots) continue;
            for (int r : verify_row_buckets) {
                if (r >= sb * 4 && r <= sb * 8 && r <= state_->batch_logits_rows) {
                    if (!warm(r, sb, def_head, true, true)) return;
                }
            }
        }
    }

    auto warm_solo = [&](int rows, StepHeadKind hk, StepKind sk, bool defer, bool tree,
                         bool taps_flag) -> bool {
        if (rows <= 0 || rows > k_max_step_rows) return true;
        if (step_graphs_.entries.size() >= k_step_graph_cache_cap) return false;
        StepGraphKey key{};
        key.bucket_rows = static_cast<uint8_t>(rows);
        key.bucket_slots = 1;
        key.head_kind = hk;
        key.step_kind = sk;
        key.flags = static_cast<uint16_t>(k_step_paged_kv) | edit_flag |
                    (defer ? static_cast<uint16_t>(k_step_defer_swa | k_step_swa_staged)
                           : uint16_t{0}) |
                    (taps_flag ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0}) |
                    (tree ? static_cast<uint16_t>(k_step_tree_verify) : uint16_t{0});
        key.kv_generation = state_->kv_generation;
        key.edit_plan_hash = edit_plan_.hash;
        if (step_graphs_.contains(key)) return true;
        if (!has_headroom()) return false;
        (void)model::capture_only(step_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), s);
            forward_step(c, key, rows, 0, state_->step_in_dev->pos, state_->step_in_dev->tokens,
                         weights_->embed_on_host ? state_->dev_embed_stage : nullptr, nullptr, 1,
                         false, defer, state_->dev_block_tables, state_->max_pages_per_slot,
                         state_->dev_logits, state_->dev_y_final, 0,
                         taps_flag ? state_->dev_taps : nullptr,
                         tree ? state_->dev_tree_spec : nullptr);
        });
        return true;
    };

    if (!warm_solo(1, def_head, StepKind::linear_decode, false, false, false)) return;
    if (rec_taps && !warm_solo(1, def_head, StepKind::linear_decode, false, false, true)) return;
    if (has_pruned && rec_taps && state_->dev_tree_spec != nullptr) {
        for (int tr : {16, 12, 8}) {
            if (!warm_solo(tr, StepHeadKind::pruned_argmax, StepKind::wide_verify, true, true,
                           true)) {
                return;
            }
        }
    }
    if (has_pruned) {
        for (int wr : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128}) {
            if (kv::is_sealed(state_->kv_fmt) && wr > k_max_decode_m) continue;
            if (!warm_solo(wr, StepHeadKind::pruned_argmax, StepKind::wide_verify, true, false,
                           rec_taps)) {
                return;
            }
        }
    }
}

}  // namespace seppia::models::muse_glimmer
