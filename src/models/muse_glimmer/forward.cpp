#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"

#include "mem/admission.h"
#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/scope.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/graph.h"
#include "kernels/attn/qsa_prep.h"
#include "kernels/norm/norm.h"
#include "models/common/reclaim.h"
#include "weights/layout.h"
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

constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

seppia::kernels::attn::GqaShape make_gqa_shape(const ArchParams& arch) noexcept {
    return seppia::kernels::attn::GqaShape{
        .q_heads = arch.q_heads,
        .kv_heads = arch.kv_heads,
        .head_dim = arch.head_dim,
    };
}

}  // namespace

const int32_t* Model::slot0_block_table() const noexcept {
    if (!batch_pool_initialized_ || slots_.dev_block_tables == nullptr ||
        slots_.max_pages_per_slot <= 0 || slots_.host_slot_pages.empty() ||
        slots_.host_slot_pages[0].empty()) {
        return nullptr;
    }
    return slots_.dev_block_tables;
}

void Model::stage_step_in(Stream s) {
    if (step_io_.is_mapped) {
        step_io_.emit_mapped_in(step_in_dev_, s);
    } else {
        step_io_.stage_in(step_in_dev_, s);
    }
}

void Model::embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens, int rows,
                                 nn::Tensor<__nv_bfloat16> out) const {
    nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
    if (embed_on_host_) {
        if (!host_tokens.empty()) {
            emb.forward_host(c, host_tokens, out);
        } else if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(arch_.hidden) *
                sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(out.data, dev_embed_stage_, bytes, cudaMemcpyDeviceToDevice,
                                       c.stream));
        }
        return;
    }
    emb.forward(c, tok_dev, rows, out);
}

void Model::forward_step(nn::Ctx& c, uint8_t step_flags, int rows, int pos0, const int64_t* pos_dev,
                         const int32_t* tok_dev, const __nv_bfloat16* embed_override,
                         const seppia::kernels::SlotInput* slots_dev, int bucket_slots, bool is_prefill,
                         bool defer_swa, const int32_t* block_table, int max_pages, bool skip_head,
                         bool prefill_last, const LmHeadEmitArgs& head_args,
                         __nv_bfloat16* y_final_out, int slot_id, __nv_bfloat16* taps_out,
                         const seppia::kernels::TreeSpec* tree_spec_dev, bool embed_already_normed) const {
    auto outer = c.scope();
    const int hidden = arch_.hidden;
    const int q_dim = arch_.q_dim();
    const int kv_dim = arch_.kv_dim();
    const int qkvg_dim = arch_.qkvg_dim();
    const seppia::kernels::attn::GqaShape gqa_shape = make_gqa_shape(arch_);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(arch_.head_dim));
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
        nn::RmsNorm<Bf16, float>{nullptr, arch_.rms_norm_eps}.forward(c, h, h);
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
    if (use_fused_sandwich && arch_.num_layers > 0) {
        nn::Tensor<const __nv_bfloat16> h0_view{h.data, rows, hidden};
        nn::Tensor<__nv_bfloat16> xn0_view{x_norm.data, rows, hidden};
        nn::RmsNorm<Bf16, float>{blocks_[0].attn_norm, arch_.rms_norm_eps}.forward(
            c, h0_view, xn0_view);
    }

    auto step_chunk_rows = [&](const weights::Dense& w, int cur_rows) noexcept -> int {
        return (!is_prefill && is_batched && cur_rows > seppia::kernels::dense::k_mx_mma_max_m &&
                cur_rows <= 64 && w.format == weights::QuantFormat::nvfp4)
                   ? seppia::kernels::dense::k_mx_mma_max_m
                   : 4096;
    };

    auto make_step_linear = [&](const weights::Dense& w, int cur_rows) noexcept -> nn::Linear {
        nn::Linear lin{w, nullptr, &facts(), &paths(), step_chunk_rows(w, cur_rows)};
        lin.prefer_a16_decode = !is_prefill;
        return lin;
    };

    auto stash_swa_kv = [&](std::size_t si, const __nv_bfloat16* k_data,
                            const __nv_bfloat16* v_data, int count_rows) {
        const std::size_t kv_bytes = static_cast<std::size_t>(count_rows) *
                                     static_cast<std::size_t>(kv_dim) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(swa_k_stash_[si], k_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(swa_v_stash_[si], v_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
    };

    auto pack_full_kv = [&](std::size_t fi, const __nv_bfloat16* k_data,
                            const __nv_bfloat16* v_data, int count_rows, void* k_sink_slot,
                            void* v_sink_slot, void* k_win_slot, void* v_win_slot,
                            bool use_paged) {
        if (use_paged) {
            seppia::kernels::attn::GqaPackKvPaged pk{};
            pk.format = kv_.format;
            pk.k = k_data;
            pk.v = v_data;
            pk.tokens = count_rows;
            pk.pos0 = pos0;
            pk.block_table = block_table;
            pk.max_pages = max_pages;
            pk.k_cache = kv_.k_ptrs[fi];
            pk.v_cache = kv_.v_ptrs[fi];
            pk.aux_cache = kv_.aux_ptrs[fi];
            pk.k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes);
            pk.v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes);
            pk.aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes);
            pk.k_sink = k_sink_slot;
            pk.v_sink = v_sink_slot;
            pk.k_win = k_win_slot;
            pk.v_win = v_win_slot;
            pk.shape = gqa_shape;
            seppia::kernels::attn::gqa_pack_kv_paged(pk, c.stream);
        } else {
            seppia::kernels::attn::GqaPackKv pk{};
            pk.format = kv_.format;
            pk.k = k_data;
            pk.v = v_data;
            pk.tokens = count_rows;
            pk.pos0 = pos0;
            pk.pos_dev = pos_dev;
            pk.k_cache = kv_.k_ptrs[fi];
            pk.v_cache = kv_.v_ptrs[fi];
            pk.aux_cache = kv_.aux_ptrs[fi];
            pk.k_sink = k_sink_slot;
            pk.v_sink = v_sink_slot;
            pk.k_win = k_win_slot;
            pk.v_win = v_win_slot;
            pk.block_table = block_table;
            pk.max_pages = max_pages;
            pk.shape = gqa_shape;
            seppia::kernels::attn::gqa_pack_kv(pk, c.stream);
        }
    };

    for (int l = 0; l < arch_.num_layers; ++l) {
        const BlockWeights& blk = blocks_[static_cast<std::size_t>(l)];
        const bool is_last_layer = (l == arch_.num_layers - 1);
        const bool layer_needs_tap =
            (taps_out != nullptr && static_cast<std::size_t>(l) < tap_slot_.size() &&
             tap_slot_[static_cast<std::size_t>(l)] >= 0);
        const bool skip_last_tail = is_last_layer && is_prefill && skip_head && !layer_needs_tap;
        const bool can_crop_last =
            is_last_layer && is_prefill && rows > 1 && prefill_last && !layer_needs_tap;

        {
            auto lsc = c.scope();
            nn::Tensor<const __nv_bfloat16> h_view{h.data, active_rows, hidden};
            nn::Tensor<__nv_bfloat16> xn_view{x_norm.data, active_rows, hidden};
            if (!use_fused_sandwich) {
                nn::RmsNorm<Bf16, float>{blk.attn_norm, arch_.rms_norm_eps}.forward(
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
                !blk.is_sliding && !kv::is_sealed(kv_.format) && arch_.head_dim <= 256 &&
                (!is_batched || (block_table != nullptr && max_pages > 0));
            auto q_buf = c.alloc<__nv_bfloat16>(active_rows, q_dim);
            auto k_buf = direct_full_kv ? nn::Tensor<__nv_bfloat16>{}
                                        : c.alloc<__nv_bfloat16>(active_rows, kv_dim);
            auto v_buf = direct_full_kv ? nn::Tensor<__nv_bfloat16>{}
                                        : c.alloc<__nv_bfloat16>(active_rows, kv_dim);
            if (!c.is_measuring()) {
                seppia::kernels::attn::QsaDirectKvStore kv_store{};
                if (direct_full_kv) {
                    const auto fi = static_cast<std::size_t>(blk.full_idx);
                    kv_store.k_cache = kv_.k_ptrs[fi];
                    kv_store.v_cache = kv_.v_ptrs[fi];
                    kv_store.aux_cache = kv_.aux_ptrs[fi];
                    kv_store.kv_fmt = kv_.format;
                    kv_store.kv_pos0 = pos0;
                    kv_store.kv_pos_dev = pos_dev;
                    kv_store.block_tables = block_table;
                    kv_store.max_pages_per_slot = max_pages;
                    kv_store.k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes);
                    kv_store.v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes);
                    kv_store.aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes);
                }
                if (is_batched) {
                    seppia::kernels::attn::qsa_qkv_prep_slots_bf16(
                        q_src, q_stride, k_src, k_stride, v_src, v_stride, nullptr, nullptr,
                        q_buf.data, k_buf.data, v_buf.data, slots_dev, bucket_slots, active_rows,
                        arch_.q_heads, arch_.kv_heads, arch_.head_dim, arch_.head_dim,
                        arch_.rms_norm_eps, blk.rope_theta, blk.is_sliding, c.stream,
                        direct_full_kv ? &kv_store : nullptr, tree_spec_dev, nullptr,
                        arch_.qk_scale_factor, arch_.rope_kind, arch_.head_dim);
                } else {
                    seppia::kernels::attn::qsa_qkv_prep_bf16(
                        q_src, q_stride, k_src, k_stride, v_src, v_stride, nullptr, nullptr,
                        q_buf.data, k_buf.data, v_buf.data, active_rows, arch_.q_heads,
                        arch_.kv_heads, arch_.head_dim, arch_.head_dim, arch_.rms_norm_eps,
                        blk.rope_theta, pos0, pos_dev, blk.is_sliding, c.stream, tree_depth_dev,
                        direct_full_kv ? &kv_store : nullptr, arch_.qk_scale_factor,
                        arch_.rope_kind, arch_.head_dim);
                }
            }

            if (skip_last_tail) {
                if (!c.is_measuring()) {
                    if (blk.is_sliding) {
                        const auto si = static_cast<std::size_t>(blk.swa_idx);
                        auto* const k_ring_slot =
                            static_cast<std::byte*>(swa_k_ring_[si]) +
                            static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                        auto* const v_ring_slot =
                            static_cast<std::byte*>(swa_v_ring_[si]) +
                            static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                        kernels::swa_ring_commit_range(
                            k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                            active_rows, nullptr, arch_.sliding_window_tokens, arch_.kv_heads,
                            arch_.head_dim, c.stream);
                    } else if (!direct_full_kv) {
                        const auto fi = static_cast<std::size_t>(blk.full_idx);
                        void* const k_sink_slot =
                            kv_.k_sink_ptrs[fi] != nullptr
                                ? static_cast<std::byte*>(kv_.k_sink_ptrs[fi]) +
                                      static_cast<std::size_t>(slot_id) *
                                          kv_.sink_slot_stride_bytes
                                : nullptr;
                        void* const v_sink_slot =
                            kv_.v_sink_ptrs[fi] != nullptr
                                ? static_cast<std::byte*>(kv_.v_sink_ptrs[fi]) +
                                      static_cast<std::size_t>(slot_id) *
                                          kv_.sink_slot_stride_bytes
                                : nullptr;
                        void* const k_win_slot =
                            kv_.k_win_ptrs[fi] != nullptr
                                ? static_cast<std::byte*>(kv_.k_win_ptrs[fi]) +
                                      static_cast<std::size_t>(slot_id) *
                                          kv_.win_slot_stride_bytes
                                : nullptr;
                        void* const v_win_slot =
                            kv_.v_win_ptrs[fi] != nullptr
                                ? static_cast<std::byte*>(kv_.v_win_ptrs[fi]) +
                                      static_cast<std::size_t>(slot_id) *
                                          kv_.win_slot_stride_bytes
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
                const int win = arch_.sliding_window_tokens;
                if (is_batched) {
                    if (!c.is_measuring()) {
                        if (defer_swa) {
                            stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                        } else {
                            kernels::swa_ring_write_slots(
                                k_buf.data, v_buf.data, swa_k_ring_[si], swa_v_ring_[si],
                                swa_ring_slot_stride_bytes_, slots_dev, bucket_slots, active_rows,
                                win, arch_.kv_heads, arch_.head_dim, c.stream);
                        }
                    }
                    const std::size_t ws_b =
                        seppia::kernels::attn::gqa_decode_paged_scratch_bytes(active_rows, gqa_shape);
                    auto ws = c.alloc_ws(ws_b);
                    if (!c.is_measuring()) {
                        seppia::kernels::attn::GqaDecodePaged dp{};
                        dp.q = q_buf.data;
                        dp.gate = gate_ptr;
                        dp.gate_head_stride = arch_.head_dim;
                        dp.gate_row_stride = gate_row_stride;
                        dp.format = kv::Format::bf16;
                        dp.k_cache = swa_k_ring_[si];
                        dp.v_cache = swa_v_ring_[si];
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
                        dp.ring_slot_stride_bytes = swa_ring_slot_stride_bytes_;
                        (void)seppia::kernels::attn::gqa_decode_paged(dp, c.stream);
                    }
                } else {
                    auto* const k_ring_slot =
                        static_cast<std::byte*>(swa_k_ring_[si]) +
                        static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                    auto* const v_ring_slot =
                        static_cast<std::byte*>(swa_v_ring_[si]) +
                        static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;

                    if (!is_prefill && active_rows <= seppia::kernels::attn::k_gqa_max_m) {
                        const std::size_t ws_b =
                            seppia::kernels::attn::gqa_decode_scratch_bytes(active_rows, gqa_shape);
                        auto ws = c.alloc_ws(ws_b);
                        if (!c.is_measuring()) {
                            const bool use_overlay = defer_swa || (active_rows > 1);
                            if (!use_overlay) {
                                kernels::swa_ring_write_one(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    win, arch_.kv_heads, arch_.head_dim, c.stream);
                            }
                            seppia::kernels::attn::GqaDecode gd{};
                            gd.q = q_buf.data;
                            gd.gate = gate_ptr;
                            gd.gate_head_stride = arch_.head_dim;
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
                            (void)seppia::kernels::attn::gqa_decode(gd, c.stream);
                            if (defer_swa) {
                                stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                            } else if (use_overlay) {
                                kernels::swa_ring_commit_range(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    active_rows, nullptr, win, arch_.kv_heads, arch_.head_dim,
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
                                (pos_dev != nullptr) ? dev_swa_staged_pos_ : nullptr;
                            kernels::swa_ring_stage_tail_and_new(
                                k_ring_slot, v_ring_slot, k_buf.data, v_buf.data, k_stage.data,
                                v_stage.data, pos0, pos_dev, staged_pos, active_rows, win,
                                arch_.kv_heads, arch_.head_dim, c.stream);
                            seppia::kernels::attn::GqaPrefill gp{};
                            gp.q = q_buf.data;
                            gp.gate = gate_ptr;
                            gp.gate_head_stride = arch_.head_dim;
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
                            seppia::kernels::attn::gqa_prefill(gp, c.stream);
                            if (defer_swa) {
                                stash_swa_kv(si, k_buf.data, v_buf.data, active_rows);
                            } else {
                                kernels::swa_ring_commit_range(
                                    k_buf.data, v_buf.data, k_ring_slot, v_ring_slot, pos0, pos_dev,
                                    active_rows, nullptr, win, arch_.kv_heads, arch_.head_dim,
                                    c.stream);
                            }
                        }
                    }
                }
            } else {
                const auto fi = static_cast<std::size_t>(blk.full_idx);
                void* const k_sink_slot =
                    kv_.k_sink_ptrs[fi] != nullptr
                        ? static_cast<std::byte*>(kv_.k_sink_ptrs[fi]) +
                              static_cast<std::size_t>(slot_id) * kv_.sink_slot_stride_bytes
                        : nullptr;
                void* const v_sink_slot =
                    kv_.v_sink_ptrs[fi] != nullptr
                        ? static_cast<std::byte*>(kv_.v_sink_ptrs[fi]) +
                              static_cast<std::size_t>(slot_id) * kv_.sink_slot_stride_bytes
                        : nullptr;
                void* const k_win_slot =
                    kv_.k_win_ptrs[fi] != nullptr
                        ? static_cast<std::byte*>(kv_.k_win_ptrs[fi]) +
                              static_cast<std::size_t>(slot_id) * kv_.win_slot_stride_bytes
                        : nullptr;
                void* const v_win_slot =
                    kv_.v_win_ptrs[fi] != nullptr
                        ? static_cast<std::byte*>(kv_.v_win_ptrs[fi]) +
                              static_cast<std::size_t>(slot_id) * kv_.win_slot_stride_bytes
                        : nullptr;

                if (is_batched) {
                    const std::size_t ws_b =
                        seppia::kernels::attn::gqa_decode_paged_scratch_bytes(active_rows, gqa_shape);
                    auto ws = c.alloc_ws(ws_b);
                    if (!c.is_measuring()) {
                        void* const seal_stash =
                            kv::is_sealed(kv_.format) ? seal_kv_stash_[fi] : nullptr;
                        if (!direct_full_kv) {
                            seppia::kernels::attn::GqaPackKvSlots pk{};
                            pk.format = kv_.format;
                            pk.k = k_buf.data;
                            pk.v = v_buf.data;
                            pk.slots_dev = slots_dev;
                            pk.bucket_slots = bucket_slots;
                            pk.max_rows = active_rows;
                            pk.block_tables = block_table;
                            pk.max_pages_per_slot = max_pages;
                            pk.k_cache = kv_.k_ptrs[fi];
                            pk.v_cache = kv_.v_ptrs[fi];
                            pk.aux_cache = kv_.aux_ptrs[fi];
                            pk.k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes);
                            pk.v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes);
                            pk.aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes);
                            pk.k_sink_base = kv_.k_sink_ptrs[fi];
                            pk.v_sink_base = kv_.v_sink_ptrs[fi];
                            pk.sink_slot_stride_bytes =
                                static_cast<int64_t>(kv_.sink_slot_stride_bytes);
                            pk.k_win_base = kv_.k_win_ptrs[fi];
                            pk.v_win_base = kv_.v_win_ptrs[fi];
                            pk.win_slot_stride_bytes =
                                static_cast<int64_t>(kv_.win_slot_stride_bytes);
                            pk.seal_kv_stash = seal_stash;
                            pk.shape = gqa_shape;
                            seppia::kernels::attn::gqa_pack_kv_slots(pk, c.stream);
                        }

                        seppia::kernels::attn::GqaDecodePaged dp{};
                        dp.q = q_buf.data;
                        dp.gate = gate_ptr;
                        dp.gate_head_stride = arch_.head_dim;
                        dp.gate_row_stride = gate_row_stride;
                        dp.format = kv_.format;
                        dp.k_cache = kv_.k_ptrs[fi];
                        dp.v_cache = kv_.v_ptrs[fi];
                        dp.aux_cache = kv_.aux_ptrs[fi];
                        dp.k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes);
                        dp.v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes);
                        dp.aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes);
                        dp.k_sink_base = kv_.k_sink_ptrs[fi];
                        dp.v_sink_base = kv_.v_sink_ptrs[fi];
                        dp.sink_slot_stride_bytes =
                            static_cast<int64_t>(kv_.sink_slot_stride_bytes);
                        dp.k_win_base = kv_.k_win_ptrs[fi];
                        dp.v_win_base = kv_.v_win_ptrs[fi];
                        dp.win_slot_stride_bytes =
                            static_cast<int64_t>(kv_.win_slot_stride_bytes);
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
                        (void)seppia::kernels::attn::gqa_decode_paged(dp, c.stream);
                    }
                } else {
                    const bool use_prefill_kernel =
                        is_prefill || active_rows > seppia::kernels::attn::k_gqa_max_m;
                    const int est_kv_len =
                        pos_dev != nullptr ? kv_.max_ctx : (pos0 + active_rows);
                    const std::size_t ws_b =
                        use_prefill_kernel
                            ? seppia::kernels::attn::gqa_prefill_scratch_bytes(
                                  kv_.format, std::max(1, est_kv_len), gqa_shape)
                            : seppia::kernels::attn::gqa_decode_scratch_bytes(active_rows, gqa_shape);
                    auto ws = ws_b > 0 ? c.alloc_ws(ws_b) : nn::Workspace{};
                    if (!c.is_measuring()) {
                        if (!direct_full_kv) {
                            pack_full_kv(fi, k_buf.data, v_buf.data, active_rows, k_sink_slot,
                                         v_sink_slot, k_win_slot, v_win_slot,
                                         block_table != nullptr && is_prefill);
                        }

                        if (use_prefill_kernel) {
                            seppia::kernels::attn::GqaPrefill gp{};
                            gp.q = q_buf.data;
                            gp.gate = gate_ptr;
                            gp.gate_head_stride = arch_.head_dim;
                            gp.gate_row_stride = gate_row_stride;
                            gp.format = kv_.format;
                            gp.k_cache = kv_.k_ptrs[fi];
                            gp.v_cache = kv_.v_ptrs[fi];
                            gp.aux_cache = kv_.aux_ptrs[fi];
                            gp.k_sink = k_sink_slot;
                            gp.v_sink = v_sink_slot;
                            gp.k_win = k_win_slot;
                            gp.v_win = v_win_slot;
                            gp.tokens = active_rows;
                            gp.pos0 = pos0;
                            gp.pos_dev = pos_dev;
                            gp.kv_len = pos_dev != nullptr ? (kv_.mapped_ctx > 0 ? kv_.mapped_ctx
                                                                                 : (pos0 + active_rows))
                                                           : (pos0 + active_rows);
                            gp.scale = attn_scale;
                            gp.out = attn_out.data;
                            gp.shape = gqa_shape;
                            gp.scratch = ws.data;
                            gp.scratch_bytes = ws.bytes;
                            gp.block_table = block_table;
                            gp.max_pages = max_pages;
                            gp.k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes);
                            gp.v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes);
                            gp.aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes);
                            gp.cc = cc;
                            seppia::kernels::attn::gqa_prefill(gp, c.stream);
                        } else {
                            seppia::kernels::attn::GqaDecode gd{};
                            gd.q = q_buf.data;
                            gd.gate = gate_ptr;
                            gd.gate_head_stride = arch_.head_dim;
                            gd.gate_row_stride = gate_row_stride;
                            gd.m = active_rows;
                            gd.format = kv_.format;
                            gd.k_cache = kv_.k_ptrs[fi];
                            gd.v_cache = kv_.v_ptrs[fi];
                            gd.aux_cache = kv_.aux_ptrs[fi];
                            gd.k_sink = k_sink_slot;
                            gd.v_sink = v_sink_slot;
                            gd.k_win = k_win_slot;
                            gd.v_win = v_win_slot;
                            gd.pos0 = pos0;
                            gd.pos_dev = pos_dev;
                            gd.max_ctx_tokens = kv_.max_ctx;
                            gd.scale = attn_scale;
                            gd.scratch = ws.data;
                            gd.scratch_bytes = ws.bytes;
                            gd.out = attn_out.data;
                            gd.tree_attn_mask = tree_mask_dev;
                            gd.block_table = block_table;
                            gd.max_pages = max_pages;
                            gd.shape = gqa_shape;
                            gd.sms = cfg_.facts.sms;
                            (void)seppia::kernels::attn::gqa_decode(gd, c.stream);
                        }
                    }
                }
            }

            if (can_crop_last) {
                auto attn_last = c.alloc<__nv_bfloat16>(1, q_dim);
                auto h_last = c.alloc<__nv_bfloat16>(1, hidden);
                if (!c.is_measuring()) {
                    seppia::kernels::norm::select_row_bf16(attn_out.data, active_rows - 1, q_dim,
                                                attn_last.data, c.stream);
                    seppia::kernels::norm::select_row_bf16(h.data, active_rows - 1, hidden, h_last.data,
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
        mlp_run.chunk_rows = step_chunk_rows(mlp_run.fc1.w, active_rows);
        mlp_run.fc1.prefer_a16_decode = !is_prefill;
        mlp_run.up.prefer_a16_decode = !is_prefill;
        mlp_run.fc2.prefer_a16_decode = !is_prefill;

        if (use_fused_sandwich) {
            if (!c.is_measuring()) {
                kernels::post_norm_add_pre_norm_bf16(
                    sub_act.data, h_act.data, xn_act.data, blk.post_attn_norm, arch_.post_norm_eps,
                    blk.ffn_norm, arch_.rms_norm_eps, active_rows, hidden, c.stream);
            }
            mlp_run.forward(c, xn_act, sub_act);
            if (!c.is_measuring()) {
                const float* const next_w =
                    is_last_layer ? output_norm_
                                  : blocks_[static_cast<std::size_t>(l + 1)].attn_norm;
                __nv_bfloat16* const next_dst =
                    (is_last_layer && y_final_out != nullptr) ? y_final_out : xn_act.data;
                kernels::post_norm_add_pre_norm_bf16(
                    sub_act.data, h_act.data, next_dst, blk.post_ffn_norm, arch_.post_norm_eps,
                    next_w, arch_.rms_norm_eps, active_rows, hidden, c.stream);
            }
        } else {
            nn::RmsNorm<Bf16, float>{blk.post_attn_norm, arch_.post_norm_eps}.forward(
                c, sub_act, sub_act);
            if (!c.is_measuring()) {
                const weights::edit::Visit attn_edit = edit_plan_.attn_at(l);
                if (attn_edit.is_active()) {
                    kernels::apply_edit_bf16(sub_act.data, active_rows, hidden, attn_edit,
                                                c.stream);
                }
            }
            nn::add_inplace(c, h_act, sub_act);

            nn::RmsNorm<Bf16, float>{blk.ffn_norm, arch_.rms_norm_eps}.forward(
                c, h_act, xn_act);
            mlp_run.forward(c, xn_act, sub_act);
            nn::RmsNorm<Bf16, float>{blk.post_ffn_norm, arch_.post_norm_eps}.forward(
                c, sub_act, sub_act);
            if (!c.is_measuring()) {
                const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(l);
                if (mlp_edit.is_active()) {
                    kernels::apply_edit_bf16(sub_act.data, active_rows, hidden, mlp_edit,
                                                c.stream);
                }
            }
            nn::add_inplace(c, h_act, sub_act);
        }

        if (!c.is_measuring() && taps_out != nullptr &&
            static_cast<std::size_t>(l) < tap_slot_.size() &&
            tap_slot_[static_cast<std::size_t>(l)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(l)];
            seppia::kernels::norm::copy_strided_bf16(
                h_act.data, hidden, taps_out + static_cast<std::size_t>(slot) * hidden,
                num_taps_ * hidden, active_rows, hidden, c.stream);
        }
    }

    if (!c.is_measuring() && kv::is_sealed(kv_.format) && !is_prefill && !is_batched &&
        kv_.num_layers > 0 && !defer_swa && (step_flags & k_step_tree_verify) == 0 &&
        pos_dev != nullptr) {
        seppia::kernels::attn::GqaSealStep seal{};
        seal.format = kv_.format;
        seal.pos = pos_dev;
        seal.m = rows;
        seal.layers = kv_.num_layers;
        std::copy_n(kv_.k_ptrs.data(), kv_.num_layers, seal.k_cache);
        std::copy_n(kv_.v_ptrs.data(), kv_.num_layers, seal.v_cache);
        std::copy_n(kv_.aux_ptrs.data(), kv_.num_layers, seal.aux_cache);
        for (int f = 0; f < kv_.num_layers; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            seal.k_win[f] = static_cast<const std::byte*>(kv_.k_win_ptrs[fi]) +
                            static_cast<std::size_t>(slot_id) * kv_.win_slot_stride_bytes;
            seal.v_win[f] = static_cast<const std::byte*>(kv_.v_win_ptrs[fi]) +
                            static_cast<std::size_t>(slot_id) * kv_.win_slot_stride_bytes;
        }
        seal.block_table = block_table;
        seal.max_pages = max_pages;
        seal.shape = gqa_shape;
        seppia::kernels::attn::gqa_seal_step(seal, c.stream);
    }

    const int out_rows = prefill_last ? 1 : active_rows;
    const bool sandwich_last_tail =
        use_fused_sandwich && arch_.num_layers > 0 && prefill_last && !cropped_last &&
        active_rows > 1;
    nn::Tensor<__nv_bfloat16> y_final =
        (y_final_out != nullptr)
            ? nn::Tensor<__nv_bfloat16>{y_final_out, out_rows, hidden}
            : (use_fused_sandwich && arch_.num_layers > 0
                   ? nn::Tensor<__nv_bfloat16>{
                         x_norm.data + (sandwich_last_tail
                                            ? static_cast<std::size_t>(active_rows - 1) *
                                                  static_cast<std::size_t>(hidden)
                                            : std::size_t{0}),
                         out_rows, hidden}
                   : c.alloc<__nv_bfloat16>(out_rows, hidden));
    if (!(use_fused_sandwich && arch_.num_layers > 0)) {
        if (prefill_last && !cropped_last && active_rows > 1) {
            auto h_last = c.alloc<__nv_bfloat16>(1, hidden);
            if (!c.is_measuring()) {
                seppia::kernels::norm::select_row_bf16(h.data, active_rows - 1, hidden, h_last.data, c.stream);
            }
            nn::RmsNorm<Bf16, float>{output_norm_, arch_.rms_norm_eps}.forward(
                c, h_last, y_final);
        } else {
            nn::Tensor<const __nv_bfloat16> h_in{h.data, out_rows, hidden};
            nn::RmsNorm<Bf16, float>{output_norm_, arch_.rms_norm_eps}.forward(
                c, h_in, y_final);
        }
    }

    if (skip_head) return;
    models::emit_lm_head(c, make_lm_head(), y_final, head_args);
}

void Model::measure_and_alloc_decode_scratch() {
    std::size_t peak = 4096;
    const int64_t dummy_pos = 0;
    const seppia::kernels::SlotInput* const measure_slots = sampler_.slot_inputs_dev();
    for (int r = 1; r <= k_max_step_rows; ++r) {
        for (bool paged : {false, true}) {
            if (paged && (measure_slots == nullptr || r > batch_logits_rows_)) {
                continue;
            }
            const int cap_slots = std::min(r, slots_.max_slots);
            const auto measure_path = [&](nn::HeadSamplePath path, int top_k) {
                const LmHeadEmitArgs ha{
                    .path = path,
                    .prefill_last = false,
                    .top_k = top_k,
                    .slots_dev = paged ? measure_slots : nullptr,
                    .capture_slots = paged ? cap_slots : 0,
                    .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
                    .logits_dev = dev_logits_,
                    .solo_ids_out = top_k > 1 ? dev_topk_ids_ : dev_argmax_,
                    .solo_vals_out = top_k > 1 ? dev_topk_vals_ : nullptr,
                };
                nn::Ctx m = nn::Ctx::measure();
                forward_step(m, 0, r, 0, paged ? nullptr : &dummy_pos, nullptr, nullptr,
                             paged ? measure_slots : nullptr, cap_slots, false, false, nullptr, 0,
                             false, false, ha, dev_y_final_, 0);
                peak = std::max(peak, m.total_bytes());
            };
            const nn::HeadSamplePath base_path =
                (!paged && r > k_max_decode_m && pruned_head_.ready) ? nn::HeadSamplePath::pruned_argmax
                                                                        : nn::HeadSamplePath::dense_logits;
            measure_path(base_path, 1);
            if (pruned_head_.ready && (r == k_max_step_rows || r == seppia::kernels::head::pruned::k_max_batch_rows)) {
                measure_path(nn::HeadSamplePath::pruned_topk, k_graph_top_k);
            }
            if (seppia::kernels::dense::supports_s8tc_q6k_topk(lm_head_, r, k_graph_top_k) &&
                (r == 1 || r == k_max_decode_m || r == k_max_step_rows)) {
                measure_path(nn::HeadSamplePath::s8tc_q6k_topk, k_graph_top_k);
            }
        }
    }
    decode_scratch_min_bytes_ = std::max(decode_scratch_min_bytes_, peak);
    const int chunk_sz = effective_prefill_chunk_tokens();
    peak = std::max(peak, measure_prefill_scratch_bytes(chunk_sz));
    if (decode_scratch_.capacity_bytes() < peak) {
        invalidate_step_graphs();
        decode_scratch_.resize(peak, stream_.get());
    }
}

std::size_t Model::measure_prefill_scratch_bytes(int target) const {
    const int t = std::max(target, 64);
    const LmHeadEmitArgs ha{
        .path = nn::HeadSamplePath::dense_logits,
        .prefill_last = false,
        .logits_dev = dev_logits_,
    };
    std::size_t need = 4096;
    for (int p = 1; p <= t; ++p) {
        const int probe_pos0 = arch_.sliding_window_tokens;
        nn::Ctx m = nn::Ctx::measure();
        forward_step(m, 0, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true, false,
                     nullptr, 0, false, true, ha, nullptr, 0);
        need = std::max(need, m.total_bytes());
    }
    return need;
}

void Model::ensure_prefill_scratch(int chunk_tokens) {
    if (chunk_tokens <= prefill_chunk_cap_ && decode_scratch_.data() != nullptr &&
        prefill_io_arena_.data() != nullptr) {
        return;
    }
    const int target = std::max(chunk_tokens, 64);
    const std::size_t need = measure_prefill_scratch_bytes(target);
    if (decode_scratch_.capacity_bytes() < need) {
        invalidate_step_graphs();
        try {
            decode_scratch_.resize(need, stream_.get());
        } catch (const mem::Exhausted&) {
            if (decode_scratch_min_bytes_ > 0) {
                try {
                    decode_scratch_.resize(decode_scratch_min_bytes_, stream_.get());
                } catch (...) {
                }
            }
            throw;
        }
    }
    const PrefillIoLayout io = layout_prefill_io(target, model_.hidden);
    if (prefill_io_arena_.capacity_bytes() < io.total_bytes) {
        prefill_io_arena_.resize(io.total_bytes, stream_.get());
    }
    auto* base = static_cast<std::byte*>(prefill_io_arena_.data());
    prefill_tok_dev_ = reinterpret_cast<int32_t*>(base + io.tok_off);
    prefill_emb_dev_ = reinterpret_cast<__nv_bfloat16*>(base + io.emb_off);
    prefill_chunk_cap_ = target;
}

models::GraphCaptureResult Model::run_or_replay_step(const models::StepKey& key, bool allow_graph,
                                                     bool emit_step_io,
                                                     const std::function<void(nn::Ctx&)>& emit) {
    const models::StepRunConfig run_cfg{
        .stream = stream_.get(),
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .is_spec_metric = (key.step_kind == static_cast<uint8_t>(models::StepKind::wide_verify)),
        .is_mega_graph = false,
        .is_batch_tree = (key.flags & k_step_batch_tree) != 0,
        .q8_workspace = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
        .kv_resident = nullptr,
        .spill_moe = nullptr,
        .pending_spill_settle_rows = nullptr,
        .next_spill_settle_rows = 0,
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "muse_glimmer: step graph capture failed",
    };
    const models::GraphCaptureResult res =
        emit_step_io
            ? models::run_step_graph(
                  step_graphs_, key, run_cfg, step_io_, step_in_dev_,
                  static_cast<const StepOutDev*>(nullptr), [&] {
                      step_io_.emit_mapped_in(step_in_dev_, run_cfg.stream);
                      nn::Ctx c = nn::Ctx::over(decode_scratch_.data(),
                                                decode_scratch_.capacity_bytes(), run_cfg.stream,
                                                {}, {q8_workspace_.data(), q8_workspace_.bytes()});
                      emit(c);
                  })
            : models::run_step_graph(step_graphs_, key, run_cfg, [&] {
                  nn::Ctx c = nn::Ctx::over(decode_scratch_.data(),
                                            decode_scratch_.capacity_bytes(), run_cfg.stream, {},
                                            {q8_workspace_.data(), q8_workspace_.bytes()});
                  emit(c);
              });
    if (res.status == models::GraphReplay::captured) ++step_graph_captures_;
    return res;
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_step_rows, "muse_glimmer::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= kv_.max_ctx,
                 "muse_glimmer::set_inputs: position exceeds max_ctx");
    step_io_.wait_in_consumed();
    StepInDev& in = *step_io_.in_host();
    in = {};
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        last_set_tokens_[static_cast<std::size_t>(i)] = tok;
        in.tokens[i] = tok;
    }
    in.pos[0] = static_cast<int64_t>(position);
    in.pos[1] = static_cast<int64_t>(position);
    in.active_rows = m;
    in.active_slots = 1;
    cur_pos_ = position;
}

const float* Model::run_step(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "muse_glimmer::run_step: invalid width");
    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(cur_pos_ + m);

    if (embed_on_host_) {
        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
        nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(last_set_tokens_.data(), static_cast<std::size_t>(m)),
            nn::Tensor<__nv_bfloat16>{dev_embed_stage_, m, model_.hidden});
    }

    const int32_t* const bt = slot0_block_table();
    const uint8_t flags =
        (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
        (m > 1 ? static_cast<uint8_t>(k_step_swa_staged) : uint8_t{0});
    const models::StepKey key = make_step_key(
        m, 1, nn::HeadSamplePath::dense_logits,
        m > 1 ? models::StepKind::wide_verify : models::StepKind::linear_decode, flags);
    const LmHeadEmitArgs head_args{
        .path = nn::HeadSamplePath::dense_logits,
        .logits_dev = dev_logits_,
    };

    (void)run_or_replay_step(key, true, true, [&](nn::Ctx& c) {
        forward_step(c, flags, m, cur_pos_, step_in_dev_->pos, step_in_dev_->tokens,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false, false, bt,
                     bt != nullptr ? slots_.max_pages_per_slot : 0, false, false, head_args,
                     dev_y_final_, 0);
    });
    return dev_logits_;
}

const float* Model::run_step_eager(int m) {
    core::ScopedRestore<bool> guard(graphs_enabled_, false);
    return run_step(m);
}

void Model::run_greedy_step1() {
    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(cur_pos_ + 1);

    if (embed_on_host_) {
        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
        nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
        emb.forward_host(c, std::span<const int32_t>(last_set_tokens_.data(), 1),
                         nn::Tensor<__nv_bfloat16>{dev_embed_stage_, 1, model_.hidden});
    }

    const int32_t* const bt = slot0_block_table();
    const nn::HeadSamplePath head_path =
        pruned_head_.ready ? nn::HeadSamplePath::pruned_argmax : nn::HeadSamplePath::dense_logits;
    const uint8_t flags =
        (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0});
    const models::StepKey key =
        make_step_key(1, 1, head_path, models::StepKind::linear_decode, flags);
    const LmHeadEmitArgs head_args{
        .path = head_path,
        .top_k = 1,
        .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
        .logits_dev = dev_logits_,
        .solo_ids_out = dev_argmax_,
    };

    (void)run_or_replay_step(key, true, true, [&](nn::Ctx& c) {
        forward_step(c, flags, 1, cur_pos_, step_in_dev_->pos, step_in_dev_->tokens,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false, false, bt,
                     bt != nullptr ? slots_.max_pages_per_slot : 0, false, false, head_args,
                     dev_y_final_, 0);
    });
    if (head_path == nn::HeadSamplePath::dense_logits) {
        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
        nn::Sampler sampler{};
        const seppia::kernels::head::Workspace hws{head_scratch_, head_scratch_bytes_, head_counters_,
                                           head_counter_bytes_};
        sampler.argmax(c, {dev_logits_, 1, model_.vocab_size}, dev_argmax_, model_.vocab_size, hws);
    }
}

const float* Model::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    cur_pos_ = position + 1;
    if (!slots_.host_slot_pos.empty()) slots_.host_slot_pos[0] = cur_pos_;
    return logits;
}

PrefillResult Model::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < slots_.max_slots,
                 "muse_glimmer::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= kv_.max_ctx,
                 "muse_glimmer::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(req.start_pos + n_tok);

    const int32_t* bt = nullptr;
    int max_pages = 0;
    if (!req.page_ids.empty()) {
        set_slot_pages(slot_id, req.page_ids);
        bt = slots_.dev_block_tables +
             static_cast<int64_t>(slot_id) * slots_.max_pages_per_slot;
        max_pages = slots_.max_pages_per_slot;
    } else if (slot_id == 0) {
        bt = slot0_block_table();
        max_pages = bt != nullptr ? slots_.max_pages_per_slot : 0;
    }

    VramLoan vis_loan;
    std::vector<PromptImage> active_images;
    std::vector<vision::EncodedImage> enc_imgs;
    if (!req.images.empty()) {
        active_images = vision::filter_active_prompt_images(req.images, vision_grid(),
                                                            req.start_pos, req.start_pos + n_tok);
    }
    if (!active_images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "muse_glimmer::prefill: image supplied but vision encoder is not loaded");
        ReclaimTargets targets{};
        targets.stream = s;
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.mode =
            cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        targets.reservoir = &kv_.reservoir;
        targets.model = this;
        vis_loan = reclaim_vram(targets, vision_encode_scratch_bytes(active_images));
        vision::ScratchScope vis_guard(
            vision_.get(), s,
            should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                          vis_loan.did_reclaim()));
        enc_imgs.reserve(active_images.size());
        for (const PromptImage& img : active_images) {
            if (req.cancel.is_requested()) {
                out.cancelled = true;
                return out;
            }
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "muse_glimmer::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px,
                                               {q8_workspace_.data(), q8_workspace_.bytes()}));
        }
    }

    const int chunk_sz = effective_prefill_chunk_tokens();
    ensure_prefill_scratch(std::min(n_tok, chunk_sz));

    const bool want_taps = req.record_taps && drafter != nullptr && num_taps_ > 0;
    const int total_prompt =
        req.total_seq_tokens > 0 ? req.total_seq_tokens : (req.start_pos + n_tok);
    const int swa_win = arch_.sliding_window_tokens;
    const int tail_begin = std::max(0, total_prompt - swa_win);
    if (want_taps) {
        ensure_prefill_taps_cap(std::min(n_tok, chunk_sz));
    }

    float* const slot_logits =
        (dev_batch_logits_ != nullptr && slot_id < batch_logits_rows_)
            ? (dev_batch_logits_ +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : dev_logits_;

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
        for (std::size_t ii = 0; ii < active_images.size(); ++ii) {
            const int img_begin = active_images[ii].token_pos;
            const int img_end = img_begin + enc_imgs[ii].total_tokens;
            if (std::max(c0, img_begin) < std::min(c1, img_end)) {
                chunk_has_image = true;
                break;
            }
        }

        const __nv_bfloat16* emb_override = nullptr;
        bool emb_already_normed = false;
        if (chunk_has_image) {
            nn::Ctx ec = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
            nn::Tensor<__nv_bfloat16> dst_emb{prefill_emb_dev_, len, model_.hidden};
            nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
            if (embed_on_host_) {
                emb.forward_host(ec, chunk_toks, dst_emb);
            } else {
                upload_i32_pinned(prefill_tok_dev_, chunk_toks, s);
                emb.forward(ec, prefill_tok_dev_, len, dst_emb);
            }
            nn::RmsNorm<Bf16, float>{nullptr, arch_.rms_norm_eps}.forward(ec, dst_emb,
                                                                                   dst_emb);
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            for (std::size_t ii = 0; ii < active_images.size(); ++ii) {
                const int img_begin = active_images[ii].token_pos;
                const int img_end = img_begin + enc_imgs[ii].total_tokens;
                const int ov_begin = std::max(c0, img_begin);
                const int ov_end = std::min(c1, img_end);
                if (ov_begin < ov_end) {
                    const std::size_t copy_rows = static_cast<std::size_t>(ov_end - ov_begin);
                    const std::size_t src_row = static_cast<std::size_t>(ov_begin - img_begin);
                    const std::size_t dst_row = static_cast<std::size_t>(ov_begin - c0);
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(static_cast<void*>(prefill_emb_dev_)) +
                            dst_row * row_bytes,
                        static_cast<const std::byte*>(enc_imgs[ii].embeddings.data()) +
                            src_row * row_bytes,
                        copy_rows * row_bytes, cudaMemcpyDeviceToDevice, s));
                }
            }
            emb_override = prefill_emb_dev_;
            emb_already_normed = true;
        } else if (embed_on_host_) {
            nn::Ctx ec = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
            nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
            emb.forward_host(ec, chunk_toks,
                             nn::Tensor<__nv_bfloat16>{prefill_emb_dev_, len, model_.hidden});
            emb_override = prefill_emb_dev_;
        } else {
            upload_i32_pinned(prefill_tok_dev_, chunk_toks, s);
        }

        const bool chunk_needs_taps = want_taps && (c1 > tail_begin);
        const bool emit_last = is_last_chunk && req.wants_logits;
        const LmHeadEmitArgs head_args{
            .path = nn::HeadSamplePath::dense_logits,
            .prefill_last = false,
            .logits_dev = slot_logits,
        };

        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s, {},
                                  {q8_workspace_.data(), q8_workspace_.bytes()});
        forward_step(c, 0, len, c0, nullptr, prefill_tok_dev_, emb_override, nullptr, 1, true,
                     false, bt, max_pages, !emit_last, emit_last, head_args, nullptr, slot_id,
                     chunk_needs_taps ? dev_prefill_taps_ : nullptr, nullptr, emb_already_normed);

        if (want_taps && drafter != nullptr) {
            const bool use_slot_api = (slot_id > 0 || batch_pool_initialized_);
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
                    reinterpret_cast<const uint16_t*>(dev_prefill_taps_) +
                    static_cast<std::size_t>(skip) * static_cast<std::size_t>(num_taps_) *
                        static_cast<std::size_t>(model_.hidden);
                feed_drafter(chunk_toks.subspan(static_cast<std::size_t>(skip),
                                                static_cast<std::size_t>(keep)),
                             sliced_taps, tail_begin);
            } else {
                feed_drafter(chunk_toks, reinterpret_cast<const uint16_t*>(dev_prefill_taps_), c0);
            }
        }
    }

    slots_.host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + n_tok;
    if (slot_id == 0) cur_pos_ = req.start_pos + n_tok;

    out.last_logits_dev = req.wants_logits ? slot_logits : nullptr;
    out.processed_tokens = n_tok;
    return out;
}

void Model::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    models::copy_logits_to_host(logits_dev, out_host, 0, stream_.get());
}

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    const bool fast = pruned_head_.ready;
    const bool taps = drafter_ && num_taps_ > 0 && dev_taps_ != nullptr;
    const bool trees =
        drafter_ && drafter_->supports_tree_mode() && batch_spec().supports_batch_trees;
    const models::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = batch_pool_initialized_,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = trees,
        .warm_second_slot_decode = false,
        .warm_topk_verify = true,
        .warm_dense_verify_when_slow = false,
        .use_extended_decode_flags = false,
        .max_slots = slots_.max_slots,
        .max_verify_rows = batch_logits_rows_,
        .max_decode_m = 0,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };

    const Stream stream = stream_.get();
    models::warm_runtime_graphs(
        *this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
            if (!drafter_) return;
            const int drafter_cap =
                drafter_->max_verify_nodes() > 0
                    ? std::min(k_max_decode_m, drafter_->max_verify_nodes())
                    : k_max_decode_m;
            const int cap = std::min(
                kv_.max_ctx,
                verify_row_buckets.empty()
                    ? drafter_cap
                    : std::max(drafter_cap, *std::ranges::max_element(verify_row_buckets)));
            const auto solo = [&](int rows, bool tree, nn::HeadSamplePath head_path,
                                  bool device_handoff) {
                if (rows > cap || (kv::is_sealed(kv_.format) && rows > k_max_decode_m)) return;
                uint8_t flags = k_step_paged_kv;
                if (edit_plan_.is_active()) flags |= k_step_has_edit;
                if (rows > 1) flags |= static_cast<uint8_t>(k_step_defer_swa | k_step_swa_staged);
                if (taps) flags |= k_step_record_taps;
                if (tree) flags |= k_step_tree_verify;
                if (device_handoff) flags |= k_step_device_handoff;
                const models::StepKey key = make_step_key(
                    rows, 1, head_path,
                    rows > 1 ? models::StepKind::wide_verify : models::StepKind::linear_decode,
                    flags);
                const LmHeadEmitArgs head_args{
                    .path = head_path,
                    .top_k = 1,
                    .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
                    .logits_dev = dev_logits_,
                    .solo_ids_out = dev_argmax_,
                };
                prepare_solo(*this, rows, [&](std::span<const int32_t> tokens) {
                    set_inputs(tokens, 0);
                    if (device_handoff) stage_step_in(stream);
                    if (embed_on_host_) {
                        auto c = nn::Ctx::over(decode_scratch_.data(),
                                               decode_scratch_.capacity_bytes(), stream);
                        nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
                            c, tokens, {dev_embed_stage_, rows, model_.hidden});
                    }
                    const auto proposal = seppia::kernels::make_linear_tree_spec(rows);
                    if (tree) {
                        CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, &proposal, sizeof(proposal),
                                                   cudaMemcpyHostToDevice, stream));
                    }
                    const int32_t* const tok_dev =
                        tree ? dev_tree_spec_->tokens : step_in_dev_->tokens;
                    (void)run_or_replay_step(key, true, !device_handoff, [&](nn::Ctx& c) {
                        forward_step(c, flags, rows, 0, step_in_dev_->pos, tok_dev,
                                     embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false,
                                     rows > 1, slots_.dev_block_tables, slots_.max_pages_per_slot,
                                     false, false, head_args, dev_y_final_, 0,
                                     taps ? dev_taps_ : nullptr, tree ? dev_tree_spec_ : nullptr);
                    });
                    cuda::sync_setup(stream);
                });
            };
            const nn::HeadSamplePath fast_path = fast ? nn::HeadSamplePath::pruned_argmax : nn::HeadSamplePath::dense_logits;
            for (int rows : verify_widths_) {
                solo(rows, false, fast_path, false);
                if (fast) {
                    solo(rows, false, nn::HeadSamplePath::dense_logits, false);
                    if (rows > 1 && rows <= k_max_decode_m && !embed_on_host_) {
                        solo(rows, false, nn::HeadSamplePath::pruned_argmax, true);
                    }
                }
            }
            if (fast && taps && dev_tree_spec_ != nullptr && drafter_->supports_tree_mode()) {
                for (int rows : {8, 12, 16}) {
                    solo(rows, true, nn::HeadSamplePath::pruned_argmax, false);
                }
            }
        });
}

}  // namespace seppia::models::muse_glimmer
