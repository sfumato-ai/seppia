#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/norm/norm.h"
#include "mem/admission.h"
#include "models/common/reclaim.h"
#include "nn/attn.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "weights/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

nn::GqaLayerWeights make_gqa_weights(const BlockWeights& blk) noexcept {
    return nn::GqaLayerWeights{
        .qkv = blk.qkvg,
        .q = blk.w_q,
        .k = blk.w_k,
        .v = blk.w_v,
        .gate = blk.w_gate,
        .o = blk.o_proj,
    };
}

void splice_encoded_images_into_chunk(std::span<const PromptImage> active_images,
                                      std::span<const vision::EncodedImage> encoded_imgs, int pos0,
                                      int chunk_len, void* dst_dev, int hidden, Stream stream) {
    const int c1 = pos0 + chunk_len;
    const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    auto* dst_base = static_cast<std::byte*>(dst_dev);
    for (std::size_t ii = 0; ii < active_images.size(); ++ii) {
        const int img_begin = active_images[ii].token_pos;
        const int img_end = img_begin + encoded_imgs[ii].total_tokens;
        const int ov_begin = std::max(pos0, img_begin);
        const int ov_end = std::min(c1, img_end);
        if (ov_begin < ov_end) {
            const std::size_t copy_rows = static_cast<std::size_t>(ov_end - ov_begin);
            const std::size_t src_row = static_cast<std::size_t>(ov_begin - img_begin);
            const std::size_t dst_row = static_cast<std::size_t>(ov_begin - pos0);
            CUDA_CHECK(cudaMemcpyAsync(
                dst_base + dst_row * row_bytes,
                static_cast<const std::byte*>(encoded_imgs[ii].embeddings.data()) +
                    src_row * row_bytes,
                copy_rows * row_bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }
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
                         const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                         bool is_prefill, bool defer_swa, const int32_t* block_table, int max_pages,
                         bool skip_head, bool prefill_last, const LmHeadEmitArgs& head_args,
                         __nv_bfloat16* y_final_out, int slot_id, __nv_bfloat16* taps_out,
                         const seppia::kernels::TreeSpec* tree_spec_dev,
                         bool embed_already_normed) const {
    auto outer = c.scope();
    const int hidden = arch_.hidden;
    const int q_dim = arch_.q_dim();
    const int kv_dim = arch_.kv_dim();
    const seppia::kernels::attn::GqaShape gqa_shape = make_gqa_shape(arch_);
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

    const bool use_fused_sandwich =
        !edit_plan_.is_active() && hidden <= 8192 && ((hidden & 3) == 0);
    if (use_fused_sandwich && arch_.num_layers > 0) {
        nn::Tensor<const __nv_bfloat16> h0_view{h.data, rows, hidden};
        nn::Tensor<__nv_bfloat16> xn0_view{x_norm.data, rows, hidden};
        nn::RmsNorm<Bf16, float>{blocks_[0].attn_norm, arch_.rms_norm_eps}.forward(
            c, h0_view, xn0_view);
    }

    auto step_chunk_rows = [&](const weights::Dense& w, int cur_rows) noexcept -> int {
        return (!is_prefill && cur_rows > seppia::kernels::dense::k_mx_mma_max_m &&
                cur_rows <= 64 && w.format == weights::QuantFormat::nvfp4)
                   ? seppia::kernels::dense::k_mx_mma_max_m
                   : 4096;
    };

    auto stash_swa_kv = [&](std::size_t si, const Bf16* k_data, const Bf16* v_data,
                            int count_rows) {
        const std::size_t kv_bytes = static_cast<std::size_t>(count_rows) *
                                     static_cast<std::size_t>(kv_dim) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(swa_k_stash_[si], k_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
        CUDA_CHECK(cudaMemcpyAsync(swa_v_stash_[si], v_data, kv_bytes, cudaMemcpyDeviceToDevice,
                                   c.stream));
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

            const nn::GqaLayerWeights gw = make_gqa_weights(blk);
            nn::GqaLayerArgs ga{
                .facts = &facts(),
                .paths = &paths(),
                .shape = gqa_shape,
                .rms_norm_eps = arch_.rms_norm_eps,
                .gate_layout = nn::GqaGateLayout::separate,
                .rope =
                    {
                        .theta = blk.rope_theta,
                        .rotary_dim = arch_.head_dim,
                        .qk_scale_factor = arch_.qk_scale_factor,
                        .kind = arch_.rope_kind,
                        .apply_rope = blk.is_sliding,
                    },
                .x_norm = xn_view,
                .h = {h.data, active_rows, hidden},
                .o_out = {sub_out.data, active_rows, hidden},
                .phase = is_prefill ? nn::GqaPhase::prefill : nn::GqaPhase::decode,
                .tail = skip_last_tail ? nn::GqaTail::skip_last
                                       : (can_crop_last ? nn::GqaTail::crop_last
                                                        : nn::GqaTail::full),
                .q8_in = nn::Q8Input::none,
                .allow_direct_kv_store = true,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .kv_len = pos0 + active_rows,
                .slot_id = slot_id,
                .block_table = block_table,
                .max_pages = max_pages,
                .slots_dev = slots_dev,
                .bucket_slots = bucket_slots,
                .slot_trees_dev = is_batched ? tree_spec_dev : nullptr,
                .solo_tree_spec = !is_batched ? tree_spec_dev : nullptr,
                .active_rows_out = &active_rows,
                .cropped_last_out = &cropped_last,
            };

            if (!blk.is_sliding) {
                const auto fi = static_cast<std::size_t>(blk.full_idx);
                ga.kv = nn::GqaKvTarget{
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_sink = kv_.k_sink_ptrs[fi],
                    .v_sink = kv_.v_sink_ptrs[fi],
                    .k_win = kv_.k_win_ptrs[fi],
                    .v_win = kv_.v_win_ptrs[fi],
                    .seal_kv_stash = kv::is_sealed(kv_.format) ? seal_kv_stash_[fi] : nullptr,
                    .format = kv_.format,
                    .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
                    .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
                    .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
                    .sink_slot_stride_bytes = static_cast<int64_t>(kv_.sink_slot_stride_bytes),
                    .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
                    .max_ctx_tokens = kv_.max_ctx,
                    .mapped_ctx_tokens = kv_.mapped_ctx > 0 ? kv_.mapped_ctx : (pos0 + active_rows),
                };
                nn::run_gqa_layer(c, gw, ga);
                if (skip_last_tail) return;
            } else {
                const auto si = static_cast<std::size_t>(blk.swa_idx);
                const int win = arch_.sliding_window_tokens;
                const nn::GqaQkvProjOut qkv = nn::project_gqa_qkv(c, gw, ga, true);
                if (skip_last_tail) {
                    if (!c.is_measuring()) {
                        auto* const k_ring_slot =
                            static_cast<std::byte*>(swa_k_ring_[si]) +
                            static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                        auto* const v_ring_slot =
                            static_cast<std::byte*>(swa_v_ring_[si]) +
                            static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                        kernels::swa_ring_commit_range(
                            qkv.k.as<const __nv_bfloat16>(), qkv.v.as<const __nv_bfloat16>(),
                            k_ring_slot, v_ring_slot, pos0, pos_dev, active_rows, nullptr, win,
                            arch_.kv_heads, arch_.head_dim, c.stream);
                    }
                    return;
                }

                auto attn_out = c.alloc<Bf16>(active_rows, q_dim);
                if (is_batched) {
                    if (!c.is_measuring()) {
                        if (defer_swa) {
                            stash_swa_kv(si, qkv.k.data, qkv.v.data, active_rows);
                        } else {
                            kernels::swa_ring_write_slots(
                                qkv.k.as<const __nv_bfloat16>(), qkv.v.as<const __nv_bfloat16>(),
                                swa_k_ring_[si], swa_v_ring_[si], swa_ring_slot_stride_bytes_,
                                slots_dev, bucket_slots, active_rows, win, arch_.kv_heads,
                                arch_.head_dim, c.stream);
                        }
                    }
                    nn::run_gqa_swa_attn(c, qkv, ga,
                                         {.k_cache = swa_k_ring_[si],
                                          .v_cache = swa_v_ring_[si],
                                          .k_win = defer_swa ? qkv.k.data : nullptr,
                                          .v_win = defer_swa ? qkv.v.data : nullptr,
                                          .window_tokens = win,
                                          .ring_slot_stride_bytes = swa_ring_slot_stride_bytes_},
                                         attn_out);
                } else {
                    auto* const k_ring_slot =
                        static_cast<std::byte*>(swa_k_ring_[si]) +
                        static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                    auto* const v_ring_slot =
                        static_cast<std::byte*>(swa_v_ring_[si]) +
                        static_cast<int64_t>(slot_id) * swa_ring_slot_stride_bytes_;
                    if (!is_prefill && active_rows <= seppia::kernels::attn::k_gqa_max_m) {
                        const bool use_overlay = defer_swa || (active_rows > 1);
                        if (!c.is_measuring() && !use_overlay) {
                            kernels::swa_ring_write_one(
                                qkv.k.as<const __nv_bfloat16>(), qkv.v.as<const __nv_bfloat16>(),
                                k_ring_slot, v_ring_slot, pos0, pos_dev, win, arch_.kv_heads,
                                arch_.head_dim, c.stream);
                        }
                        nn::run_gqa_swa_attn(c, qkv, ga,
                                             {.k_cache = k_ring_slot,
                                              .v_cache = v_ring_slot,
                                              .k_win = use_overlay ? qkv.k.data : nullptr,
                                              .v_win = use_overlay ? qkv.v.data : nullptr,
                                              .window_tokens = win},
                                             attn_out);
                        if (!c.is_measuring()) {
                            if (defer_swa) {
                                stash_swa_kv(si, qkv.k.data, qkv.v.data, active_rows);
                            } else if (use_overlay) {
                                kernels::swa_ring_commit_range(
                                    qkv.k.as<const __nv_bfloat16>(),
                                    qkv.v.as<const __nv_bfloat16>(), k_ring_slot, v_ring_slot, pos0,
                                    pos_dev, active_rows, nullptr, win, arch_.kv_heads,
                                    arch_.head_dim, c.stream);
                            }
                        }
                    } else {
                        const int max_tail =
                            (pos_dev != nullptr) ? (win - 1) : std::min(pos0, win - 1);
                        const int stage_rows = max_tail + active_rows;
                        auto k_stage = c.alloc<__nv_bfloat16>(stage_rows, kv_dim);
                        auto v_stage = c.alloc<__nv_bfloat16>(stage_rows, kv_dim);
                        int64_t* const staged_pos =
                            (pos_dev != nullptr) ? dev_swa_staged_pos_ : nullptr;
                        if (!c.is_measuring()) {
                            kernels::swa_ring_stage_tail_and_new(
                                k_ring_slot, v_ring_slot, qkv.k.as<const __nv_bfloat16>(),
                                qkv.v.as<const __nv_bfloat16>(), k_stage.data, v_stage.data, pos0,
                                pos_dev, staged_pos, active_rows, win, arch_.kv_heads,
                                arch_.head_dim, c.stream);
                        }
                        nn::run_gqa_swa_attn(c, qkv, ga,
                                             {.k_cache = k_stage.data,
                                              .v_cache = v_stage.data,
                                              .window_tokens = win,
                                              .staged_pos0 = (pos_dev != nullptr) ? 0 : max_tail,
                                              .staged_pos_dev = staged_pos,
                                              .staged_kv_len = stage_rows,
                                              .use_prefill_kernel = true},
                                             attn_out);
                        if (!c.is_measuring()) {
                            if (defer_swa) {
                                stash_swa_kv(si, qkv.k.data, qkv.v.data, active_rows);
                            } else {
                                kernels::swa_ring_commit_range(
                                    qkv.k.as<const __nv_bfloat16>(),
                                    qkv.v.as<const __nv_bfloat16>(), k_ring_slot, v_ring_slot, pos0,
                                    pos_dev, active_rows, nullptr, win, arch_.kv_heads,
                                    arch_.head_dim, c.stream);
                            }
                        }
                    }
                }
                nn::finish_gqa_o_proj(c, gw, ga, attn_out, false);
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

            nn::RmsNorm<Bf16, float>{blk.ffn_norm, arch_.rms_norm_eps}.forward(c, h_act, xn_act);
            mlp_run.forward(c, xn_act, sub_act);
            nn::RmsNorm<Bf16, float>{blk.post_ffn_norm, arch_.post_norm_eps}.forward(
                c, sub_act, sub_act);
            if (!c.is_measuring()) {
                const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(l);
                if (mlp_edit.is_active()) {
                    kernels::apply_edit_bf16(sub_act.data, active_rows, hidden, mlp_edit, c.stream);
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
                seppia::kernels::norm::select_row_bf16(h.data, active_rows - 1, hidden, h_last.data,
                                                       c.stream);
            }
            nn::RmsNorm<Bf16, float>{output_norm_, arch_.rms_norm_eps}.forward(c, h_last, y_final);
        } else {
            nn::Tensor<const __nv_bfloat16> h_in{h.data, out_rows, hidden};
            nn::RmsNorm<Bf16, float>{output_norm_, arch_.rms_norm_eps}.forward(c, h_in, y_final);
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
            if (paged && (measure_slots == nullptr || r > batch_logits_rows_)) continue;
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
                (!paged && r > k_max_decode_m && pruned_head_.ready)
                    ? nn::HeadSamplePath::pruned_argmax
                    : nn::HeadSamplePath::dense_logits;
            measure_path(base_path, 1);
            if (pruned_head_.ready &&
                (r == k_max_step_rows || r == seppia::kernels::head::pruned::k_max_batch_rows)) {
                measure_path(nn::HeadSamplePath::pruned_topk, k_graph_top_k);
            }
            if (seppia::kernels::dense::supports_s8tc_q6k_topk(lm_head_, r, k_graph_top_k) &&
                (r == 1 || r == k_max_decode_m || r == k_max_step_rows)) {
                measure_path(nn::HeadSamplePath::s8tc_q6k_topk, k_graph_top_k);
            }
        }
    }
    decode_scratch_min_bytes_ = std::max(decode_scratch_min_bytes_, peak);
    peak = std::max(peak, measure_prefill_scratch_bytes(effective_prefill_chunk_tokens()));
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
    for (int p : nn::prefill_measure_grid(t)) {
        const int probe_pos0 = std::max(0, kv_.max_ctx - p);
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

cuda::GraphOutcome Model::run_or_replay_step(const nn::StepKey& key, bool allow_graph,
                                             bool emit_step_io, FunctionRef<void(nn::Ctx&)> emit) {
    models::StepMetric metric = models::StepMetric::decode;
    if ((key.flags & k_step_batch_tree) != 0) {
        metric = models::StepMetric::batch_tree;
    } else if (key.step_kind == static_cast<uint8_t>(nn::StepKind::wide_verify)) {
        metric = models::StepMetric::spec;
    }
    models::StepLaunch launch{
        .graphs = &step_graphs_,
        .stream = stream_.get(),
        .scratch_ptr = decode_scratch_.data(),
        .scratch_bytes = decode_scratch_.capacity_bytes(),
        .q8_ws = {q8_workspace_.data(), q8_workspace_.bytes()},
        .step_io = emit_step_io
                       ? step_io_.ref(step_in_dev_, static_cast<const StepOutDev*>(nullptr))
                       : models::StepIoRef{},
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .metric = metric,
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "muse_glimmer: step graph capture failed",
    };
    const cuda::GraphOutcome res = models::run_graphed_step(launch, key, emit);
    if (res.status == cuda::GraphReplay::captured) ++step_graph_captures_;
    return res;
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer: init_batch_pool must be called first");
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
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer: init_batch_pool must be called first");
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
    const nn::StepKey key = make_step_key(
        m, 1, nn::HeadSamplePath::dense_logits,
        m > 1 ? nn::StepKind::wide_verify : nn::StepKind::linear_decode, flags);
    const LmHeadEmitArgs head_args{
        .path = nn::HeadSamplePath::dense_logits,
        .logits_dev = dev_logits_,
    };

    const auto emit_step = [&](nn::Ctx& c) {
        forward_step(c, flags, m, cur_pos_, step_in_dev_->pos, step_in_dev_->tokens,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false, false, bt,
                     bt != nullptr ? slots_.max_pages_per_slot : 0, false, false, head_args,
                     dev_y_final_, 0);
    };
    (void)run_or_replay_step(key, true, true, emit_step);
    return dev_logits_;
}

const float* Model::step_logits(std::span<const int32_t> tokens, int pos) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer: init_batch_pool must be called first");
    set_inputs(tokens, pos);
    const float* logits = run_step(static_cast<int>(tokens.size()));
    if (tokens.size() == 1) {
        cur_pos_ = pos + 1;
        if (!slots_.host_slot_pos.empty()) slots_.host_slot_pos[0] = cur_pos_;
    }
    return logits;
}

void Model::prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                    spec::Drafter* drafter) {
    SEPPIA_CHECK(out.size() >= reqs.size(), "muse_glimmer::prefill: output span too small");
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        out[i] = prefill_one(reqs[i], drafter);
    }
}

PrefillOut Model::prefill_one(const PrefillRequest& req, spec::Drafter* drafter) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer: init_batch_pool must be called first");
    PrefillOut out{};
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
        vis_loan = reclaim_vram(
            ReclaimTargets{
                .stream = s,
                .vram_floor_bytes = cfg_.inference_vram_floor_bytes(),
                .mode = cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory,
                .reservoir = &kv_.reservoir,
                .model = this,
            },
            vision_encode_scratch_bytes(active_images));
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
    const int tail_begin = std::max(0, total_prompt - arch_.sliding_window_tokens);
    if (want_taps) ensure_prefill_taps_cap(std::min(n_tok, chunk_sz));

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
                prefill_tok_ring_.upload(
                    prefill_tok_dev_, chunk_toks, s,
                    "muse_glimmer::prefill: token upload fell back to pageable H2D");
                emb.forward(ec, prefill_tok_dev_, len, dst_emb);
            }
            nn::RmsNorm<Bf16, float>{nullptr, arch_.rms_norm_eps}.forward(ec, dst_emb, dst_emb);
            splice_encoded_images_into_chunk(active_images, enc_imgs, c0, len, prefill_emb_dev_,
                                             model_.hidden, s);
            emb_override = prefill_emb_dev_;
            emb_already_normed = true;
        } else if (embed_on_host_) {
            nn::Ctx ec = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
            nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
            emb.forward_host(ec, chunk_toks,
                             nn::Tensor<__nv_bfloat16>{prefill_emb_dev_, len, model_.hidden});
            emb_override = prefill_emb_dev_;
        } else {
            prefill_tok_ring_.upload(
                prefill_tok_dev_, chunk_toks, s,
                "muse_glimmer::prefill: token upload fell back to pageable H2D");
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

        if (want_taps) {
            models::notify_drafter_prefill({
                .drafter = drafter,
                .tokens = chunk_toks,
                .taps_dev = reinterpret_cast<const uint16_t*>(dev_prefill_taps_),
                .tap_row_elems = num_taps_ * model_.hidden,
                .slot_id = slot_id,
                .pos0 = c0,
                .tail_begin = tail_begin,
                .force_slot_api = batch_pool_initialized_,
                .stream = s,
            });
        }
    }

    slots_.host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + n_tok;
    if (slot_id == 0) cur_pos_ = req.start_pos + n_tok;

    out.last_logits_dev = req.wants_logits ? slot_logits : nullptr;
    out.processed_tokens = n_tok;
    return out;
}

void Model::warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                        std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !batch_pool_initialized_) return;
    const bool fast = pruned_head_.ready;
    const bool taps = drafter_ && num_taps_ > 0 && dev_taps_ != nullptr;
    const nn::BatchSpec bspec = batch_spec();
    const bool trees =
        drafter_ && drafter_->caps().supports_tree && bspec.supports_batch_trees;
    const bool has_suffix = models::has_suffix_drafter(cfg_.profile.drafter, drafter_);
    const mem::SoloWideMode solo_wide =
        (drafter_ != nullptr || has_suffix)
            ? mem::plan_solo_wide_mode(
                  drafter_ != nullptr ? drafter_->caps().kind : spec::Kind::suffix, has_suffix,
                  family().caps.max_dflash2_cascade_passes)
            : mem::SoloWideMode::none;
    const int fitted_verify_rows = bspec.max_spec_verify_rows;

    const mem::WarmGraphProfile profile = warm_graph_profile({
        .fast_head = fast,
        .has_drafter = drafter_ != nullptr,
        .record_taps = taps,
        .use_trees = trees,
    });
    const mem::PoolConfig pool_cfg{
        .max_slots = std::max(1, slots_.max_slots),
        .max_spec_verify_rows = fitted_verify_rows,
        .suffix_slots = has_suffix ? 1 : 0,
    };
    const std::size_t need_entries = mem::step_graph_cache_capacity(
        mem::count_warm_graphs(profile, pool_cfg, drafter_ != nullptr,
                               {.embed_on_host = embed_on_host_,
                                .kv_is_sealed = kv::is_sealed(kv_.format),
                                .solo_wide = solo_wide}),
        false);
    if (need_entries > step_graphs_.max_entries()) {
        step_graphs_.set_max_entries(need_entries);
    }

    models::WarmFlags warm_flags = profile.flags;
    if (graphs_enabled_) warm_flags |= models::k_warm_graphs_enabled;
    if (batch_pool_initialized_) warm_flags |= models::k_warm_pool_ready;
    if (has_suffix) warm_flags |= models::k_warm_suffix_burst;

    const models::WarmGraphPlan plan{
        .flags = warm_flags,
        .max_slots = slots_.max_slots,
        .max_verify_rows = fitted_verify_rows,
        .max_decode_m = profile.max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
    };

    const Stream stream = stream_.get();
    const auto extra_warm = [&] {
        const int bucket_cap =
            verify_row_buckets.empty() ? 0 : *std::ranges::max_element(verify_row_buckets);
        const int solo_cap =
            verify_row_buckets.empty() ? 1 : std::max(bucket_cap, slots_.max_slots);
        const SoloWarmConfig solo_cfg{
            .fast_head = fast,
            .has_drafter = drafter_ != nullptr && !verify_row_buckets.empty(),
            .has_taps = taps,
            .supports_tree = drafter_ != nullptr && drafter_->caps().supports_tree &&
                             dev_tree_spec_ != nullptr,
            .embed_on_host = embed_on_host_,
            .kv_is_sealed = kv::is_sealed(kv_.format),
            .verify_cap = solo_cap,
            .max_ctx = kv_.max_ctx,
            .solo_wide = solo_wide,
        };
        const auto run_solo_spec = [&](const SoloWarmSpec& sp) {
            SEPPIA_CHECK(sp.head_path != nn::HeadSamplePath::dense_logits ||
                             sp.rows <= k_max_decode_m,
                         "muse_glimmer::warm_graphs: wide solo dense_logits would overflow "
                         "dev_logits_");
            const uint8_t flags = make_solo_step_flags(true, edit_plan_.is_active(), sp.rows,
                                                       sp.record_taps, sp.is_tree,
                                                       sp.is_device_handoff);
            const nn::StepKey key = make_step_key(
                sp.rows, 1, sp.head_path,
                sp.rows > 1 ? nn::StepKind::wide_verify : nn::StepKind::linear_decode, flags);
            if (step_graphs_.contains(key)) return;
            const LmHeadEmitArgs head_args{
                .path = sp.head_path,
                .top_k = 1,
                .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
                .logits_dev = sp.rows <= k_max_decode_m ? dev_logits_ : nullptr,
                .solo_ids_out = dev_argmax_,
            };
            const auto run_solo = [&](std::span<const int32_t> tokens) {
                set_inputs(tokens, 0);
                if (sp.is_device_handoff) stage_step_in(stream);
                if (embed_on_host_) {
                    auto c = nn::Ctx::over(decode_scratch_.data(),
                                           decode_scratch_.capacity_bytes(), stream);
                    nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
                        c, tokens, {dev_embed_stage_, sp.rows, model_.hidden});
                }
                const auto proposal = seppia::kernels::make_linear_tree_spec(sp.rows);
                if (sp.is_tree) {
                    CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, &proposal, sizeof(proposal),
                                               cudaMemcpyHostToDevice, stream));
                }
                const int32_t* const tok_dev =
                    sp.is_tree ? dev_tree_spec_->tokens : step_in_dev_->tokens;
                const auto emit_solo = [&](nn::Ctx& c) {
                    forward_step(c, flags, sp.rows, 0, step_in_dev_->pos, tok_dev,
                                 embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false,
                                 sp.rows > 1, slots_.dev_block_tables, slots_.max_pages_per_slot,
                                 false, false, head_args, dev_y_final_, 0,
                                 sp.record_taps ? dev_taps_ : nullptr,
                                 sp.is_tree ? dev_tree_spec_ : nullptr);
                };
                (void)run_or_replay_step(key, true, !sp.is_device_handoff, emit_solo);
                cuda::sync_setup(stream);
            };
            prepare_solo(*this, sp.rows, run_solo);
        };
        for_each_solo_warm_spec(solo_cfg, run_solo_spec);
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets,
                                extra_warm);
}

}  // namespace seppia::models::muse_glimmer
