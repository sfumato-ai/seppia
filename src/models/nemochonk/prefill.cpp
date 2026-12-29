#include "models/nemochonk/internal.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/l2_window.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/reclaim.h"
#include "weights/layout.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

bool wants_sparse_dsa(int total_ctx_tokens, const ModelConfig& m) noexcept {
    return total_ctx_tokens > m.indexer_budget;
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
    const std::size_t row_bytes = checked::mul(checked::narrow<std::size_t>(hidden), sizeof(uint16_t));
    Bump pb;
    PrefillIoLayout l{};
    l.tok_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), sizeof(int32_t)));
    l.emb_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.y_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.brk_off = weights::bump_offset(pb, row_bytes);
    l.end_off = weights::bump_offset(pb, row_bytes);
    l.st_off = weights::bump_offset(pb, 2u * sizeof(int32_t));
    l.total_bytes = pb.offset;
    return l;
}

struct PassMoeLayout {
    std::size_t x_lat_off = 0;
    std::size_t lat_out_off = 0;
    std::size_t idx_off = 0;
    std::size_t wts_off = 0;
    std::size_t total_bytes = 0;
};

PassMoeLayout layout_pass_moe(int span_tokens, int moe_latent_dim, int top_k) {
    Bump pb;
    PassMoeLayout layout{};
    const auto token_count = checked::narrow<std::size_t>(span_tokens);
    const auto latent_dim = checked::narrow<std::size_t>(moe_latent_dim);
    const auto k_count = checked::narrow<std::size_t>(top_k);
    layout.x_lat_off =
        weights::bump_offset(pb, checked::mul(checked::mul(token_count, latent_dim), sizeof(uint16_t)));
    layout.lat_out_off =
        weights::bump_offset(pb, checked::mul(checked::mul(token_count, latent_dim), sizeof(float)));
    layout.idx_off =
        weights::bump_offset(pb, checked::mul(checked::mul(token_count, k_count), sizeof(int32_t)));
    layout.wts_off =
        weights::bump_offset(pb, checked::mul(checked::mul(token_count, k_count), sizeof(float)));
    layout.total_bytes = pb.offset;
    return layout;
}

std::size_t moe_span_bytes_per_token(const ArchConfig& arch, const ModelConfig& model) noexcept {
    return static_cast<std::size_t>(arch.moe_latent_dim) * (sizeof(uint16_t) + sizeof(float)) +
           static_cast<std::size_t>(model.top_k) * (sizeof(int32_t) + sizeof(float));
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

std::size_t Model::measure_prefill_scratch_bytes(int target) const {
    const int t = std::max(target, 64);

    std::size_t need = 4096;
    for (int p : nn::prefill_measure_grid(t)) {
        const int probe_pos0 =
            kv::is_sealed(kv_.format) ? std::max(0, std::min(kv_.max_ctx, 16384) - p) : 0;
        for (bool sp : {false, true}) {
            const nn::StepKey key = make_step_key(
                0, 1, k_head_prefill_last, static_cast<uint8_t>(nn::StepKind::linear_decode),
                sp ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0});
            nn::Ctx m = nn::Ctx::measure();
            const_cast<Model*>(this)->emit_step_body(
                m, key, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true, false, nullptr,
                0, state_->dev_logits, nullptr, 0);
            need = std::max(need, m.total_bytes());
        }
    }
    return need;
}

void Model::ensure_prefill_scratch(int chunk_tokens) {
    if (chunk_tokens <= state_->prefill_scratch_hwm && state_->prefill_scratch.data() != nullptr &&
        state_->prefill_io_arena.data() != nullptr) {
        return;
    }
    const int target = std::max(chunk_tokens, 64);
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

PrefillOut Model::prefill(const PrefillRequest& req, spec::Drafter* drafter) {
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
    auto make_reclaim_targets = [&](bool allow_moe_lend, bool allow_release_scratch) {
        ReclaimTargets targets{};
        targets.stream = s;
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.mode =
            cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        targets.reservoir = &kv_.reservoir;
        if (allow_release_scratch) {
            targets.scratch_arenas = {&state_->prefill_scratch, &state_->prefill_io_arena,
                                      &state_->prefill_taps_arena, nullptr};
        }
        if (allow_moe_lend) {
            targets.moe_cache = &weights_->moe_cache;
            targets.spill_moe = weights_->spill_moe.get();
            targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
        }
        targets.model = this;
        targets.drafter = drafter_;
        return targets;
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
        const std::size_t vis_need = vision_encode_scratch_bytes(active_imgs);
        vis_loan = reclaim_vram(make_reclaim_targets(true, true), vis_need);
        if (state_->prefill_io_arena.capacity_bytes() == 0) {
            release_prefill_scratch(*state_);
        }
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
                ? (static_cast<std::size_t>(std::max(chunk, 1)) *
                   static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(model_.hidden) *
                   sizeof(uint16_t))
                : std::size_t{0};
        return PrefillArenaDemand{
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
        staged_chunk_cap = std::min(
            kv_.max_ctx, std::max(staged_chunk_cap, k_spill_staged_prefill_chunk_tokens));
    }
    VramLoan scratch_loan;
    SpillMoe::PrefillScope spill_guard;
    struct ClearSpillPrefill {
        State* st = nullptr;
        Stream stream = nullptr;
        bool release_scratch = false;
        ~ClearSpillPrefill() noexcept {
            if (st == nullptr) return;
            st->active_spill_prefill = nullptr;
            if (release_scratch &&
                (st->prefill_scratch.capacity_bytes() > 0 ||
                 st->prefill_io_arena.capacity_bytes() > 0 ||
                 st->prefill_taps_arena.capacity_bytes() > 0)) {
                cuda::drain_teardown(stream);
                release_prefill_scratch(*st);
            }
        }
    } clear_spill_prefill{state_.get(), s, weights_->spill_moe != nullptr};
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * static_cast<std::size_t>(model_.hidden) *
            sizeof(float);
        const std::size_t taps_bytes_per_tok =
            capture_dflash_taps
                ? (static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(model_.hidden) *
                   sizeof(uint16_t))
                : 0u;
        const std::size_t base_moe_span_bytes_per_tok =
            moe_span_bytes_per_token(weights_->arch, model_);

        bool pre_reclaimed = false;
        int est_chunk = std::min(n_tok, staged_chunk_cap);
        while (true) {
            const std::size_t state_bytes_per_tok =
                stream_bytes_per_tok + taps_bytes_per_tok +
                (n_tok > est_chunk ? base_moe_span_bytes_per_tok : std::size_t{0});
            const std::size_t need_extra = prefill_arena_reclaim_bytes(prefill_demand(est_chunk));
            if (!pre_reclaimed && need_extra > 0) {
                ReclaimTargets pre_targets = make_reclaim_targets(false, false);
                pre_targets.mode = ReclaimMode::advisory;
                const VramLoan pre_reclaim_loan = reclaim_vram(pre_targets, need_extra);
                SEPPIA_CHECK(!pre_reclaim_loan.is_armed(),
                             "nemochonk::prefill: unexpected MoE loan before start_prefill");
                pre_reclaimed = true;
            }
            spill_guard = weights_->spill_moe->start_prefill(n_tok, need_extra, s, est_chunk,
                                                             state_bytes_per_tok);
            if (spill_guard.is_staged() || est_chunk <= 512 ||
                n_tok <= weights_->spill_moe->crossover_tokens()) {
                staged_chunk_cap = est_chunk;
                break;
            }
            est_chunk = std::max(512, est_chunk / 2);
        }
        state_->active_spill_prefill = &spill_guard;
    }

    if (!req.page_ids.empty()) {
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table =
        (state_->batch_pool_initialized &&
         !slots_.host_slot_pages[static_cast<std::size_t>(slot_id)].empty())
            ? (slots_.dev_block_tables +
               static_cast<int64_t>(slot_id) * slots_.max_pages_per_slot)
            : nullptr;
    const int max_pages = block_table != nullptr ? slots_.max_pages_per_slot : 0;

    const bool unstaged_spill = (weights_->spill_moe != nullptr && !spill_guard.is_staged());
    const int effective_profile_cap =
        (weights_->spill_moe != nullptr && spill_guard.is_staged())
            ? std::max(64, staged_chunk_cap)
            : std::max(64, cfg_.profile.prefill_chunk_tokens);
    const int base_chunk_cap = effective_profile_cap;
    const int cur_ceiling = state_->prefill_chunk_ceiling.load(std::memory_order_acquire);
    const PrefillChunkDecision chunk_dec = resolve_prefill_chunk_decision(
        effective_profile_cap, base_chunk_cap, cur_ceiling, unstaged_spill,
        k_spill_max_decode_rows);
    if (chunk_dec.updated_ceiling != cur_ceiling) {
        state_->prefill_chunk_ceiling.store(chunk_dec.updated_ceiling, std::memory_order_release);
    }
    const int chunk_cap = chunk_dec.exec_chunk_cap;
    const int exec_chunk = std::min(n_tok, chunk_cap);
    const std::size_t scratch_reclaim = prefill_arena_reclaim_bytes(prefill_demand(exec_chunk));
    if (scratch_reclaim > 0 && !spill_guard.is_staged()) {
        ReclaimTargets scratch_targets{};
        scratch_targets.stream = s;
        scratch_targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        scratch_targets.mode =
            cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        scratch_targets.reservoir = &kv_.reservoir;
        scratch_targets.moe_cache = &weights_->moe_cache;
        scratch_targets.spill_moe = weights_->spill_moe.get();
        scratch_targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
        scratch_targets.model = this;
        scratch_targets.drafter = drafter_;
        scratch_loan = reclaim_vram(scratch_targets, scratch_reclaim);
    }
    ensure_prefill_scratch(exec_chunk);
    if (capture_dflash_taps) {
        ensure_prefill_taps_cap(exec_chunk);
    }

    if (!active_imgs.empty()) {
        state_->host_special_ids_pinned[0] = weights_->arch.vision.image_break_id;
        state_->host_special_ids_pinned[1] = weights_->arch.vision.image_end_id;
        CUDA_CHECK(cudaMemcpyAsync(state_->vision_special_tok_dev, state_->host_special_ids_pinned,
                                   2u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), s);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        if (weights_->embed_on_host) {
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward_host(
                c, std::span<const int32_t>(state_->host_special_ids_pinned + 1, 1),
                nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        } else {
            emb.forward(c, state_->vision_special_tok_dev, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_break_emb_dev, 1, model_.hidden});
            emb.forward(c, state_->vision_special_tok_dev + 1, 1,
                        nn::Tensor<__nv_bfloat16>{state_->vision_end_emb_dev, 1, model_.hidden});
        }
    }

    const bool capture_mtp_h =
        !capture_dflash_taps && ((drafter != nullptr && drafter->has_taps()) || req.record_taps);
    int32_t* const chunk_tok_dev = state_->prefill_tok_dev;
    __nv_bfloat16* const chunk_emb_dev = state_->prefill_emb_dev;
    __nv_bfloat16* const chunk_y_dev = state_->prefill_y_dev;

    float* const slot_logits_dst =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;

    auto embed_chunk = [&](std::span<const int32_t> chunk_host, int pos0,
                           nn::Tensor<__nv_bfloat16> dst_emb) {
        const int cur = static_cast<int>(chunk_host.size());
        nn::Ctx ec = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        if (weights_->embed_on_host) {
            embed_tokens_to_bf16(ec, nullptr, chunk_host, cur, dst_emb);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, chunk_host.data(),
                                       static_cast<std::size_t>(cur) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            embed_tokens_to_bf16(ec, chunk_tok_dev, {}, cur, dst_emb);
        }
        for (std::size_t ii = 0; ii < active_imgs.size(); ++ii) {
            const PromptImage& pi = active_imgs[ii];
            const vision::EncodedImage& ev = enc_imgs[ii];
            const int img_begin = pi.token_pos;
            const int img_end = pi.token_pos + ev.total_tokens;
            const int ov_begin = std::max(pos0, img_begin);
            const int ov_end = std::min(pos0 + cur, img_end);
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
        if (capture_dflash_taps) {
            const auto* taps_u16 = reinterpret_cast<const uint16_t*>(taps_dev);
            if (drafter != nullptr) {
                if (slot_id == 0) {
                    drafter->note_prompt(chunk_host, taps_u16, pos0, s);
                } else {
                    drafter->observe_slot(slot_id, pos0, chunk_host, taps_u16, s);
                }
            }
        } else if (capture_mtp_h) {
            const auto* y_u16 = reinterpret_cast<const uint16_t*>(y_dev);
            if (drafter != nullptr) {
                if (slot_id == 0) {
                    drafter->note_prompt(chunk_host, y_u16, pos0, s);
                } else {
                    drafter->observe_slot(slot_id, pos0, chunk_host, y_u16, s);
                }
            }
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
            const __nv_bfloat16* last_h =
                y_dev + static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(model_.hidden);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->prev_chunk_last_h +
                    static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(model_.hidden),
                last_h, row_bytes, cudaMemcpyDeviceToDevice, s));
            state_->prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = pos0 + cur - 1;
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_y_final, last_h, row_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        } else if (drafter != nullptr) {
            if (slot_id == 0) {
                drafter->note_prompt(chunk_host, nullptr, pos0, s);
            } else {
                drafter->observe_slot(slot_id, pos0, chunk_host, nullptr, s);
            }
        }
    };

    const bool can_multi_chunk_spilled =
        weights_->moe_host_layers > 0 && n_tok > chunk_cap &&
        (weights_->spill_moe == nullptr || spill_guard.is_staged());
    if (can_multi_chunk_spilled) {
        const int dim = model_.hidden;
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * static_cast<std::size_t>(dim) *
            sizeof(float);
        const std::size_t taps_bytes_per_tok =
            capture_dflash_taps
                ? (static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(dim) *
                   sizeof(uint16_t))
                : 0u;
        const bool use_wave_outer_moe_bufs =
            (weights_->spill_moe != nullptr && spill_guard.is_staged());
        const std::size_t moe_span_bytes_per_tok =
            use_wave_outer_moe_bufs ? moe_span_bytes_per_token(weights_->arch, model_)
                                    : std::size_t{0};

        std::size_t avail_span_bytes = 0;
        if (const auto avail =
                cuda::try_available_vram_above_floor(-1, cfg_.inference_vram_floor_bytes())) {
            if (weights_->spill_moe != nullptr && spill_guard.is_staged()) {
                avail_span_bytes = std::min(spill_guard.span_plan().state_bytes, *avail);
            } else {
                avail_span_bytes = *avail / 2u;
            }
        }
        const PrefillSpanPlan span_plan = plan_prefill_span(
            n_tok, chunk_cap, stream_bytes_per_tok + taps_bytes_per_tok + moe_span_bytes_per_tok,
            avail_span_bytes);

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
            cuda::Arena pass_moe_arena;
            __nv_bfloat16* pass_x_lat = nullptr;
            float* pass_lat_out_f32 = nullptr;
            int32_t* pass_idx = nullptr;
            float* pass_wts = nullptr;
            if (use_wave_outer_moe_bufs) {
                const PassMoeLayout moe_layout = layout_pass_moe(
                    span_plan.span_tokens, weights_->arch.moe_latent_dim, model_.top_k);
                pass_moe_arena.resize(moe_layout.total_bytes, s);
                auto* moe_base = static_cast<std::byte*>(pass_moe_arena.data());
                pass_x_lat = reinterpret_cast<__nv_bfloat16*>(moe_base + moe_layout.x_lat_off);
                pass_lat_out_f32 = reinterpret_cast<float*>(moe_base + moe_layout.lat_out_off);
                pass_idx = reinterpret_cast<int32_t*>(moe_base + moe_layout.idx_off);
                pass_wts = reinterpret_cast<float*>(moe_base + moe_layout.wts_off);
            }
            struct DrainBeforeArenaRelease {
                Stream stream = nullptr;
                ~DrainBeforeArenaRelease() noexcept {
                    if (stream != nullptr) cuda::drain_teardown(stream);
                }
            } drain_pass{s};
            auto* pass_streams = static_cast<float*>(pass_streams_arena.data());

            const int n_blocks = static_cast<int>(weights_->layers.size());
            int done = 0;
            while (done < n_tok) {
                if (req.cancel.is_requested()) {
                    out.cancelled = true;
                    out.processed_tokens = done;
                    return out;
                }
                if (done > 0 && weights_->spill_moe != nullptr && spill_guard.is_staged()) {
                    spill_guard.prefetch_pass_start(s);
                }
                const int pass_toks = std::min(n_tok - done, span_plan.span_tokens);
                const int num_chunks = math::ceil_div(pass_toks, chunk_cap);

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int chunk_offset = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                    const int pos0 = req.start_pos + done + chunk_offset;
                    const auto chunk_host = req.tokens.subspan(
                        static_cast<std::size_t>(done + chunk_offset),
                        static_cast<std::size_t>(cur));
                    nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, dim};
                    embed_chunk(chunk_host, pos0, emb_t);
                    float* st_ptr = pass_streams + static_cast<std::size_t>(chunk_offset) *
                                                       static_cast<std::size_t>(model_.hc_count) *
                                                       static_cast<std::size_t>(dim);
                    kernels::wide_res_init(emb_t.data, st_ptr, cur, dim, s);
                }

                for (int b = 0; b < n_blocks; ++b) {
                    if (req.cancel.is_requested()) {
                        out.cancelled = true;
                        out.processed_tokens = done;
                        return out;
                    }
                    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(b)];
                    if (use_wave_outer_moe_bufs && num_chunks >= 2 && lw.ffn == FfnKind::moe &&
                        lw.moe.spill_index >= 0 && lw.moe.expert_lora.empty()) {
                        const weights::PrefillMissStage spill_stage =
                            spill_guard.stage_layer(lw.moe.spill_index, s);
                        if (spill_stage.wave_count > 1 && spill_stage.waves != nullptr) {
                            const ArchConfig& arch = weights_->arch;
                            const auto lat_dim = static_cast<std::size_t>(arch.moe_latent_dim);
                            const auto top_k = static_cast<std::size_t>(model_.top_k);
                            const seppia::kernels::moe::Shape mshape = make_latent_moe_shape(arch, model_);
                            const seppia::kernels::moe::Workspace moe_workspace{
                                state_->moe_scratch, state_->moe_scratch_bytes,
                                state_->moe_counters, state_->moe_counter_bytes};
                            auto make_chunk_ctx = [&] {
                                return nn::Ctx::over(
                                    state_->prefill_scratch.data(),
                                    state_->prefill_scratch.capacity_bytes(), s, {},
                                    {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
                            };
                            const nn::MoE moe =
                                make_latent_moe(lw.moe, mshape, facts(), paths(), model_);
                            const bool pre_moe_shortcut = arch.shortcut_moe_pos1;

                            struct ChunkSlice {
                                int rows;
                                int pos0;
                                nn::Tensor<float> streams;
                                nn::Tensor<__nv_bfloat16> x_lat;
                                int32_t* idx;
                                float* wts;
                                float* lat_out;
                                __nv_bfloat16* taps;
                            };
                            auto slice_chunk = [&](int chunk_index) {
                                const int chunk_offset = chunk_index * chunk_cap;
                                const int rows = std::min(chunk_cap, pass_toks - chunk_offset);
                                const auto offset_u = static_cast<std::size_t>(chunk_offset);
                                float* streams_ptr =
                                    pass_streams + offset_u *
                                                       static_cast<std::size_t>(model_.hc_count) *
                                                       static_cast<std::size_t>(dim);
                                __nv_bfloat16* const chunk_taps =
                                    pass_taps != nullptr
                                        ? (pass_taps + offset_u *
                                                           static_cast<std::size_t>(num_taps_) *
                                                           static_cast<std::size_t>(dim))
                                        : nullptr;
                                return ChunkSlice{
                                    rows,
                                    req.start_pos + done + chunk_offset,
                                    {streams_ptr, rows * model_.hc_count, dim},
                                    {pass_x_lat + offset_u * lat_dim, rows, arch.moe_latent_dim},
                                    pass_idx + offset_u * top_k,
                                    pass_wts + offset_u * top_k,
                                    pass_lat_out_f32 + offset_u * lat_dim,
                                    chunk_taps,
                                };
                            };

                            for (int chunk_index = 0; chunk_index < num_chunks; ++chunk_index) {
                                const auto slice = slice_chunk(chunk_index);
                                nn::Ctx chunk_ctx = make_chunk_ctx();
                                auto x_mixer = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto mixer_out = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto x_ffn = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto x_moe_pre = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                const kernels::WideResOutSpec o0{
                                    .read_w3 = lw.hc_attn.read,
                                    .norm_w = lw.attn_norm,
                                    .out_bf16 = x_mixer.data,
                                };
                                if (pre_moe_shortcut) {
                                    const kernels::WideResOutSpec o1{
                                        .read_w3 = lw.hc_moe_read,
                                        .norm_w = lw.ffn_pre_exp_norm,
                                        .out_bf16 = x_moe_pre.data,
                                    };
                                    kernels::wide_res_read_norm_dual(
                                        slice.streams.data, o0, o1, slice.rows, dim, model_.rms_norm_eps,
                                        s, false, false);
                                } else {
                                    kernels::wide_res_read_norm(
                                        slice.streams.data, o0.read_w3, o0.norm_w, o0.out_bf16, slice.rows,
                                        dim, model_.rms_norm_eps, s, nullptr, nullptr, false, false,
                                        false);
                                }
                                {
                                    auto mixer_sc = chunk_ctx.scope();
                                    if (lw.mixer == MixerKind::gdp) {
                                        run_gdp_block(chunk_ctx, lw, x_mixer, mixer_out, slice.rows, true,
                                                      false, nullptr, 1, slot_id);
                                    } else {
                                        run_dsa_block(chunk_ctx, lw, x_mixer, mixer_out, slice.rows, slice.pos0,
                                                      nullptr, true,
                                                      wants_sparse_dsa(slice.pos0 + slice.rows, model_),
                                                      block_table, max_pages, nullptr, 1, slot_id);
                                    }
                                }
                                const kernels::WideResOutSpec ffn_o0{
                                    .read_w3 = lw.hc_ffn.read,
                                    .norm_w = lw.ffn_norm,
                                    .out_bf16 = x_ffn.data,
                                };
                                kernels::wide_res_write_mix_read_norm(
                                    slice.streams.data, lw.hc_attn.mix, lw.hc_attn.write,
                                    mixer_out.data, nullptr, nullptr, ffn_o0, nullptr, slice.rows, dim,
                                    model_.rms_norm_eps, s, false, false);
                                const nn::Tensor<const __nv_bfloat16> x_routed =
                                    pre_moe_shortcut ? x_moe_pre : x_ffn;
                                nn::Linear{lw.moe.latent_down, nullptr, &facts(), &paths()}.forward(
                                    chunk_ctx, x_routed, slice.x_lat);
                                {
                                    auto rsc = chunk_ctx.scope();
                                    auto router_logits = chunk_ctx.alloc<float>(slice.rows, model_.experts);
                                    {
                                        auto gsc = chunk_ctx.scope();
                                        auto blas_ws =
                                            chunk_ctx.alloc_ws(seppia::kernels::blas::k_default_workspace_bytes);
                                        seppia::kernels::blas::bf16_gemm(
                                            x_routed.data, model_.hidden, lw.moe.router_w,
                                            model_.hidden, router_logits.data, model_.experts, true,
                                            slice.rows, model_.experts, model_.hidden, blas_ws.data,
                                            blas_ws.bytes, s, paths().prefill_gemm, facts().sms);
                                    }
                                    seppia::kernels::moe::topk(router_logits.data, lw.moe.router_bias,
                                                       slice.rows, slice.idx, slice.wts, nullptr, s, mshape,
                                                       model_.router_score,
                                                       model_.routed_scaling_factor, nullptr,
                                                       nullptr);
                                }
                                if (state_->active_spill_prefill != nullptr) {
                                    state_->active_spill_prefill->record_pe128(
                                        lw.moe.spill_index, slice.rows, slice.idx, s);
                                }
                                moe.prefill_staged_wave_chunk(
                                    chunk_ctx,
                                    {slice.x_lat.data, slice.rows, arch.moe_latent_dim},
                                    slice.idx, slice.wts, lw.moe.experts, spill_stage.slot_table_dev, 0,
                                    std::numeric_limits<int>::max(), true, slice.lat_out, moe_workspace,
                                    spill_stage);
                            }

                            for (int w = 0; w < spill_stage.wave_count; ++w) {
                                if (req.cancel.is_requested()) {
                                    out.cancelled = true;
                                    out.processed_tokens = done;
                                    return out;
                                }
                                const weights::Expert wave_experts =
                                    spill_stage.waves->prepare_wave(w, s);
                                const int slot_begin = w * spill_stage.wave_slots;
                                const int slot_end = slot_begin + spill_stage.wave_slots;
                                for (int chunk_index = 0; chunk_index < num_chunks; ++chunk_index) {
                                    const auto slice = slice_chunk(chunk_index);
                                    nn::Ctx chunk_ctx = make_chunk_ctx();
                                    moe.prefill_staged_wave_chunk(
                                        chunk_ctx,
                                        {slice.x_lat.data, slice.rows, arch.moe_latent_dim},
                                        slice.idx, slice.wts, wave_experts, spill_stage.miss_slot_map_dev,
                                        slot_begin, slot_end, false, slice.lat_out, moe_workspace, spill_stage);
                                }
                                spill_stage.waves->finish_wave(w, s);
                            }

                            const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(b);
                            const float* steer_f32 =
                                mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
                            const int tap_slot =
                                (num_taps_ > 0 && b < static_cast<int>(tap_slot_.size()))
                                    ? tap_slot_[static_cast<std::size_t>(b)]
                                    : -1;
                            const float* const tap_read_w3 =
                                (b + 1 < n_blocks)
                                    ? weights_->layers[static_cast<std::size_t>(b + 1)].hc_attn.read
                                    : weights_->hc_head_read;
                            for (int chunk_index = 0; chunk_index < num_chunks; ++chunk_index) {
                                const auto slice = slice_chunk(chunk_index);
                                nn::Ctx chunk_ctx = make_chunk_ctx();
                                auto x_ffn = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto ffn_out = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto moe_routed_out = chunk_ctx.alloc<__nv_bfloat16>(slice.rows, dim);
                                auto lat_norm = chunk_ctx.alloc<__nv_bfloat16>(slice.rows,
                                                                        arch.moe_latent_dim);
                                seppia::kernels::norm::rms_norm(slice.lat_out, lw.moe.routed_norm, slice.rows,
                                                        arch.moe_latent_dim, model_.rms_norm_eps,
                                                        lat_norm.data, s);
                                nn::Linear{lw.moe.latent_up, nullptr, &facts(), &paths()}.forward(
                                    chunk_ctx, lat_norm, moe_routed_out);
                                kernels::wide_res_read_norm(
                                    slice.streams.data, lw.hc_ffn.read, lw.ffn_norm, x_ffn.data,
                                    slice.rows, dim, model_.rms_norm_eps, s, nullptr, nullptr, false,
                                    false, false);
                                run_sqrelu_mlp(chunk_ctx, lw.moe.shared_w1, lw.moe.shared_w2,
                                               arch.act_clamp, x_ffn, nullptr, ffn_out, facts(),
                                               paths());
                                kernels::wide_res_write_mix(
                                    slice.streams.data, lw.hc_ffn.mix, lw.hc_ffn.write, ffn_out.data,
                                    moe_routed_out.data, slice.rows, dim, s, steer_f32, false);
                                if (slice.taps != nullptr && tap_slot >= 0) {
                                    void* const tap_ptr = static_cast<void*>(
                                        slice.taps + static_cast<std::size_t>(tap_slot) *
                                                      static_cast<std::size_t>(dim));
                                    kernels::wide_res_read_bf16(slice.streams.data, tap_read_w3,
                                                                   tap_ptr, num_taps_ * dim, slice.rows,
                                                                   dim, s, false);
                                }
                            }
                            continue;
                        }
                    }
                    for (int ci = 0; ci < num_chunks; ++ci) {
                        const int chunk_offset = ci * chunk_cap;
                        const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                        const int pos0 = req.start_pos + done + chunk_offset;
                        const bool sparse = wants_sparse_dsa(pos0 + cur, model_);
                        float* st_ptr =
                            pass_streams + static_cast<std::size_t>(chunk_offset) *
                                               static_cast<std::size_t>(model_.hc_count) *
                                               static_cast<std::size_t>(dim);

                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s, {},
                                                   {state_->q8_workspace.data(),
                                                    state_->q8_workspace.bytes()});
                        nn::Tensor<float> streams_t{st_ptr, cur * model_.hc_count, dim};
                        auto x_mixer = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto mixer_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto x_ffn = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto x_moe_pre = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto ffn_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        auto moe_routed_out = pc.alloc<__nv_bfloat16>(cur, dim);
                        __nv_bfloat16* const chunk_taps =
                            pass_taps != nullptr
                                ? (pass_taps + static_cast<std::size_t>(chunk_offset) *
                                                   static_cast<std::size_t>(num_taps_) *
                                                   static_cast<std::size_t>(dim))
                                : nullptr;
                        emit_transformer_block(pc, b, streams_t, x_mixer, mixer_out, x_ffn,
                                               x_moe_pre, ffn_out, moe_routed_out, cur, pos0,
                                               nullptr, true, false, sparse, block_table, max_pages,
                                               nullptr, 1, slot_id, false, nullptr, nullptr, {},
                                               chunk_taps, nullptr);
                    }
                }

                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int chunk_offset = ci * chunk_cap;
                    const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                    const int pos0 = req.start_pos + done + chunk_offset;
                    const bool is_last = (done + chunk_offset + cur == n_tok);
                    float* st_ptr =
                        pass_streams + static_cast<std::size_t>(chunk_offset) *
                                           static_cast<std::size_t>(model_.hc_count) *
                                           static_cast<std::size_t>(dim);
                    kernels::wide_res_read_norm(st_ptr, weights_->hc_head_read,
                                                   weights_->output_norm, chunk_y_dev, cur, dim,
                                                   model_.rms_norm_eps, s);
                    if (is_last && req.wants_logits) {
                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s, {},
                                                   {state_->q8_workspace.data(),
                                                    state_->q8_workspace.bytes()});
                        nn::Tensor<const __nv_bfloat16> last_row{
                            chunk_y_dev +
                                static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(dim),
                            1, dim};
                        nn::Tensor<float> lout{slot_logits_dst, 1, model_.vocab_size};
                        make_lm_head().forward(pc, last_row, lout);
                    }
                    const auto chunk_host = req.tokens.subspan(
                        static_cast<std::size_t>(done + chunk_offset),
                        static_cast<std::size_t>(cur));
                    const __nv_bfloat16* const chunk_taps =
                        pass_taps != nullptr
                            ? (pass_taps + static_cast<std::size_t>(chunk_offset) *
                                               static_cast<std::size_t>(num_taps_) *
                                               static_cast<std::size_t>(dim))
                            : nullptr;
                    finish_chunk_taps(chunk_host, pos0, is_last, chunk_y_dev, chunk_taps);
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

        const std::span<const int32_t> chunk_host =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(cur));
        const __nv_bfloat16* emb_override = nullptr;

        if (!req.images.empty() || weights_->embed_on_host) {
            nn::Tensor<__nv_bfloat16> emb_t{chunk_emb_dev, cur, model_.hidden};
            embed_chunk(chunk_host, pos0, emb_t);
            emb_override = emb_t.data;
        } else {
            const int32_t* src_toks = chunk_host.data();
            if (cur <= k_max_step_rows && state_->host_batch_tokens_pinned != nullptr) {
                std::copy_n(chunk_host.data(), cur, state_->host_batch_tokens_pinned);
                src_toks = state_->host_batch_tokens_pinned;
            }
            CUDA_CHECK(cudaMemcpyAsync(chunk_tok_dev, src_toks,
                                       static_cast<std::size_t>(cur) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
        }

        const uint8_t flags =
            (block_table != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
            (wants_sparse_dsa(pos0 + cur, model_) ? static_cast<uint8_t>(k_step_sparse_dsa)
                                                  : uint8_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
            (capture_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0});
        const nn::StepKey key =
            make_step_key(0, 1, (is_last && req.wants_logits) ? k_head_prefill_last : k_head_none,
                          static_cast<uint8_t>(nn::StepKind::linear_decode), flags);

        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s, {},
                                   {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_guard.is_staged();
        {
            models::SpillWindow spill_win(spill_decode_chunk ? weights_->spill_moe.get() : nullptr, s);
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
    return out;
}

}  // namespace seppia::models::nemochonk
