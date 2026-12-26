#include "models/nemochonk/internal.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/l2_window.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "models/common/vram_reclaim.h"
#include "models/common/weight_layout.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
    l.tok_off = model::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), sizeof(int32_t)));
    l.emb_off = model::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.y_off = model::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.brk_off = model::bump_offset(pb, row_bytes);
    l.end_off = model::bump_offset(pb, row_bytes);
    l.st_off = model::bump_offset(pb, 2u * sizeof(int32_t));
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
    PassMoeLayout l{};
    const auto tok = checked::narrow<std::size_t>(span_tokens);
    const auto lat = checked::narrow<std::size_t>(moe_latent_dim);
    const auto tk = checked::narrow<std::size_t>(top_k);
    l.x_lat_off = model::bump_offset(pb, checked::mul(checked::mul(tok, lat), sizeof(uint16_t)));
    l.lat_out_off = model::bump_offset(pb, checked::mul(checked::mul(tok, lat), sizeof(float)));
    l.idx_off = model::bump_offset(pb, checked::mul(checked::mul(tok, tk), sizeof(int32_t)));
    l.wts_off = model::bump_offset(pb, checked::mul(checked::mul(tok, tk), sizeof(float)));
    l.total_bytes = pb.offset;
    return l;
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

std::size_t NemochonkRuntime::measure_prefill_scratch_bytes(int target) const {
    const int t = std::max(target, 64);
    StepGraphKey key{};
    key.bucket_rows = 0;
    key.head_kind = StepHeadKind::prefill_last;
    key.flags = k_step_sparse_dsa;

    std::size_t need = 4096;
    for (int p : nn::prefill_measure_grid(t)) {
        const int probe_pos0 =
            kv::is_sealed(state_->kv_fmt)
                ? std::max(0, std::min(state_->max_ctx, 16384) - p)
                : 0;
        for (bool sp : {false, true}) {
            key.flags = sp ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0};
            nn::Ctx m = nn::Ctx::measure();
            const_cast<NemochonkRuntime*>(this)->emit_step_body(
                m, key, p, probe_pos0, nullptr, nullptr, nullptr, nullptr, 1, true, false, nullptr,
                0, state_->dev_logits, nullptr, 0);
            need = std::max(need, m.total_bytes());
        }
        if (mtp_drafter_ != nullptr) {
            nn::Ctx mm = nn::Ctx::measure();
            mtp_drafter_->emit_single_step(mm, nullptr, nullptr, p, 0, nullptr, true, true, nullptr,
                                           nullptr, nullptr, false);
            need = std::max(need, mm.total_bytes());
        }
    }
    return need;
}

void NemochonkRuntime::ensure_prefill_scratch(int chunk_tokens) {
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

PrefillResult NemochonkRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    PrefillResult out{};
    const int n_tok = static_cast<int>(req.tokens.size());
    if (n_tok <= 0) return out;

    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "nemochonk::prefill: invalid slot_id");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n_tok <= state_->max_ctx,
                 "nemochonk::prefill: prompt exceeds max_ctx_tokens");

    Stream s = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    cuda::L2PersistSuspendGuard l2_suspend(s);
    flush_pending_gdp_if_needed(s);
    VramLoan vis_loan;
    std::vector<EncodedVisionImage> enc_imgs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "nemochonk::prefill: image supplied but vision encoder is not loaded");
        const std::size_t vis_need = vision_encode_scratch_bytes(req.images);
        ReclaimTargets targets{};
        targets.stream = s;
        targets.vram_floor_bytes = cfg_.vram_floor_bytes;
        targets.required_floor = cfg_.required_vram_floor();
        targets.reservoir = &state_->kv_reservoir;
        targets.moe_bank = &weights_->moe_cache;
        targets.spill_moe = weights_->spill_moe.get();
        targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
        targets.clear_caches = [this] {
            invalidate_step_graphs();
            if (drafter_) drafter_->clear_caches();
        };
        targets.release_scratch = [this] { release_prefill_scratch(*state_); };
        vis_loan = reclaim_vram(targets, vis_need);
        VisionScratchGuard vis_guard(vision_.get(), s);
        enc_imgs.reserve(req.images.size());
        for (const PromptImage& img : req.images) {
            if (req.cancel.is_requested()) {
                out.cancelled = true;
                return out;
            }
            SEPPIA_CHECK(img.rgb != nullptr && !img.rgb->empty(),
                         "nemochonk::prefill: empty image payload");
            enc_imgs.push_back(vision_->encode(img.rgb->data(), img.height_px, img.width_px));
        }
    }

    if (req.page_ids.empty()) ensure_mapped_ctx(req.start_pos + n_tok, s);

    const bool capture_dflash_taps = (num_taps_ > 0 && (drafter != nullptr || req.record_taps));
    int staged_chunk_cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    VramLoan scratch_loan;
    SpillMoe::PrefillGuard spill_guard;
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
        const std::size_t cur_scratch = state_->prefill_scratch.capacity_bytes();
        const std::size_t cur_io = state_->prefill_io_arena.capacity_bytes();
        const std::size_t cur_taps = state_->prefill_taps_arena.capacity_bytes();
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hc_count) * static_cast<std::size_t>(model_.hidden) *
            sizeof(float);
        const std::size_t taps_bytes_per_tok =
            capture_dflash_taps
                ? (static_cast<std::size_t>(num_taps_) * static_cast<std::size_t>(model_.hidden) *
                   sizeof(uint16_t))
                : 0u;
        const std::size_t moe_span_bytes_per_tok = moe_span_bytes_per_token(weights_->arch, model_);
        const std::size_t state_bytes_per_tok =
            stream_bytes_per_tok + taps_bytes_per_tok + moe_span_bytes_per_tok;

        int est_chunk = std::min(n_tok, staged_chunk_cap);
        while (true) {
            const std::size_t est_scratch = measure_prefill_scratch_bytes(est_chunk);
            const std::size_t est_io = layout_prefill_io(est_chunk, model_.hidden).total_bytes;
            const std::size_t est_taps =
                capture_dflash_taps
                    ? (static_cast<std::size_t>(est_chunk) * taps_bytes_per_tok)
                    : std::size_t{0};
            const std::size_t need_extra =
                (est_scratch > cur_scratch ? (est_scratch - cur_scratch) : 0u) +
                (est_io > cur_io ? (est_io - cur_io) : 0u) +
                (est_taps > cur_taps ? (est_taps - cur_taps) : 0u);
            spill_guard = weights_->spill_moe->begin_prefill(n_tok, need_extra, s, est_chunk,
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
         !state_->host_slot_pages[static_cast<std::size_t>(slot_id)].empty())
            ? (state_->dev_block_tables +
               static_cast<int64_t>(slot_id) * state_->max_pages_per_slot)
            : nullptr;
    const int max_pages = block_table != nullptr ? state_->max_pages_per_slot : 0;

    const bool unstaged_spill = (weights_->spill_moe != nullptr && !spill_guard.is_staged());
    const int base_chunk_cap =
        (weights_->spill_moe != nullptr && spill_guard.is_staged())
            ? std::min(staged_chunk_cap, std::max(64, cfg_.profile.prefill_chunk_tokens))
            : std::max(64, cfg_.profile.prefill_chunk_tokens);
    const int cur_ceiling = state_->prefill_chunk_ceiling.load(std::memory_order_acquire);
    const PrefillChunkDecision chunk_dec = resolve_prefill_chunk_decision(
        cfg_.profile.prefill_chunk_tokens, base_chunk_cap, cur_ceiling, unstaged_spill,
        k_spill_max_decode_rows);
    if (chunk_dec.updated_ceiling != cur_ceiling) {
        state_->prefill_chunk_ceiling.store(chunk_dec.updated_ceiling, std::memory_order_release);
    }
    const int chunk_cap = chunk_dec.exec_chunk_cap;
    {
        const int scratch_rows = std::min(n_tok, chunk_cap);
        const bool need_core_scratch = !(scratch_rows <= state_->prefill_scratch_hwm &&
                                         state_->prefill_scratch.data() != nullptr &&
                                         state_->prefill_io_arena.data() != nullptr);
        const int scratch_target = std::max(scratch_rows, 64);
        const std::size_t need_scratch =
            need_core_scratch ? measure_prefill_scratch_bytes(scratch_target) : std::size_t{0};
        const std::size_t need_io =
            need_core_scratch ? layout_prefill_io(scratch_target, model_.hidden).total_bytes
                              : std::size_t{0};
        const std::size_t need_taps =
            (capture_dflash_taps && (state_->dev_prefill_taps == nullptr ||
                                     state_->dev_prefill_taps_cap_rows < scratch_rows))
                ? (static_cast<std::size_t>(scratch_rows) * static_cast<std::size_t>(num_taps_) *
                   static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t))
                : std::size_t{0};
        const std::size_t scratch_delta =
            (need_scratch > state_->prefill_scratch.capacity_bytes()
                 ? (need_scratch - state_->prefill_scratch.capacity_bytes())
                 : std::size_t{0}) +
            (need_io > state_->prefill_io_arena.capacity_bytes()
                 ? (need_io - state_->prefill_io_arena.capacity_bytes())
                 : std::size_t{0}) +
            (need_taps > state_->prefill_taps_arena.capacity_bytes()
                 ? (need_taps - state_->prefill_taps_arena.capacity_bytes())
                 : std::size_t{0});
        if (scratch_delta > 0) {
            ReclaimTargets targets{};
            targets.stream = s;
            targets.vram_floor_bytes = cfg_.vram_floor_bytes;
            targets.required_floor = cfg_.required_vram_floor();
            targets.reservoir = &state_->kv_reservoir;
            if (!spill_guard.is_staged()) {
                targets.moe_bank = &weights_->moe_cache;
                targets.spill_moe = weights_->spill_moe.get();
                targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
            }
            targets.clear_caches = [this] {
                invalidate_step_graphs();
                if (drafter_) drafter_->clear_caches();
            };
            scratch_loan = reclaim_vram(targets, scratch_delta);
            if (scratch_loan.is_armed()) clear_spill_prefill.release_scratch = true;
        }
    }
    ensure_prefill_scratch(std::min(n_tok, chunk_cap));
    if (capture_dflash_taps) {
        ensure_prefill_taps_cap(std::min(n_tok, chunk_cap));
    }

    if (!req.images.empty()) {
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
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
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
        for (std::size_t ii = 0; ii < req.images.size(); ++ii) {
            const PromptImage& pi = req.images[ii];
            const EncodedVisionImage& ev = enc_imgs[ii];
            const int img_begin = pi.token_pos;
            const int img_end = pi.token_pos + ev.total_tokens;
            const int ov_begin = std::max(pos0, img_begin);
            const int ov_end = std::min(pos0 + cur, img_end);
            if (ov_begin < ov_end) {
                kernels_nc::pixtral_scatter_image_tokens(
                    dst_emb.data, ev.patch_embeddings.data(), state_->vision_break_emb_dev,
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
        weights_->moe_host_layers > 0 && n_tok > chunk_cap && !layer_dump_cb_ &&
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
        if (const auto avail = cuda::try_available_vram_above_floor(-1, cfg_.vram_floor_bytes)) {
            constexpr std::size_t k_span_headroom = std::size_t{128} << 20;
            const std::size_t free_above =
                *avail > k_span_headroom ? (*avail - k_span_headroom) : 0u;
            if (weights_->spill_moe != nullptr && spill_guard.is_staged()) {
                avail_span_bytes = std::min(spill_guard.span_plan().state_bytes, free_above);
            } else {
                avail_span_bytes = free_above / 2u;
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
                const PassMoeLayout ml = layout_pass_moe(
                    span_plan.span_tokens, weights_->arch.moe_latent_dim, model_.top_k);
                pass_moe_arena.resize(ml.total_bytes, s);
                auto* mbase = static_cast<std::byte*>(pass_moe_arena.data());
                pass_x_lat = reinterpret_cast<__nv_bfloat16*>(mbase + ml.x_lat_off);
                pass_lat_out_f32 = reinterpret_cast<float*>(mbase + ml.lat_out_off);
                pass_idx = reinterpret_cast<int32_t*>(mbase + ml.idx_off);
                pass_wts = reinterpret_cast<float*>(mbase + ml.wts_off);
            }
            struct DrainBeforeArenaRelease {
                Stream stream = nullptr;
                ~DrainBeforeArenaRelease() noexcept {
                    if (stream != nullptr) cuda::drain_teardown(stream);
                }
            } drain_pass{s};
            auto* pass_streams = static_cast<float*>(pass_streams_arena.data());

            const int n_blocks = static_cast<int>(weights_->layers.size());
            const ArchConfig& arch = weights_->arch;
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
                    kernels_nc::wide_res_init(emb_t.data, st_ptr, cur, dim, s);
                }

                for (int b = 0; b < n_blocks; ++b) {
                    if (req.cancel.is_requested()) {
                        out.cancelled = true;
                        out.processed_tokens = done;
                        return out;
                    }
                    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(b)];
                    if (use_wave_outer_moe_bufs && num_chunks >= 2 && lw.ffn == FfnKind::moe &&
                        lw.moe.spill_index >= 0) {
                        const kernels::PrefillMissStage spill_stage =
                            spill_guard.stage_layer(lw.moe.spill_index, s);
                        if (spill_stage.wave_count > 1 && spill_stage.prepare_wave != nullptr) {
                            const auto lat_dim = static_cast<std::size_t>(arch.moe_latent_dim);
                            const auto top_k = static_cast<std::size_t>(model_.top_k);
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
                                                           state_->prefill_scratch.capacity_bytes(),
                                                           s);
                                nn::Tensor<float> streams_t{st_ptr, cur * model_.hc_count, dim};
                                auto x_mixer = pc.alloc<__nv_bfloat16>(cur, dim);
                                auto mixer_out = pc.alloc<__nv_bfloat16>(cur, dim);
                                auto x_ffn = pc.alloc<__nv_bfloat16>(cur, dim);
                                auto x_moe_pre = pc.alloc<__nv_bfloat16>(cur, dim);
                                nn::Tensor<__nv_bfloat16> x_lat_t{
                                    pass_x_lat + static_cast<std::size_t>(chunk_offset) * lat_dim,
                                    cur, arch.moe_latent_dim};
                                int32_t* const c_idx =
                                    pass_idx + static_cast<std::size_t>(chunk_offset) * top_k;
                                float* const c_wts =
                                    pass_wts + static_cast<std::size_t>(chunk_offset) * top_k;
                                float* const c_lat_out =
                                    pass_lat_out_f32 +
                                    static_cast<std::size_t>(chunk_offset) * lat_dim;
                                emit_moe_block_pre_waves(pc, b, streams_t, x_mixer, mixer_out,
                                                         x_ffn, x_moe_pre, cur, pos0, sparse,
                                                         block_table, max_pages, slot_id,
                                                         spill_stage, x_lat_t, c_idx, c_wts,
                                                         c_lat_out);
                            }

                            for (int w = 0; w < spill_stage.wave_count; ++w) {
                                if (req.cancel.is_requested()) {
                                    out.cancelled = true;
                                    out.processed_tokens = done;
                                    return out;
                                }
                                const weights::Expert wave_ex =
                                    spill_stage.prepare_wave(spill_stage.wave_ctx, w, s);
                                const int slot_begin = w * spill_stage.wave_slots;
                                const int slot_end = slot_begin + spill_stage.wave_slots;
                                for (int ci = 0; ci < num_chunks; ++ci) {
                                    const int chunk_offset = ci * chunk_cap;
                                    const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                                    nn::Ctx pc = nn::Ctx::over(
                                        state_->prefill_scratch.data(),
                                        state_->prefill_scratch.capacity_bytes(), s);
                                    nn::Tensor<const __nv_bfloat16> x_lat_t{
                                        pass_x_lat +
                                            static_cast<std::size_t>(chunk_offset) * lat_dim,
                                        cur, arch.moe_latent_dim};
                                    const int32_t* const c_idx =
                                        pass_idx + static_cast<std::size_t>(chunk_offset) * top_k;
                                    const float* const c_wts =
                                        pass_wts + static_cast<std::size_t>(chunk_offset) * top_k;
                                    float* const c_lat_out =
                                        pass_lat_out_f32 +
                                        static_cast<std::size_t>(chunk_offset) * lat_dim;
                                    emit_moe_block_wave_chunk(pc, b, x_lat_t, c_idx, c_wts,
                                                              wave_ex, slot_begin, slot_end,
                                                              c_lat_out, spill_stage);
                                }
                                if (spill_stage.finish_wave != nullptr) {
                                    spill_stage.finish_wave(spill_stage.wave_ctx, w, s);
                                }
                            }

                            for (int ci = 0; ci < num_chunks; ++ci) {
                                const int chunk_offset = ci * chunk_cap;
                                const int cur = std::min(chunk_cap, pass_toks - chunk_offset);
                                float* st_ptr =
                                    pass_streams + static_cast<std::size_t>(chunk_offset) *
                                                       static_cast<std::size_t>(model_.hc_count) *
                                                       static_cast<std::size_t>(dim);
                                nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                           state_->prefill_scratch.capacity_bytes(),
                                                           s);
                                nn::Tensor<float> streams_t{st_ptr, cur * model_.hc_count, dim};
                                auto x_ffn = pc.alloc<__nv_bfloat16>(cur, dim);
                                auto ffn_out = pc.alloc<__nv_bfloat16>(cur, dim);
                                auto moe_routed_out = pc.alloc<__nv_bfloat16>(cur, dim);
                                const float* const c_lat_out =
                                    pass_lat_out_f32 +
                                    static_cast<std::size_t>(chunk_offset) * lat_dim;
                                __nv_bfloat16* const chunk_taps =
                                    pass_taps != nullptr
                                        ? (pass_taps + static_cast<std::size_t>(chunk_offset) *
                                                           static_cast<std::size_t>(num_taps_) *
                                                           static_cast<std::size_t>(dim))
                                        : nullptr;
                                emit_moe_block_post_waves(pc, b, streams_t, x_ffn, ffn_out,
                                                          moe_routed_out, c_lat_out, cur,
                                                          chunk_taps);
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
                                                   state_->prefill_scratch.capacity_bytes(), s);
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
                    kernels_nc::wide_res_read_norm(st_ptr, weights_->hc_head_read,
                                                   weights_->output_norm, chunk_y_dev, cur, dim,
                                                   model_.rms_norm_eps, s);
                    if (is_last && req.wants_logits) {
                        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                                   state_->prefill_scratch.capacity_bytes(), s);
                        nn::Tensor<const __nv_bfloat16> last_row{
                            chunk_y_dev +
                                static_cast<std::size_t>(cur - 1) * static_cast<std::size_t>(dim),
                            1, dim};
                        nn::Tensor<float> lout{slot_logits_dst, 1, model_.vocab_size};
                        nn::LmHead{weights_->lm_head, &facts(), &paths()}.forward(pc, last_row,
                                                                                  lout);
                        if (arch.softmax_tanh_gating > 0.0f) {
                            kernels::head::apply_logit_softcap(
                                lout.data, lout.numel(), 1.0f, arch.softmax_tanh_gating, s);
                        }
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
                state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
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

        StepGraphKey key{};
        key.head_kind = (is_last && req.wants_logits) ? StepHeadKind::prefill_last
                                                      : StepHeadKind::none;
        key.flags =
            (block_table != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
            (wants_sparse_dsa(pos0 + cur, model_) ? static_cast<uint16_t>(k_step_sparse_dsa)
                                                  : uint16_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
            (capture_dflash_taps ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0});

        nn::Ctx pc = nn::Ctx::over(state_->prefill_scratch.data(),
                                   state_->prefill_scratch.capacity_bytes(), s);
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_guard.is_staged();
        if (spill_decode_chunk) weights_->spill_moe->begin_window(s);
        emit_step_body(pc, key, cur, pos0, nullptr, chunk_tok_dev, emb_override, nullptr, 1, true,
                       false, block_table, max_pages,
                       (is_last && req.wants_logits) ? slot_logits_dst : nullptr,
                       capture_mtp_h ? chunk_y_dev : nullptr, slot_id,
                       capture_dflash_taps ? state_->dev_prefill_taps : nullptr, nullptr);
        if (spill_decode_chunk) {
            weights_->spill_moe->after_graph_launch(s);
            weights_->spill_moe->settle_accepted(cur);
        }

        finish_chunk_taps(chunk_host, pos0, is_last, chunk_y_dev, state_->dev_prefill_taps);

        done += cur;
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + done;
        if (slot_id == 0) state_->cur_pos = req.start_pos + done;
    }

    out.processed_tokens = done;
    out.last_logits_dev = req.wants_logits ? slot_logits_dst : nullptr;
    return out;
}

}  // namespace seppia::models::nemochonk
