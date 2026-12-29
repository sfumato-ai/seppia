#pragma once

#include "engine/kv_pool.h"
#include "mem/plan.h"
#include "models/common/batch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/vision.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models {
class Model;
}

namespace seppia::engine {

models::PoolConfig target_pool(const models::BatchSpec& limits, const draft::SlotCaps& draft,
                               const mem::MemoryPlan& layout, const Options& options,
                               int prefill_chunk_tokens,
                               const std::function<bool(const models::PoolConfig&)>& accepts = {},
                               bool prepare_only = false);
void bind_pool(models::Model& runtime, draft::Drafter* drafter, const models::PoolConfig& pool);
void validate_bound_pool(const models::Model& runtime, const draft::Drafter* drafter,
                         const models::PoolConfig& pool);

constexpr int max_prompt_tokens(int admissible_ctx_tokens, int reserved_kv_pages, int page_tokens,
                                kv::Format kv_fmt, bool has_checkpoints) noexcept {
    if (admissible_ctx_tokens <= 1 || reserved_kv_pages <= 0 || page_tokens <= 0) return 0;
    const int tail_pages = kv::checkpoint_tail_pages(kv_fmt, has_checkpoints, page_tokens);
    const int usable_pages = reserved_kv_pages > tail_pages ? (reserved_kv_pages - tail_pages) : 0;
    const int64_t pool_ctx =
        static_cast<int64_t>(usable_pages) * static_cast<int64_t>(page_tokens);
    const int64_t usable_ctx =
        admissible_ctx_tokens < pool_ctx ? static_cast<int64_t>(admissible_ctx_tokens) : pool_ctx;
    return usable_ctx > 1 ? static_cast<int>(usable_ctx - 1) : 0;
}

constexpr bool clamp_pool_to_pages(models::PoolConfig& pool, kv::Format kv_fmt, int page_tokens,
                                   int provable_max_pages) noexcept {
    if (page_tokens <= 0 || pool.reserved_kv_pages <= 0) return false;
    const int tail_pages = kv::checkpoint_tail_pages(kv_fmt, pool.checkpoint_slots > 0, page_tokens);
    const int min_pages = std::max(std::max(1, pool.initial_kv_pages), tail_pages + 1);
    const int clamped_pages = std::min(pool.reserved_kv_pages, std::max(provable_max_pages, min_pages));
    if (clamped_pages >= pool.reserved_kv_pages) return false;
    const int usable_pages = std::max(1, clamped_pages - tail_pages);
    const int64_t usable_ctx =
        static_cast<int64_t>(usable_pages) * static_cast<int64_t>(page_tokens);
    const int new_ctx =
        pool.ctx_tokens > 0 && static_cast<int64_t>(pool.ctx_tokens) < usable_ctx
            ? pool.ctx_tokens
            : static_cast<int>(usable_ctx);
    pool.reserved_kv_pages = clamped_pages;
    pool.checkpoint_tail_pages = tail_pages;
    pool.ctx_tokens = new_ctx;
    return true;
}

void validate_prompt(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                     int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision,
                     const vision::GridSpec& vision_grid, bool supports_logprobs,
                     bool allow_sliced_vision = false);

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens,
               int headroom_tokens = 256, double max_active_kv_ratio = 0.92,
               int active_pending_pages = 0, int newly_pinned_pages = 0) noexcept;

int32_t pick_slot(int max_slots, std::span<const bool> slot_occupied) noexcept;

struct ChunkInput {
    int start_pos = 0;
    int prompt_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int active_decode_slots = 0;
    int itl_target_ms = 0;
    double measured_prefill_tok_s = 0.0;
    vision::GridSpec vision_grid{};
    std::span<const PromptImage> images{};
    bool allow_sliced_vision = false;
    bool is_wddm = false;
    bool is_sealed_kv = false;
};

int pick_chunk_tokens(const ChunkInput& in) noexcept;

int snap_split_before_images(int split_pos, int align_tokens,
                             std::span<const PromptImage> images,
                             const vision::GridSpec& vision_grid,
                             bool allow_sliced_vision = false) noexcept;

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields = 2) noexcept;

int32_t pick_victim(std::span<const KvSlotSnapshot> active_slots) noexcept;

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n);

}  // namespace seppia::engine
