#pragma once

#include "engine/kv_pool.h"
#include "mem/plan.h"
#include "nn/batch.h"
#include "seppia/spec.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "seppia/kv.h"
#include "seppia/vision.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models {
class Model;
}

namespace seppia::spec {
class SuffixPool;
}

namespace seppia::engine {

mem::PoolConfig target_pool(const nn::BatchSpec& limits, const spec::SlotCaps& draft,
                               const mem::MemoryPlan& layout, const Options& options,
                               int prefill_chunk_tokens,
                               FunctionRef<bool(const mem::PoolConfig&)> accepts = {},
                               bool prepare_only = false);
void bind_pool(models::Model& runtime, spec::Drafter* drafter, const mem::PoolConfig& pool,
               spec::SuffixPool* suffix = nullptr);
void validate_bound_pool(const models::Model& runtime, const spec::Drafter* drafter,
                         const mem::PoolConfig& pool, const spec::SuffixPool* suffix = nullptr);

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

constexpr bool clamp_pool_to_pages(mem::PoolConfig& pool, kv::Format kv_fmt, int page_tokens,
                                   int provable_max_pages) noexcept {
    if (page_tokens <= 0 || pool.kv.reserved_pages <= 0) return false;
    mem::PoolGeometry geom = pool.kv;
    geom.page_tokens = page_tokens;
    geom.tail_pages = kv::checkpoint_tail_pages(kv_fmt, pool.checkpoint_slots > 0, page_tokens);
    const mem::PoolGeometry clamped = mem::clamp_pool_geometry_pages(geom, provable_max_pages);
    if (clamped.reserved_pages >= pool.kv.reserved_pages) return false;
    pool.kv = clamped;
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

struct PackedPrefillCandidate {
    std::size_t index = 0;
    int remaining_tokens = 0;
};

struct PackedPrefillPick {
    std::size_t index = 0;
    int max_chunk_tokens = 0;
};

constexpr int packed_prefill_regime(int rem_tokens,
                                    std::array<int, 2> regime_caps) noexcept {
    if (regime_caps[0] > 0 && rem_tokens <= regime_caps[0]) return 0;
    if (regime_caps[1] > 0 && rem_tokens <= regime_caps[1]) return 1;
    return 2;
}

constexpr int packed_prefill_regime_cap(int regime,
                                        std::array<int, 2> regime_caps) noexcept {
    if (regime == 0) return regime_caps[0];
    if (regime == 1) return regime_caps[1];
    return 0;
}

std::vector<PackedPrefillPick> plan_packed_prefill(
    PackedPrefillCandidate leader, std::span<const PackedPrefillCandidate> others,
    int budget_tokens, std::array<int, 2> regime_caps);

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
