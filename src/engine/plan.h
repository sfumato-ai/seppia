#pragma once

#include "engine/kv_pool.h"
#include "models/common/batch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "gpu/layout.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {
class ModelRuntime;
}

namespace seppia::plan {

models::PoolConfig target_pool(const models::BatchSpec& limits, const draft::SlotCaps& draft,
                               const gpu::MemoryPlan& layout, const Options& options,
                               int prefill_chunk_tokens,
                               const std::function<bool(const models::PoolConfig&)>& accepts = {},
                               bool prepare_only = false);
void bind_pool(models::ModelRuntime& runtime, draft::Drafter* drafter, const models::PoolConfig& pool);
void validate_bound_pool(const models::ModelRuntime& runtime, const draft::Drafter* drafter,
                         const models::PoolConfig& pool);

struct PostCaptureReconcileInput {
    int planned_reserved_pages = 0;
    int initial_mapped_pages = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t steady_floor_bytes = 0;
    std::optional<std::size_t> cap_bytes = std::nullopt;
    std::size_t observed_used_bytes = 0;
    std::size_t vmm_granularity_bytes = 0;
    std::size_t elastic_reclaimable_bytes = 0;
    gpu::KvFormatFootprint kv_layout{};
    bool uses_kv_resident = false;
    std::size_t host_pin_headroom_bytes = 0;
    bool is_wddm = false;
    bool is_auto_ctx = false;
};
static_assert(std::is_trivially_copyable_v<PostCaptureReconcileInput>);
static_assert(!std::is_polymorphic_v<PostCaptureReconcileInput>);

int reconcile_post_capture_pages(const PostCaptureReconcileInput& in) noexcept;

constexpr int sealkv_checkpoint_tail_pages(kv::Format kv_fmt, bool has_checkpoints,
                                           int page_tokens) noexcept {
    if (!kv::is_sealed(kv_fmt) || !has_checkpoints || page_tokens <= 0) return 0;
    return (kv::k_seal_eff_tail_tokens + page_tokens - 1) / page_tokens;
}

constexpr int max_prompt_tokens(int admissible_ctx_tokens, int reserved_kv_pages, int page_tokens,
                                kv::Format kv_fmt, bool has_checkpoints) noexcept {
    if (admissible_ctx_tokens <= 1 || reserved_kv_pages <= 0 || page_tokens <= 0) return 0;
    const int tail_pages = sealkv_checkpoint_tail_pages(kv_fmt, has_checkpoints, page_tokens);
    const int usable_pages = reserved_kv_pages > tail_pages ? (reserved_kv_pages - tail_pages) : 0;
    const int64_t pool_ctx =
        static_cast<int64_t>(usable_pages) * static_cast<int64_t>(page_tokens);
    const int64_t usable_ctx =
        admissible_ctx_tokens < pool_ctx ? static_cast<int64_t>(admissible_ctx_tokens) : pool_ctx;
    return usable_ctx > 1 ? static_cast<int>(usable_ctx - 1) : 0;
}

void validate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
              int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision,
              const image::GridSpec& vision_grid, bool supports_logprobs,
              bool allow_sliced_vision = false);

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens,
               int headroom_tokens = 256, double max_active_kv_ratio = 0.92,
               int active_pending_prefill_pages = 0, int newly_pinned_pages = 0) noexcept;

int32_t slot(int max_slots, std::span<const bool> slot_occupied) noexcept;

struct ChunkInput {
    int start_pos = 0;
    int prompt_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int active_decode_slots = 0;
    int itl_target_ms = 0;
    double measured_prefill_tok_s = 0.0;
    image::GridSpec vision_grid{};
    std::span<const PromptImage> images{};
    bool allow_sliced_vision = false;
};

int chunk_tokens(const ChunkInput& in) noexcept;

int snap_split_before_images(int split_pos, int align_tokens,
                             std::span<const PromptImage> images,
                             const image::GridSpec& vision_grid,
                             bool allow_sliced_vision = false) noexcept;

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields = 2) noexcept;

int32_t victim(std::span<const KvSlotSnapshot> active_slots) noexcept;

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n);

}  // namespace seppia::plan

namespace seppia::engine {

std::size_t compute_steady_vram_floor(
    bool is_wddm, std::size_t vram_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept;

}  // namespace seppia::engine
