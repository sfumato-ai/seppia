#pragma once

#include "core/checked.h"
#include "core/math.h"
#include "gpu/pool.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "seppia/engine.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {

using SlotInput = kernels::SlotInput;
using SlotError = kernels::SlotError;
using SlotSampling = kernels::head::SlotSampling;

constexpr bool wants_logprobs(const SlotSampling& s) noexcept {
    return s.want_logprobs || s.logprobs_top_k > 0;
}

constexpr bool wants_logprobs(const Sampling& s) noexcept {
    return s.logprobs;
}

inline constexpr int k_max_active_slots = kernels::k_max_active_slots;
inline constexpr int k_max_checkpoint_slots = k_max_active_slots;
inline constexpr int k_max_spec_verify_rows = kernels::k_max_spec_verify_rows;

using gpu::floor_verify_bucket_rows;
using gpu::k_slot_buckets;
using gpu::k_verify_bucket_rows;

constexpr int pick_slot_bucket(int active_slots, int max_slots = k_max_active_slots) noexcept {
    if (max_slots <= 1) return 1;
    const int clamped_active = active_slots < max_slots ? active_slots : max_slots;
    if (clamped_active <= 1) return 1;
    for (int bucket : k_slot_buckets) {
        if (clamped_active <= bucket) return bucket < max_slots ? bucket : max_slots;
    }
    return k_slot_buckets.back() < max_slots ? k_slot_buckets.back() : max_slots;
}

constexpr int pick_verify_bucket_rows(int total_rows) noexcept {
    if (total_rows <= 0) return 0;
    for (int rows : k_verify_bucket_rows) {
        if (total_rows <= rows) return rows;
    }
    return k_verify_bucket_rows.back();
}

constexpr int slot_bucket_index(int bucket_slots) noexcept {
    for (std::size_t i = 0; i < k_slot_buckets.size(); ++i) {
        if (bucket_slots <= k_slot_buckets[i]) return static_cast<int>(i);
    }
    return static_cast<int>(k_slot_buckets.size() - 1);
}

enum class BranchMode : uint8_t {
    any_page = 0,
    checkpointed = 1,
};

enum class SlotKind : uint8_t {
    active = 0,
    checkpoint = 1,
};

struct SlotRef {
    int32_t id = -1;
    SlotKind kind = SlotKind::active;

    constexpr bool operator==(const SlotRef&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<SlotRef>);
static_assert(!std::is_polymorphic_v<SlotRef>);

struct BatchSpec {
    BranchMode branch_mode = BranchMode::any_page;
    int page_tokens = 16;
    int min_prefix_align_tokens = 16;
    int max_slots = 1;
    int recommended_max_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int checkpoint_slots = 0;
    std::size_t kv_page_bytes = 0;
    std::size_t slot_state_bytes = 0;
    std::size_t checkpoint_bytes = 0;
    int max_neural_spec_slots = 0;
    int max_suffix_spec_slots = 0;
    int max_spec_verify_rows = 0;
    std::size_t spec_verify_row_bytes = 0;
    int packed_prefill_cap_tokens = 0;
    bool has_offloaded_experts = false;
    bool supports_device_drafts = false;
    bool supports_batch_trees = false;

    constexpr bool supports_batching() const noexcept { return max_slots > 1; }
    constexpr bool supports_packed_prefill() const noexcept {
        return packed_prefill_cap_tokens > 0;
    }
    constexpr bool supports_spec_verify() const noexcept {
        return max_spec_verify_rows > 0 && (max_neural_spec_slots > 0 || max_suffix_spec_slots > 0);
    }
};
static_assert(std::is_trivially_copyable_v<BatchSpec>);
static_assert(!std::is_polymorphic_v<BatchSpec>);

constexpr const char* validate_batch_spec(const BatchSpec& s) noexcept {
    if (s.page_tokens <= 0 || (s.page_tokens & (s.page_tokens - 1)) != 0) {
        return "page_tokens must be a positive power of two";
    }
    if (s.min_prefix_align_tokens <= 0) {
        return "min_prefix_align_tokens must be positive";
    }
    if (s.max_slots < 1) {
        return "max_slots must be >= 1";
    }
    if (s.recommended_max_slots < 1) {
        return "recommended_max_slots must be >= 1";
    }
    if (s.max_kv_pages < 0 || s.mapped_kv_pages < 0) {
        return "kv page counts must be non-negative";
    }
    if (s.max_kv_pages > 0 && s.mapped_kv_pages > s.max_kv_pages) {
        return "mapped_kv_pages exceeds max_kv_pages";
    }
    if (s.checkpoint_slots < 0) {
        return "checkpoint_slots must be non-negative";
    }
    if (s.max_slots > 1 && s.kv_page_bytes == 0) {
        return "multi-slot BatchSpec requires non-zero kv_page_bytes";
    }
    if (s.supports_batch_trees && !s.supports_device_drafts) {
        return "supports_batch_trees requires supports_device_drafts";
    }
    return nullptr;
}

using gpu::PoolConfig;

struct ElasticCtxBounds {
    int reserved_ctx_tokens = 16;
    int initial_mapped_ctx_tokens = 16;
    int reserved_kv_pages = 1;
    int initial_kv_pages = 1;
};
static_assert(std::is_trivially_copyable_v<ElasticCtxBounds>);

constexpr ElasticCtxBounds resolve_elastic_ctx_bounds(const PoolConfig& cfg, int page_tokens,
                                                      int cap_ctx_tokens = 0) {
    if (page_tokens <= 0 || !math::is_pow2(page_tokens) || cfg.reserved_kv_pages <= 0 ||
        cfg.initial_kv_pages < 0 || cfg.initial_kv_pages > cfg.reserved_kv_pages ||
        cap_ctx_tokens < 0 || cfg.ctx_tokens < 0) {
        throw std::invalid_argument("invalid KV page geometry");
    }
    const int physical = checked::narrow<int>(checked::mul(cfg.reserved_kv_pages, page_tokens));
    const int limit = cap_ctx_tokens ? std::min(cap_ctx_tokens, physical) : physical;
    const int ctx = cfg.ctx_tokens ? cfg.ctx_tokens : limit;
    const int pages = math::ceil_div(ctx, page_tokens);
    if (ctx > limit || (cfg.ctx_tokens && pages != cfg.reserved_kv_pages)) {
        throw std::invalid_argument("logical context disagrees with KV reservation");
    }
    const int initial = cfg.initial_kv_pages ? std::min(pages, cfg.initial_kv_pages) : pages;
    return {ctx, std::min(ctx, initial * page_tokens), pages, initial};
}

struct SlotSampleResult {
    int32_t token_id = -1;
    SlotError error = SlotError::none;
    std::optional<TokenLogprob> logprob;
};

struct PageKey {
    uint64_t chain_hash = 0;
    std::array<uint64_t, 4> image_digest{};
    bool has_image = false;
    uint64_t tenant_ns = 0;
    std::vector<int32_t> tokens;

    bool operator==(const PageKey&) const noexcept = default;
};

struct DeviceDraftSource {
    const int32_t* tokens_dev = nullptr;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
    int stride_tokens = 0;
    bool use_trees = false;
    std::array<int8_t, k_max_active_slots> slot_src_idx{};
};
static_assert(std::is_trivially_copyable_v<DeviceDraftSource>);
static_assert(!std::is_polymorphic_v<DeviceDraftSource>);

struct BatchRequest {
    int bucket_slots = 1;
    int verify_bucket_rows = 0;
    int active_slots = 0;
    int total_rows = 0;
    std::span<const SlotInput> slots{};
    std::span<const SlotSampling> sampling{};
    std::span<const int32_t> draft_token_ids{};
    std::span<const kernels::TreeSpec> slot_trees{};
    DeviceDraftSource dev_drafts{};
    const uint32_t* bitmasks_host = nullptr;
    int bitmask_stride_words = 0;
    bool record_taps = false;
    bool allow_graph = true;

    constexpr bool is_spec_verify() const noexcept { return verify_bucket_rows > 0; }
    constexpr bool has_batch_trees() const noexcept {
        return !slot_trees.empty() || (dev_drafts.use_trees && dev_drafts.slot_trees_dev != nullptr);
    }
};

struct BatchResult {
    std::span<const int32_t> sampled_tokens{};
    std::span<const int32_t> slot_accepted_tokens{};
    std::span<const SlotError> slot_errors{};
    std::span<const kernels::SlotTreeCommit> slot_tree_commits{};
    std::span<const TokenLogprob> logprobs{};
    const uint16_t* verified_taps_bf16_dev = nullptr;
    int tap_row_stride_elems = 0;
    const float* logits_dev = nullptr;
    int64_t logits_row_stride_elems = 0;
    bool was_graph_capture = false;
};

inline constexpr int k_penalty_chunk_tokens = 1024;
inline constexpr std::size_t k_penalty_align_bytes = 256;

constexpr std::size_t penalty_dev_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

constexpr std::size_t penalty_host_bytes() noexcept {
    return math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

}  // namespace seppia::models
