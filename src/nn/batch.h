#pragma once

#include "core/checked.h"
#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "mem/pool.h"
#include "seppia/sampling.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::nn {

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
inline constexpr std::size_t k_max_step_graph_entries = 4;

enum class StepHeadKind : std::uint8_t { dense_logits = 0, pruned_argmax = 1, pruned_topk = 2 };

enum class StepKind : std::uint8_t {
    linear_decode = 0,
    wide_verify = 1,
    batch_verify = 2,
    solo_verify_only = 3,
    solo_drafter_mega = 4,
};

struct StepKey {
    std::uint16_t bucket_rows = 0;
    std::uint16_t bucket_slots = 0;
    std::uint8_t head_kind = 0;
    std::uint8_t step_kind = 0;
    std::uint8_t kv_format = 0;
    std::uint8_t flags = 0;
    std::uint32_t kv_generation = 0;
    std::int32_t device_index = 0;
    std::uint64_t active_lora_hash = 0;
    std::uint64_t edit_plan_hash = 0;
    std::uint64_t family_bits = 0;
    bool direct_experts = false;

    bool operator==(const StepKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepKey>);

constexpr std::uint8_t graph_key_partition(const StepKey& key) noexcept {
    return key.direct_experts ? std::uint8_t{1} : std::uint8_t{0};
}

inline std::size_t format_graph_key(const StepKey& key, char* buf, std::size_t cap) noexcept {
    if (buf == nullptr || cap == 0u) return 0u;
    const int n = std::snprintf(
        buf, cap,
        "rows=%u slots=%u head=%u kind=%u kv=%u flags=0x%02x gen=%u dev=%d direct=%u fam=0x%llx",
        static_cast<unsigned>(key.bucket_rows), static_cast<unsigned>(key.bucket_slots),
        static_cast<unsigned>(key.head_kind), static_cast<unsigned>(key.step_kind),
        static_cast<unsigned>(key.kv_format), static_cast<unsigned>(key.flags),
        static_cast<unsigned>(key.kv_generation), static_cast<int>(key.device_index),
        key.direct_experts ? 1u : 0u, static_cast<unsigned long long>(key.family_bits));
    if (n <= 0) {
        buf[0] = '\0';
        return 0u;
    }
    const auto written = static_cast<std::size_t>(n);
    return written < cap ? written : (cap - 1u);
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

struct PrefillSlotSlice {
    int32_t slot_id = 0;
    int offset = 0;
    int tokens = 0;
    int start_pos = 0;
    const int32_t* block_table = nullptr;
};
static_assert(std::is_trivially_copyable_v<PrefillSlotSlice>);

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
    std::array<int, 2> packed_prefill_regime_caps{};
    bool has_offloaded_experts = false;
    bool supports_device_drafts = false;
    bool supports_batch_trees = false;

    constexpr bool supports_batching() const noexcept { return max_slots > 1; }  // dead-wiring-ok: test-hook
    constexpr bool supports_packed_prefill() const noexcept {
        return packed_prefill_cap_tokens > 0;
    }
    constexpr bool supports_spec_verify() const noexcept {  // dead-wiring-ok: test-hook
        return max_spec_verify_rows > 1 && (max_neural_spec_slots > 0 || max_suffix_spec_slots > 0);
    }
};
static_assert(std::is_trivially_copyable_v<BatchSpec>);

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

constexpr int resolve_sampler_max_rows(int max_slots, int fitted_spec_verify_rows,
                                       int solo_spec_rows, bool has_drafter) noexcept {
    int rows = std::max(1, max_slots);
    rows = std::max(rows, fitted_spec_verify_rows);
    if (has_drafter) rows = std::max(rows, solo_spec_rows);
    return rows;
}

struct ElasticCtxBounds {
    int reserved_ctx_tokens = 16;
    int initial_mapped_ctx_tokens = 16;
    int reserved_kv_pages = 1;
    int initial_kv_pages = 1;
};
static_assert(std::is_trivially_copyable_v<ElasticCtxBounds>);

constexpr ElasticCtxBounds resolve_elastic_ctx_bounds(const mem::PoolConfig& cfg, int page_tokens,
                                                      int cap_ctx_tokens = 0) {
    const mem::PoolGeometry& g = cfg.kv;
    if (page_tokens <= 0 || !math::is_pow2(page_tokens) || g.reserved_pages <= 0 ||
        g.initial_mapped_pages < 0 || g.initial_mapped_pages > g.reserved_pages ||
        g.tail_pages < 0 || g.tail_pages >= g.reserved_pages ||
        cap_ctx_tokens < 0 || g.ctx_tokens < 0) {
        throw std::invalid_argument("invalid KV page geometry");
    }
    const int total_physical = checked::narrow<int>(checked::mul(g.reserved_pages, page_tokens));
    const int usable_pages = g.reserved_pages - g.tail_pages;
    const int usable_physical = checked::narrow<int>(checked::mul(usable_pages, page_tokens));
    const int limit = cap_ctx_tokens ? std::min({cap_ctx_tokens, total_physical, usable_physical})
                                     : usable_physical;
    const int ctx = g.ctx_tokens ? g.ctx_tokens : limit;
    const int pages =
        checked::narrow<int>(checked::add(math::ceil_div(ctx, page_tokens), g.tail_pages));
    if (ctx > limit || (g.ctx_tokens && g.reserved_pages != pages)) {
        throw std::invalid_argument("logical context disagrees with KV reservation");
    }
    const int initial = g.initial_mapped_pages ? std::min(pages, g.initial_mapped_pages) : pages;
    const int64_t initial_phys =
        static_cast<int64_t>(initial) * static_cast<int64_t>(page_tokens);
    const int initial_ctx = static_cast<int>(std::min<int64_t>(ctx, initial_phys));
    return {ctx, initial_ctx, pages, initial};
}

struct SlotSample {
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

struct BatchOut {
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

constexpr std::size_t sampler_per_slot_state_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const std::size_t counts =
        math::align_up(static_cast<std::size_t>(vocab_size) * sizeof(uint32_t), k_align);
    const std::size_t bias = math::align_up(
        static_cast<std::size_t>(k_max_logit_bias) * (sizeof(int32_t) + sizeof(float)), k_align);
    const int bm_words = (vocab_size + 31) / 32;
    const int bm_stride = math::align_up(bm_words, 64);
    const std::size_t bm =
        math::align_up(static_cast<std::size_t>(bm_stride) * sizeof(uint32_t), k_align);
    return counts + bias + bm;
}

constexpr std::size_t sampler_per_verify_row_bytes(int vocab_size) noexcept {
    if (vocab_size <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const auto wb = kernels::head::workspace_bytes(1);
    return math::align_up(wb.scratch_bytes + sizeof(int32_t) * 2, k_align);
}

}  // namespace seppia::nn
