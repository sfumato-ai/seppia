#pragma once

#include "core/perf.h"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models {

inline constexpr std::size_t k_max_graph_entries = 4;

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

    bool operator==(const StepKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepKey>);

template <class K>
concept StepKeyLike = std::is_trivially_copyable_v<K> && requires(const K& k) {
    k.bucket_rows;
    k.bucket_slots;
    k.head_kind;
    k.step_kind;
    k.kv_format;
    k.flags;
    k.kv_generation;
    k.active_lora_hash;
    k.edit_plan_hash;
    k.device_index;
    k.family_bits;
    { k == k } -> std::convertible_to<bool>;
};
static_assert(StepKeyLike<StepKey>);

enum class GraphReplay : std::uint8_t { hit, captured, fallback, executed_uncached };

struct GraphCaptureResult {
    GraphReplay status = GraphReplay::fallback;
    const char* error = nullptr;
};

inline void record_graph_result(perf::GraphStats& stats, const GraphCaptureResult& r,
                                const char* fallback_reason = "capture_fallback") {
    if (r.status == GraphReplay::fallback) {
        stats.record_off(r.error ? r.error : fallback_reason, true);
        return;
    }
    if (r.status == GraphReplay::executed_uncached) {
        stats.record_off(r.error ? r.error : "vram_pressure", true);
        return;
    }
    if (r.status == GraphReplay::captured) stats.record_capture();
    stats.record_replay();
}

}  // namespace seppia::models
