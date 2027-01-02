#pragma once

#include "mem/pool.h"
#include "seppia/function_ref.h"
#include "seppia/spec.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::mem {

inline constexpr int k_initial_auto_expand_verify_rows = 48;
inline constexpr int k_max_batch_tree_slots = 32;
inline constexpr int k_batch_suffix_burst_tokens = 12;

constexpr int cap_verify_rows(int active_slots, int max_decode_m, int raw_cap_rows,
                              int min_verify_rows = 0,
                              bool allow_suffix_burst = true) noexcept {
    if (raw_cap_rows <= 1) return 0;
    if (max_decode_m <= 0) return raw_cap_rows;
    const int eff_slots = active_slots > 1 ? active_slots : 1;
    const int burst_per_slot = allow_suffix_burst ? (1 + k_batch_suffix_burst_tokens) : 0;
    const int per_slot = max_decode_m > burst_per_slot ? max_decode_m : burst_per_slot;
    const int by_slots = pick_verify_bucket_rows(eff_slots * per_slot);
    const int floor_rows = min_verify_rows > 1 ? pick_verify_bucket_rows(min_verify_rows) : 0;
    const int reachable = by_slots > floor_rows ? by_slots : floor_rows;
    return raw_cap_rows < reachable ? raw_cap_rows : reachable;
}
inline constexpr int k_max_pruned_batch_rows = 32;
inline constexpr std::size_t k_dual_cap_safety_bytes = k_min_safety_bytes / 2u;
inline constexpr std::size_t k_prepare_graph_per_layer_per_graph_bytes = std::size_t{144} << 10;
inline constexpr std::size_t k_prepare_graph_context_baseline_bytes = std::size_t{192} << 20;
inline constexpr std::size_t k_prepare_drafter_graph_bytes = std::size_t{32} << 20;
inline constexpr std::size_t k_prepare_drafter_slot_graph_bytes = std::size_t{12} << 20;

enum class SoloWideMode : std::uint8_t {
    none = 0,
    cascade_16 = 1,
    wide_suffix = 2,
};

inline constexpr std::array<int, 1> k_cascade_solo_warm_buckets = {16};
inline constexpr std::array<int, 4> k_wide_suffix_warm_buckets = {16, 32, 64, 128};

constexpr std::span<const int> solo_wide_warm_buckets(SoloWideMode mode) noexcept {
    switch (mode) {
        case SoloWideMode::none: return {};
        case SoloWideMode::cascade_16: return k_cascade_solo_warm_buckets;
        case SoloWideMode::wide_suffix: return k_wide_suffix_warm_buckets;
    }
    return {};
}

constexpr int pick_wide_solo_bucket_rows(int rows, int max_wide_rows) noexcept {
    if (rows <= 0) return 0;
    const int clamped = max_wide_rows > 0 ? std::min(rows, max_wide_rows) : rows;
    int largest_valid = 0;
    for (int bucket : k_wide_suffix_warm_buckets) {
        if (max_wide_rows > 0 && bucket > max_wide_rows) break;
        largest_valid = bucket;
        if (clamped <= bucket) return bucket;
    }
    return largest_valid > 0 ? largest_valid : clamped;
}

constexpr int floor_solo_wide_bucket_rows(SoloWideMode mode, int raw_cap,
                                          int min_fallback_rows) noexcept {
    int snapped = min_fallback_rows;
    for (int bucket : solo_wide_warm_buckets(mode)) {
        if (bucket <= raw_cap) snapped = bucket;
    }
    return snapped;
}

constexpr SoloWideMode plan_solo_wide_mode(spec::Kind kind, bool has_suffix,
                                           int max_dflash2_cascade_passes) noexcept {
    if (has_suffix || kind == spec::Kind::suffix || kind == spec::Kind::hybrid) {
        return SoloWideMode::wide_suffix;
    }
    if (kind == spec::Kind::dflash2) {
        return max_dflash2_cascade_passes >= 2 ? SoloWideMode::cascade_16 : SoloWideMode::none;
    }
    return SoloWideMode::none;
}

enum class WarmHead : std::uint8_t { greedy, dense, topk, masked };

enum WarmFlag : std::uint32_t {
    k_warm_none = 0u,
    k_warm_graphs_enabled = 1u << 0,
    k_warm_pool_ready = 1u << 1,
    k_warm_fast_head = 1u << 2,
    k_warm_record_taps = 1u << 3,
    k_warm_trees = 1u << 4,
    k_warm_second_slot = 1u << 5,
    k_warm_topk_verify = 1u << 6,
    k_warm_seal_after = 1u << 7,
    k_warm_suffix_burst = 1u << 8,
    k_warm_solo_wide_unsealed = 1u << 9,
};
using WarmFlags = std::uint32_t;

constexpr bool has_warm_flag(WarmFlags flags, WarmFlag f) noexcept {
    return (flags & static_cast<WarmFlags>(f)) != 0u;
}

struct WarmBatch {
    int slots = 1;
    int rows = 1;
    WarmHead head = WarmHead::greedy;
    bool record_taps = false;
    bool use_tree = false;
    bool allow_graph = true;
    int first_slot = 0;
    bool force_verify = false;
};

struct WarmDecodeConfig {
    int slots = 1;
    int first_slot = 0;
    WarmFlags flags = k_warm_none;
};

struct WarmVerifyConfig {
    int slots = 1;
    int rows = 2;
    WarmFlags flags = k_warm_none;
};

struct WarmGraphPlan {
    WarmFlags flags = k_warm_none;
    int max_slots = 0;
    int max_verify_rows = 0;
    int max_decode_m = 0;
    std::size_t vram_floor_bytes = 0;
};

struct WarmGraphProfileInput {
    bool fast_head = true;
    bool has_drafter = false;
    bool record_taps = false;
    bool use_trees = false;
    bool has_sparse_attn = false;
    bool staged_ple = false;
    int graph_layers = 0;
    int max_compress_ratio = 1;
    int drafter_warm_plans = 1;
};
static_assert(std::is_trivially_copyable_v<WarmGraphProfileInput>);

struct WarmGraphProfile {
    WarmFlags flags = k_warm_none;
    int max_decode_m = 0;
    int max_verify_rows_cap = -1;
    int max_pruned_batch_rows = k_max_pruned_batch_rows;
    int graph_layers = 0;
    int extra_solo_graphs = 0;
    int extra_verify_solo_graphs = 0;
    int extra_verify_solo_gpu_embed_graphs = 0;
    std::array<std::uint8_t, 24> step_row_buckets{};
    std::uint8_t step_row_bucket_count = 0;
    std::uint8_t solo_wide_graphs_per_bucket = 0;
    std::uint8_t solo_wide_graphs_above_pruned = 0;
    std::uint8_t drafter_warm_plans = 1;
    bool solo_wide_requires_gpu_embed = false;
    bool doubles_sparse_batches = false;
    bool solo_requires_unsealed_kv = false;

    constexpr bool empty() const noexcept {
        return flags == k_warm_none && max_decode_m == 0 && max_verify_rows_cap == -1 &&
               max_pruned_batch_rows == k_max_pruned_batch_rows && graph_layers == 0 &&
               extra_solo_graphs == 0 && extra_verify_solo_graphs == 0 &&
               extra_verify_solo_gpu_embed_graphs == 0 && step_row_bucket_count == 0 &&
               solo_wide_graphs_per_bucket == 0 && solo_wide_graphs_above_pruned == 0 &&
               drafter_warm_plans == 1 && !solo_wide_requires_gpu_embed &&
               !doubles_sparse_batches && !solo_requires_unsealed_kv;
    }

    constexpr bool operator==(const WarmGraphProfile&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<WarmGraphProfile>);

template <std::size_t N>
constexpr void set_step_row_buckets(WarmGraphProfile& profile,
                                    const std::array<std::uint8_t, N>& buckets) noexcept {
    static_assert(N <= std::tuple_size_v<decltype(WarmGraphProfile::step_row_buckets)>);
    profile.step_row_bucket_count = static_cast<std::uint8_t>(N);
    for (std::size_t i = 0; i < N; ++i) profile.step_row_buckets[i] = buckets[i];
}

constexpr int snap_step_row_bucket(int rows, const WarmGraphProfile& profile) noexcept {
    const std::size_t count =
        std::min<std::size_t>(profile.step_row_bucket_count, profile.step_row_buckets.size());
    if (count == 0u || rows <= 0) return rows;
    for (std::size_t i = 0; i < count; ++i) {
        const int b = static_cast<int>(profile.step_row_buckets[i]);
        if (rows <= b) return b;
    }
    const int max_bucket = static_cast<int>(profile.step_row_buckets[count - 1u]);
    return rows > max_bucket ? rows : max_bucket;
}

void for_each_decode_graph(const WarmDecodeConfig& cfg,
                           FunctionRef<void(const WarmBatch&)> emit);

void for_each_verify_graph(const WarmVerifyConfig& cfg,
                           FunctionRef<void(const WarmBatch&)> emit);

void for_each_warm_graph(const WarmGraphPlan& plan, std::span<const int> slot_buckets,
                         std::span<const int> verify_row_buckets,
                         FunctionRef<void(const WarmBatch&)> emit);

constexpr WarmGraphProfile default_warm_graph_profile(bool has_drafter) noexcept {
    WarmFlags flags = k_warm_fast_head | k_warm_second_slot | k_warm_topk_verify;
    if (has_drafter) flags |= k_warm_record_taps;
    return WarmGraphProfile{
        .flags = flags,
        .max_decode_m = 8,
    };
}

constexpr std::size_t step_graph_cache_capacity(std::size_t warm_graphs,
                                                bool dual_dispatch) noexcept {
    const std::size_t mult = dual_dispatch ? std::size_t{2} : std::size_t{1};
    const std::size_t base = warm_graphs * mult;
    const std::size_t margin = base / std::size_t{8} > std::size_t{16} ? (base / std::size_t{8})
                                                                       : std::size_t{16};
    const std::size_t total = base + margin;
    return total > std::size_t{64} ? total : std::size_t{64};
}

std::uint64_t warm_batch_graph_key(const WarmBatch& batch,
                                   const WarmGraphProfile& profile) noexcept;

struct GraphCostFlags {
    bool dual_dispatch = false;
    bool trim_inactive = false;
    bool embed_on_host = false;
    bool kv_is_sealed = false;
    SoloWideMode solo_wide = SoloWideMode::none;
};

constexpr bool solo_wide_enabled(const WarmGraphProfile& profile,
                                 GraphCostFlags flags) noexcept {
    return profile.solo_wide_graphs_per_bucket > 0 && flags.solo_wide != SoloWideMode::none &&
           (!profile.solo_wide_requires_gpu_embed || !flags.embed_on_host) &&
           (!profile.solo_requires_unsealed_kv || !flags.kv_is_sealed) &&
           !(flags.kv_is_sealed && has_warm_flag(profile.flags, k_warm_solo_wide_unsealed));
}

constexpr int max_solo_wide_verify_rows(const WarmGraphProfile& profile,
                                        GraphCostFlags flags) noexcept {
    if (!solo_wide_enabled(profile, flags)) return 0;
    const auto buckets = solo_wide_warm_buckets(flags.solo_wide);
    if (buckets.empty()) return 0;
    const int widest = buckets.back();
    return widest > profile.max_decode_m ? widest : 0;
}

std::size_t count_warm_graphs(const WarmGraphProfile& profile, const PoolConfig& pool,
                              bool has_drafter, GraphCostFlags flags = {});

std::size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                const PoolConfig& pool, const WarmGraphProfile& profile = {},
                                GraphCostFlags flags = {});

std::size_t estimate_second_graph_set_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                            const PoolConfig& pool,
                                            const WarmGraphProfile& profile,
                                            std::size_t measured_first_set_bytes,
                                            int extra_resident_verify_pairs = 0,
                                            GraphCostFlags flags = {});

struct ElasticFillHeadroomConfig {
    std::size_t planned_graph_bytes = 0;
    std::size_t graph_pool_reserved_bytes = 0;
    bool use_cuda_graphs = false;
    bool graphs_captured = false;
    std::size_t pending_second_graph_set_bytes = 0;
    std::size_t reserved_vram_grow_bytes = 0;
    bool add_dual_cap_safety = false;
};
static_assert(std::is_trivially_copyable_v<ElasticFillHeadroomConfig>);

struct ElasticFillHeadroom {
    std::size_t floor_bytes = 0;
    std::size_t cap_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<ElasticFillHeadroom>);

ElasticFillHeadroom plan_elastic_fill_headroom(
    const ElasticFillHeadroomConfig& cfg) noexcept;

}  // namespace seppia::mem
