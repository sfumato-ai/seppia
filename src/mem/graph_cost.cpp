#include "mem/graph_cost.h"

#include "core/checked.h"
#include "seppia/memory_cost.h"

#include <algorithm>
#include <cstddef>

namespace seppia::mem {
namespace {

constexpr std::size_t k_prepare_graph_context_baseline_bytes = std::size_t{16} << 20;
constexpr int k_prepare_verify_base_rows = 32;
constexpr int k_prepare_verify_bucket_step_rows = 16;
constexpr int k_prepare_verify_max_rows_per_slot = 16;
constexpr std::size_t k_prepare_drafter_graph_bytes = std::size_t{32} << 20;
constexpr std::size_t k_prepare_drafter_batch8_graph_bytes = std::size_t{12} << 20;

}  // namespace

std::size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                const PoolConfig& pool, int expected_warm_graph_count,
                                bool dual_dispatch_graphs) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t layers = static_cast<std::size_t>(num_layers);
    const std::size_t extra_buckets =
        static_cast<std::size_t>(std::max(0, warm_slot_bucket_count(pool.max_slots) - 1));
    const int capped_verify_rows =
        std::min(pool.max_spec_verify_rows,
                 std::max(k_initial_auto_expand_verify_rows,
                          std::max(1, pool.max_slots) * k_prepare_verify_max_rows_per_slot));
    const std::size_t extra_verify_buckets =
        capped_verify_rows > k_prepare_verify_base_rows
            ? static_cast<std::size_t>(
                  (capped_verify_rows - k_prepare_verify_base_rows +
                   k_prepare_verify_bucket_step_rows - 1) /
                  k_prepare_verify_bucket_step_rows)
            : std::size_t{0};
    constexpr std::size_t k_base_decode_graphs = 3;
    const std::size_t second_slot_graphs = extra_buckets > 0 ? std::size_t{2} : std::size_t{0};
    const std::size_t default_decode_graphs = checked::add(
        checked::add(k_base_decode_graphs, second_slot_graphs),
        checked::mul(extra_buckets, std::size_t{2}));
    const std::size_t verify_slot_buckets = std::max<std::size_t>(1, extra_buckets);
    const std::size_t verify_heads_per_pair = has_drafter ? std::size_t{2} : std::size_t{1};
    const std::size_t verify_graphs =
        checked::mul(checked::mul(extra_verify_buckets, verify_slot_buckets), verify_heads_per_pair);
    std::size_t total_graphs = checked::add(default_decode_graphs, verify_graphs);
    if (expected_warm_graph_count > 0) {
        const std::size_t target_graphs = static_cast<std::size_t>(expected_warm_graph_count);
        const std::size_t solo_base =
            has_drafter ? std::min<std::size_t>(target_graphs / 3u, std::size_t{36})
                        : std::min(target_graphs, default_decode_graphs);
        if (extra_buckets == 0 || target_graphs <= solo_base) {
            total_graphs = std::max(total_graphs, checked::add(solo_base, verify_graphs));
        } else {
            constexpr std::size_t k_ref_extra_buckets = 5;
            const std::size_t eff_buckets = std::min(extra_buckets, k_ref_extra_buckets);
            const std::size_t extra_target = target_graphs - solo_base;
            const std::size_t scaled_extra =
                (checked::mul(extra_target, eff_buckets) + k_ref_extra_buckets - 1) /
                k_ref_extra_buckets;
            total_graphs = std::max(total_graphs, checked::add(solo_base, scaled_extra));
        }
    }
    const std::size_t dispatch_sets = dual_dispatch_graphs ? std::size_t{2} : std::size_t{1};
    const std::size_t graph_bytes = checked::mul(
        checked::mul(checked::mul(layers, total_graphs), dispatch_sets),
        k_prepare_graph_per_layer_per_graph_bytes);
    const std::size_t drafter_bytes =
        has_drafter
            ? checked::add(k_prepare_drafter_graph_bytes,
                           pool.neural_slots >= 8 ? k_prepare_drafter_batch8_graph_bytes
                                                  : std::size_t{0})
            : std::size_t{0};
    return checked::add(k_prepare_graph_context_baseline_bytes,
                        checked::add(graph_bytes, drafter_bytes));
}

std::size_t estimate_second_graph_set_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                            const PoolConfig& pool, int expected_warm_graph_count,
                                            std::size_t measured_first_set_bytes,
                                            int extra_resident_verify_pairs,
                                            bool trim_inactive) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t extra_pairs =
        static_cast<std::size_t>(std::max(0, extra_resident_verify_pairs));
    const std::size_t extra_verify_graphs =
        extra_pairs > 0 ? std::max<std::size_t>(checked::mul(extra_pairs, std::size_t{2}),
                                                std::size_t{6})
                        : std::size_t{0};
    const std::size_t extra_verify_bytes =
        checked::mul(checked::mul(static_cast<std::size_t>(num_layers), extra_verify_graphs),
                     k_prepare_graph_per_layer_per_graph_bytes);
    const std::size_t extra_drafter_bytes =
        (has_drafter && extra_pairs > 0)
            ? checked::mul(k_prepare_drafter_graph_bytes, std::size_t{2})
            : std::size_t{0};
    const std::size_t incremental_bytes = sat_add(extra_verify_bytes, extra_drafter_bytes);
    if (trim_inactive) return incremental_bytes;
    if (measured_first_set_bytes > 0) {
        const std::size_t measured_with_margin =
            sat_add(measured_first_set_bytes, measured_first_set_bytes / 8u);
        return sat_add(measured_with_margin, incremental_bytes);
    }
    const std::size_t single = prepare_graph_bytes(num_layers, true, has_drafter, pool,
                                                   expected_warm_graph_count, false);
    const std::size_t dual = prepare_graph_bytes(num_layers, true, has_drafter, pool,
                                                 expected_warm_graph_count, true);
    const std::size_t planned_second = sat_sub(dual, single);
    return sat_add(planned_second, incremental_bytes);
}

std::size_t elastic_fill_headroom_bytes(
    std::size_t planned_graph_bytes, std::size_t graph_pool_reserved_bytes, bool use_cuda_graphs,
    bool graphs_captured, std::size_t pending_second_graph_set_bytes) noexcept {
    if (!use_cuda_graphs) return k_min_safety_bytes;
    if (graphs_captured) {
        return std::max(k_min_safety_bytes, pending_second_graph_set_bytes);
    }
    const std::size_t unspent_graph_bytes =
        sat_sub(planned_graph_bytes, graph_pool_reserved_bytes);
    return std::max({k_min_safety_bytes, unspent_graph_bytes, pending_second_graph_set_bytes});
}

}  // namespace seppia::mem
