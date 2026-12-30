#pragma once

#include "mem/pool.h"

#include <cstddef>

namespace seppia::mem {

inline constexpr int k_initial_auto_expand_verify_rows = 48;
inline constexpr std::size_t k_dual_cap_safety_bytes = k_min_safety_bytes / 2u;
inline constexpr std::size_t k_prepare_graph_per_layer_per_graph_bytes = std::size_t{176} << 10;

std::size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                const PoolConfig& pool, int expected_warm_graph_count = 0,
                                bool dual_dispatch_graphs = false);

std::size_t estimate_second_graph_set_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                            const PoolConfig& pool, int expected_warm_graph_count,
                                            std::size_t measured_first_set_bytes,
                                            int extra_resident_verify_pairs = 0,
                                            bool trim_inactive = false);

std::size_t elastic_fill_headroom_bytes(
    std::size_t planned_graph_bytes, std::size_t graph_pool_reserved_bytes, bool use_cuda_graphs,
    bool graphs_captured = false, std::size_t pending_second_graph_set_bytes = 0) noexcept;

}  // namespace seppia::mem
