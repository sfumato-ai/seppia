#pragma once

#include "spec/dflash2/dflash2.h"

#include <algorithm>
#include <cstddef>

namespace seppia::spec::dflash2 {

inline constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;
inline constexpr float k_default_step_cost_ratio = 0.095f;
inline constexpr float k_default_c0_ratio = 0.80f;
inline constexpr int k_min_selector_top_k = 16;
inline constexpr int k_suffix_t1_min_len = 8;

struct Scratch {
    std::size_t draft = 0;
    std::size_t commit = 0;

    constexpr std::size_t peak() const noexcept { return std::max(draft, commit); }
};

Scratch measure_scratch(const Config& cfg, const WeightSet& weights, const PlacementInput& in,
                        const ShortlistTierPlan& plan, CompactQ4 compact);

inline nn::Linear make_linear_desc(int rows, int cols, weights::QuantFormat fmt,
                                   const gpu::Facts* facts, const gpu::Paths* paths,
                                   int int4_group_elems = 128) noexcept {
    nn::Linear lin{};
    const int group_elems = (fmt == weights::QuantFormat::int4) ? int4_group_elems : 0;
    lin.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, rows, cols, group_elems, fmt};
    lin.facts = facts;
    lin.paths = paths;
    lin.chunk_rows = k_ctx_chunk_rows;
    lin.blas_workspace_bytes = k_blas_ws_bytes;
    lin.prefer_a16_decode = true;
    return lin;
}

}  // namespace seppia::spec::dflash2
