#pragma once

#include "models/inkling2/arch.h"
#include "seppia/edit.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace seppia::edit {

inline constexpr std::size_t k_no_offset = std::numeric_limits<std::size_t>::max();

struct VisitOffsets {
    std::size_t ablation_dir_off = k_no_offset;
    std::size_t ablation_detector_off = k_no_offset;
    std::size_t ablation_params_off = k_no_offset;
    std::size_t steer_vec_off = k_no_offset;
    float steer_alpha = 0.0f;
    AblationKind ablation = AblationKind::none;

    constexpr bool has_ablation() const noexcept { return ablation != AblationKind::none; }
    constexpr bool has_steer() const noexcept {
        return steer_vec_off != k_no_offset && steer_alpha != 0.0f;
    }
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

struct ParsedPlan {
    Kind kind = Kind::none;
    uint64_t hash = 0;
    std::array<VisitOffsets, seppia::models::inkling2::k_visits> attn{};
    std::array<VisitOffsets, seppia::models::inkling2::k_visits> mlp{};
    std::vector<std::byte> blob;
};

ParsedPlan parse(const Settings& settings);

}  // namespace seppia::edit
