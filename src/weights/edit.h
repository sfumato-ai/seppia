#pragma once

#include "seppia/edit.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace seppia::weights {

inline constexpr std::size_t k_no_edit_offset = (std::numeric_limits<std::size_t>::max)();

struct EditVisitOffsets {
    std::size_t ablation_dir_off = k_no_edit_offset;
    std::size_t ablation_detector_off = k_no_edit_offset;
    std::size_t ablation_params_off = k_no_edit_offset;
    std::size_t steer_vec_off = k_no_edit_offset;
    float steer_alpha = 0.0f;
    edit::AblationKind ablation = edit::AblationKind::none;

    constexpr bool has_ablation() const noexcept { return ablation != edit::AblationKind::none; }
    constexpr bool has_steer() const noexcept {
        return steer_vec_off != k_no_edit_offset && steer_alpha != 0.0f;
    }
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

struct ParsedEditPlan {
    edit::Kind kind = edit::Kind::none;
    uint64_t hash = 0;
    int hidden = 0;
    std::vector<EditVisitOffsets> attn;
    std::vector<EditVisitOffsets> mlp;
    std::vector<std::byte> blob;
};

ParsedEditPlan parse_edit(const edit::Settings& settings, const ModelConfig& config);

#if defined(SEPPIA_HAS_CUDA)
edit::Plan upload_edit(const ParsedEditPlan& parsed, Stream stream, const ModelConfig& config);
#endif

}  // namespace seppia::weights
