#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia::weights::edit {

enum class AblationKind : uint8_t {
    none,
    plain,
    gated,
    detected,
};

struct Visit {
    const float* ablation_dir = nullptr;
    const float* ablation_detector = nullptr;
    const float* ablation_params = nullptr;
    const float* steer_vec = nullptr;
    float steer_alpha = 0.0f;
    AblationKind ablation = AblationKind::none;

#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool has_ablation() const noexcept { return ablation != AblationKind::none; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool has_steer() const noexcept { return steer_vec != nullptr && steer_alpha != 0.0f; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr bool is_active() const noexcept { return has_ablation() || has_steer(); }
};

static_assert(std::is_trivially_copyable_v<Visit>);
static_assert(sizeof(Visit) <= 40);

}  // namespace seppia::weights::edit
