#pragma once

#include "core/math.h"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {

inline constexpr int k_nvfp4_max_decode_m = 32;
inline constexpr int k_nvfp4_max_slots = 256;
inline constexpr std::size_t k_nvfp4_wl_bytes = 8192u;

constexpr std::size_t nvfp4_down_slots_scratch_bytes(int max_m,
                                                     const Shape& shape = {}) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
    const std::size_t part_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float), k_workspace_align_bytes);
    return wl_bytes + part_bytes;
}

constexpr std::size_t nvfp4_fp16tc_scratch_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_nvfp4_max_decode_m ? k_nvfp4_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t act_bytes = math::align_up(
        nslots * static_cast<std::size_t>(shape.inter) * sizeof(uint16_t), k_workspace_align_bytes);
    return nvfp4_down_slots_scratch_bytes(m, shape) + act_bytes;
}

bool supports_nvfp4_fp16tc_decode(const Expert& expert, int m, const Shape& shape) noexcept;

void up_nvfp4_fp16tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                     uint16_t* out_bf16, const Workspace* ws, const LaunchPolicy& policy,
                     cudaStream_t stream, const Shape& shape = {},
                     const float2* delta_gu = nullptr);

void down_nvfp4_fp16tc_slots(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                             const Expert& expert, float* slots_f32, const Workspace& ws,
                             const LaunchPolicy& policy, cudaStream_t stream,
                             const Shape& shape = {});

const float* up_down_nvfp4_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                 const float* wts, const Expert& expert, const Workspace& ws,
                                 const LaunchPolicy& policy, cudaStream_t stream,
                                 const Shape& shape = {}, const float2* delta_gu = nullptr);

}  // namespace seppia::kernels::moe
