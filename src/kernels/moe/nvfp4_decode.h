#pragma once

#include "core/math.h"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {

bool supports_nvfp4_bf16tc_decode(const Expert& expert, int m, const Shape& shape) noexcept;

void up_nvfp4_bf16tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                     uint16_t* out_bf16, const Workspace* ws, const LaunchPolicy& policy,
                     cudaStream_t stream, const Shape& shape = {},
                     const float2* delta_gu = nullptr);

void down_nvfp4_bf16tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                       const Expert& expert, const float* conv_w, float* conv_state,
                       float* out_f32, float* conv_hist_f32, const uint64_t* tree_mask,
                       const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream,
                       const Shape& shape = {}, const float* y_shared = nullptr);

void down_nvfp4_bf16tc_slots(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                             const Expert& expert, float* slots_f32, const Workspace& ws,
                             const LaunchPolicy& policy, cudaStream_t stream,
                             const Shape& shape = {});

void down_nvfp4_bf16tc_residual(const uint16_t* act_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, float* dst_f32,
                                const float* y_shared, const float* scale, const Workspace& ws,
                                const LaunchPolicy& policy, cudaStream_t stream,
                                const Shape& shape = {});

void down_nvfp4_bf16tc_sigmoid_gate(const uint16_t* act_bf16, int m, const int32_t* idx,
                                    const float* wts, const Expert& expert, float* dst_f32,
                                    const float* y_shared, const float* gate, bool per_token_gate,
                                    const Workspace& ws, const LaunchPolicy& policy,
                                    cudaStream_t stream, const Shape& shape = {});

struct HcWrite {
    void* hc_state = nullptr;
    const float* hc_inject = nullptr;
    const void* y_shared = nullptr;
    const void* shared_gate = nullptr;
    int hc_count = 4;
    bool state_is_f32 = false;
    bool y_shared_is_f32 = false;
    bool shared_gate_is_f32 = false;
};

void down_nvfp4_bf16tc_hc_write(const uint16_t* act_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const HcWrite& hc,
                                const Workspace& ws, const LaunchPolicy& policy,
                                cudaStream_t stream, const Shape& shape = {});

const float* up_down_nvfp4_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                 const float* wts, const Expert& expert, const Workspace& ws,
                                 const LaunchPolicy& policy, cudaStream_t stream,
                                 const Shape& shape = {}, const float2* delta_gu = nullptr);

}  // namespace seppia::kernels::moe
