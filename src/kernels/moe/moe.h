#pragma once

#include "kernels/moe/moe_host.h"

#include <cuda_runtime.h>

namespace seppia::kernels::moe {

enum class UpPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

UpPath pick_up_path(const Expert& expert, int m, const Shape& shape, const float2* delta_gu,
                    const Workspace* ws) noexcept;

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
        uint16_t* out_bf16, const LaunchConfig& policy, cudaStream_t stream,
        const Shape& shape = {}, const float2* delta_gu = nullptr,
        const Workspace* ws = nullptr);

enum class DownPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

DownPath pick_down_path(const Expert& expert, int m, const Shape& shape, const float* conv_w,
                        const Workspace& ws) noexcept;

bool supports_fused_s8tc_decode(const Expert& expert, int m, const Shape& shape) noexcept;

bool supports_fused_s8tc_shared_decode(const Expert& expert, const SharedExpert& shared, int m,
                                       const Shape& shape) noexcept;

void up_down_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint64_t* tree_mask, const Workspace& ws,
                  const LaunchConfig& policy, cudaStream_t stream, const Shape& shape = {},
                  const float2* delta_gu = nullptr, const int32_t* x_q8_qs = nullptr,
                  const float* x_q8_ds = nullptr, cudaEvent_t down_ready = nullptr);

const float* up_down_s8tc_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const Workspace& ws,
                                const LaunchConfig& policy, cudaStream_t stream,
                                const Shape& shape = {}, const float2* delta_gu = nullptr,
                                const int32_t* x_q8_qs = nullptr,
                                const float* x_q8_ds = nullptr,
                                const SharedExpert* shared = nullptr,
                                cudaEvent_t down_ready = nullptr);

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const LaunchConfig& policy,
          cudaStream_t stream, const Shape& shape = {});

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint64_t* tree_mask, const Workspace& ws,
               const LaunchConfig& policy, cudaStream_t stream, const Shape& shape = {});

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols, ExpertFormat format,
                     uint16_t* out_bf16, cudaStream_t stream,
                     ExpertLayout layout = ExpertLayout::row_major);

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, ExpertFormat format,
                         cudaStream_t stream);

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, cudaStream_t stream, const Shape& shape = {},
          RouterScore score = RouterScore::sigmoid, float routed_scaling_factor = 1.0f,
          const float* bias_alt_f32 = nullptr, const uint8_t* alt_bias_mask = nullptr,
          const int32_t* active_rows_dev = nullptr);

void route(const int32_t* idx, int tokens, const RouteWork& work, cudaStream_t stream);

void wgemm_gate_up(const Expert& expert, const uint16_t* x_bf16, int tokens, const RouteWork& work,
                   uint16_t* act_bf16, const LaunchConfig& policy, cudaStream_t stream,
                   const float2* delta_gu = nullptr);

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens, const RouteWork& work,
                uint16_t* down_bf16, const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_nvfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_nvfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, float* out_factors, cudaStream_t stream);

void wgemm_gate_up_nvfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         const float* x_factors, int tokens, const RouteWork& work,
                         uint16_t* act_bf16, const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_nvfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      const float* act_factors, int tokens, const RouteWork& work,
                      uint16_t* down_bf16, const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_mxfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_mxfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, cudaStream_t stream);

void wgemm_gate_up_mxfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         int tokens, const RouteWork& work, uint16_t* act_bf16,
                         const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_mxfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      int tokens, const RouteWork& work, uint16_t* down_bf16,
                      const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_mxfp4_w4a8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                                const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert& expert, const uint8_t* x_codes,
                                    const uint8_t* x_scales, int tokens, const RouteWork& work,
                                    uint8_t* act_mx_codes, uint8_t* act_mx_scales,
                                    const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_mxfp4_w4a8(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_mxfp8_120a_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                                const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_mxfp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, cudaStream_t stream);

void wgemm_gate_up_mxfp8_120a(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                              int tokens, const RouteWork& work, uint16_t* act_bf16,
                              const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_mxfp8_120a(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_fp8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                         const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8, float* out_scales,
                  cudaStream_t stream);

void wgemm_gate_up_fp8(const Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_fp8(const Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_int8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                          const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_scales,
                   cudaStream_t stream);

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchConfig& policy, cudaStream_t stream);

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchConfig& policy, cudaStream_t stream);

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                        const LaunchConfig& policy, const Shape& shape = {}) noexcept;

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 cudaStream_t stream);

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds, int tokens,
                      const RouteWork& work, uint16_t* act_bf16, const LaunchConfig& policy,
                      cudaStream_t stream);

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds, int tokens,
                   const RouteWork& work, uint16_t* down_bf16, const LaunchConfig& policy,
                   cudaStream_t stream);

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             cudaStream_t stream, const Shape& shape = {});

void combine_masked_add_f32(const uint16_t* down_bf16, const float* wts, const int32_t* idx,
                            const int32_t* slot_map, int slot_begin, int slot_end, int tokens,
                            float* out_f32, bool zero_init, cudaStream_t stream,
                            const Shape& shape = {});

void lora_gate_up_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const ExpertLora& lora,
                         float2* delta_gu, float* z_buf, const Shape& shape, cudaStream_t stream);

void lora_gate_up_prefill(const uint16_t* x_bf16, int tokens, const int32_t* idx,
                          const RouteWork& work, const ExpertLora& lora, float2* delta_gu,
                          float* z_buf, const Shape& shape, cudaStream_t stream);

void lora_down_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                      const ExpertLora& lora, const float* conv_w, float* conv_state,
                      float* out_f32, float* conv_hist_f32, const uint64_t* tree_mask,
                      float* z_buf, float* z_sum, const Shape& shape, cudaStream_t stream);

void lora_down_prefill(const uint16_t* act_bf16, int tokens, const int32_t* idx, const float* wts,
                       const RouteWork& work, const ExpertLora& lora, uint16_t* out_bf16,
                       int32_t* slot_to_pos, float* z_buf, float* z_sum, const Shape& shape,
                       cudaStream_t stream);

bool exl3_supports_v2(const Expert& expert, int m, const Shape& shape) noexcept;

std::size_t exl3_v2_scratch_bytes(int m, const Shape& shape) noexcept;

const float* exl3_up_down_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                                const Expert& expert, void* ws, std::size_t ws_bytes,
                                const LaunchConfig& policy, cudaStream_t stream,
                                const Shape& shape = {}, uint16_t* opt_act_bf16 = nullptr);

void exl3_reduce_slots_f32(const float* slot_partials, int m, int top_k, int hidden, float* out_f32,
                           cudaStream_t stream);

bool exl3_prefill_v2_supported(const Expert& expert, const Shape& shape) noexcept;

void exl3_prefill_rot_x(const uint16_t* x_bf16, int tokens, const void* w13_suh_f16,
                        uint16_t* xh_f16, int hidden, cudaStream_t stream);

void exl3_wgemm_gate_up_v2(const Expert& expert, const uint16_t* xh_f16, int tokens,
                           const RouteWork& work, uint16_t* act_xh_f16, cudaStream_t stream,
                           uint16_t* opt_act_bf16 = nullptr);

void exl3_wgemm_down_v2(const Expert& expert, const uint16_t* act_xh_f16, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, cudaStream_t stream);

}  // namespace seppia::kernels::moe
