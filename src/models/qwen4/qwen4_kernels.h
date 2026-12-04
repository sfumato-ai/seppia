#pragma once

#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream);

void hc_silu_div_and_inject(const __nv_bfloat16* src, __nv_bfloat16* lo_out, float* inject_out,
                            int tokens, int lo_dim, int hc_count, bool merged_inject,
                            cudaStream_t stream);

void hc_inject_gate(const __nv_bfloat16* raw_inject, float* inject_out, int tokens, int hc_count,
                    cudaStream_t stream);

void hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream);

void hc_post_combine(__nv_bfloat16* hc_state, const __nv_bfloat16* block_out, const float* inject_w,
                     int tokens, int hidden, int hc_count, cudaStream_t stream);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1);

void moe_add_gated_shared(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                          const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                          __nv_bfloat16* dst, int tokens, int hidden, cudaStream_t stream);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream);

void hc_contract_to_tap(const __nv_bfloat16* hc_state, uint16_t* taps, int tokens, int hidden,
                        int hc_count, int num_taps, int tap_slot, cudaStream_t stream);

}  // namespace seppia::models::qwen4::kernels_q4
