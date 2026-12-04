#pragma once

#include "kernels/common/convert.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::common {

inline constexpr int k_max_generic_topk_experts = 65536;
inline constexpr int k_max_generic_topk = 32;

__device__ __forceinline__ bool topk_better(float v_a, int32_t id_a, float v_b, int32_t id_b) {
    if (v_a != v_b) return v_a > v_b;
    return id_a < id_b;
}

__device__ __forceinline__ void insert_topk_smem(float* sm_vals, int32_t* sm_ids, int top_k,
                                                 float v, int32_t id) {
    if (!topk_better(v, id, sm_vals[top_k - 1], sm_ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && topk_better(v, id, sm_vals[pos - 1], sm_ids[pos - 1])) {
        sm_vals[pos] = sm_vals[pos - 1];
        sm_ids[pos] = sm_ids[pos - 1];
        --pos;
    }
    sm_vals[pos] = v;
    sm_ids[pos] = id;
}

template <bool CountExperts>
__device__ __forceinline__ void block_sigmoid_topk_256(const float* __restrict__ lrow,
                                                       const float* __restrict__ bias, int experts,
                                                       int top_k, int32_t* __restrict__ irow,
                                                       float* __restrict__ wrow,
                                                       int32_t* __restrict__ counts) {
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint64_t sh_key[256];
    __shared__ float sh_sig[256];
    __shared__ int picked[k_max_generic_topk];
    __shared__ float picked_s[k_max_generic_topk];

    for (int r = 0; r < top_k; ++r) {
        uint64_t best_key = 0ULL;
        float best_sig = 0.0f;
        for (int e = tid; e < experts; e += 256) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (picked[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float s = 1.0f / (1.0f + expf(-lrow[e]));
            const float b = bias ? bias[e] : 0.0f;
            const uint32_t o = float_order_key(s + b + 0.0f);
            const uint64_t key =
                (static_cast<uint64_t>(o) << 16) | static_cast<uint64_t>(experts - 1 - e);
            if (key > best_key) {
                best_key = key;
                best_sig = s;
            }
        }
        sh_key[tid] = best_key;
        sh_sig[tid] = best_sig;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sh_key[tid + s] > sh_key[tid]) {
                sh_key[tid] = sh_key[tid + s];
                sh_sig[tid] = sh_sig[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked[r] = (experts - 1) - static_cast<int>(sh_key[0] & 0xFFFFu);
            picked_s[r] = sh_sig[0];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += picked_s[r];
        const float scale = static_cast<float>(top_k) / (sum + 1e-20f);
        for (int r = 0; r < top_k; ++r) {
            irow[r] = picked[r];
            wrow[r] = picked_s[r] * scale;
            if constexpr (CountExperts) {
                if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
            }
        }
    }
}

}  // namespace seppia::kernels::common
