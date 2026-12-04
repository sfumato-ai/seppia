#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace seppia::kernels::gdn::detail {

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <class OutT>
__device__ __forceinline__ void store_out(OutT* dst, float v) {
    if constexpr (std::is_same_v<OutT, float>) {
        *dst = v;
    } else {
        *dst = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x), bf16_lo_to_f32(u.y),
                       bf16_hi_to_f32(u.y));
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    const uint2 u = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

template <bool k_tiled_heads>
__device__ __forceinline__ int key_head_of(int v_head, int k_heads, int v_per_k) {
    if constexpr (k_tiled_heads) {
        return v_head % k_heads;
    } else {
        return v_head / v_per_k;
    }
}

inline void validate_delta_shape(const Shape& s, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const void* out, int tokens) {
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn: head_dim must be 64 or 128");
    }
    if (tokens < 0) {
        throw std::invalid_argument("gdn: negative token count");
    }
    if (tokens == 0) return;
    if (!q || !k || !v || !out) {
        throw std::invalid_argument("gdn: null q, k, v, or out pointer");
    }
    if (q_stride < s.key_dim() || k_stride < s.key_dim() || v_stride < s.value_dim()) {
        throw std::invalid_argument("gdn: stride smaller than head projection dim");
    }
    if ((q_stride & 3) != 0 || (k_stride & 3) != 0 || (v_stride & 3) != 0) {
        throw std::invalid_argument("gdn: strides must be multiples of 4");
    }
}

}  // namespace seppia::kernels::gdn::detail
