#pragma once

#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn::detail {

template <class OutT>
__device__ __forceinline__ void store_out(OutT* dst, float v) {
    if constexpr (std::is_same_v<OutT, float>) {
        *dst = v;
    } else {
        *dst = __float2bfloat16_rn(v);
    }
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
    SEPPIA_CHECK(s.k_heads > 0 && s.v_heads > 0 && (s.v_heads % s.k_heads) == 0,
                 "gdn: invalid head counts");
    SEPPIA_CHECK(s.head_dim == 128 || s.head_dim == 64, "gdn: head_dim must be 64 or 128");
    SEPPIA_CHECK(tokens >= 0, "gdn: negative token count");
    if (tokens == 0) return;
    SEPPIA_CHECK(q && k && v && out, "gdn: null q, k, v, or out pointer");
    SEPPIA_CHECK(q_stride >= s.key_dim() && k_stride >= s.key_dim() && v_stride >= s.value_dim(),
                 "gdn: stride smaller than head projection dim");
    SEPPIA_CHECK((q_stride & 3) == 0 && (k_stride & 3) == 0 && (v_stride & 3) == 0,
                 "gdn: strides must be multiples of 4");
}

}  // namespace seppia::kernels::gdn::detail
