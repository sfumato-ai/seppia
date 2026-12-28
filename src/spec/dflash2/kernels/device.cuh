#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::spec::dflash2::kernels::detail {

__device__ __forceinline__ uint4 load_dep_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return seppia::kernels::pdl_load_dep_u4(ptr);
#else
    return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t load_dep_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint2 load_dep_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ int64_t load_dep_i64(const int64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return seppia::kernels::pdl_load_dep_i64(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float dot_wf8_bf16x8(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], seppia::kernels::bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], seppia::kernels::bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], seppia::kernels::bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], seppia::kernels::bf16_hi_to_f32(xv.y), acc);
    acc = fmaf(wf[4], seppia::kernels::bf16_lo_to_f32(xv.z), acc);
    acc = fmaf(wf[5], seppia::kernels::bf16_hi_to_f32(xv.z), acc);
    acc = fmaf(wf[6], seppia::kernels::bf16_lo_to_f32(xv.w), acc);
    acc = fmaf(wf[7], seppia::kernels::bf16_hi_to_f32(xv.w), acc);
    return acc;
}

__device__ __forceinline__ float dot_wf4_bf16x4(const float (&wf)[4], uint2 xv, float acc) {
    acc = fmaf(wf[0], seppia::kernels::bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], seppia::kernels::bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], seppia::kernels::bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], seppia::kernels::bf16_hi_to_f32(xv.y), acc);
    return acc;
}

// 0x4300|q encodes exact bf16 (128+q) for q in [0..15]; subtracting 136 (0x4308) yields exact (q-8).
__device__ __forceinline__ uint32_t i4_byte_to_bf16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x43004300u;
    const uint32_t bias_bits = 0x43084308u;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bias_bits);
    const __nv_bfloat162 r = __hsub2(v, b);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void apply_neox_rope_pair(float x0, float x1, int pair, int64_t pos,
                                                     float neg_2_log_theta_over_d,
                                                     __nv_bfloat16& out0, __nv_bfloat16& out1) {
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    float s = 0.0f;
    float c = 0.0f;
    seppia::kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
    out0 = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    out1 = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

}  // namespace seppia::spec::dflash2::kernels::detail
