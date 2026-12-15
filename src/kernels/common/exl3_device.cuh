#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::exl3 {

inline constexpr float k_had_scale = 0.08838834764831845f;
inline constexpr uint32_t k_mcg_mult = 0xCBAC1FEDu;

template <int K>
__host__ __device__ constexpr int tile_words() noexcept {
    static_assert(K == 4 || K == 8, "exl3: only K=4 and K=8 bitrates are supported");
    return 8 * K;
}

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_stream_u32x2(const uint32_t* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t lop3_mcg(uint32_t x) {
    uint32_t r;
    // (x & 0x8FFF8FFF) ^ 0x3B603B60 — PTX lop3 truth table 0x6A = (A & B) ^ C.
    asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ uint32_t decode_mcg2(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = lop3_mcg(s0 * k_mcg_mult);
    const uint32_t x1 = lop3_mcg(s1 * k_mcg_mult);
    const uint32_t lo = __byte_perm(x0, x1, 0x5410u);
    const uint32_t hi = __byte_perm(x0, x1, 0x7632u);
    const __half2 h = __hadd2(*reinterpret_cast<const __half2*>(&lo),
                              *reinterpret_cast<const __half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_k4_mcg_words(uint32_t a, uint32_t b, uint32_t (&b0)[2],
                                                    uint32_t (&b1)[2]) {
    const uint32_t s = __funnelshift_r(b, a, 20u);
    const uint32_t s0 = (s >> 8) & 0xFFFFu;
    const uint32_t s1 = (s >> 4) & 0xFFFFu;
    const uint32_t s2 = s & 0xFFFFu;
    const uint32_t s3 = b >> 16;
    const uint32_t s4 = (b >> 12) & 0xFFFFu;
    const uint32_t s5 = (b >> 8) & 0xFFFFu;
    const uint32_t s6 = (b >> 4) & 0xFFFFu;
    const uint32_t s7 = b & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

__device__ __forceinline__ void decode_k8_mcg_words(uint32_t u0, uint32_t u1, uint32_t u2,
                                                    uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t s0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    const uint32_t s1 = u1 >> 16;
    const uint32_t s2 = (u1 >> 8) & 0xFFFFu;
    const uint32_t s3 = u1 & 0xFFFFu;
    const uint32_t s4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    const uint32_t s5 = u2 >> 16;
    const uint32_t s6 = (u2 >> 8) & 0xFFFFu;
    const uint32_t s7 = u2 & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

// Requires full-warp uniform call (0xFFFFFFFFu active mask) and 8-byte aligned tile for K=8.
template <int K>
__device__ __forceinline__ void ldg_decode_mcg(const uint32_t* tile, int lane, uint32_t (&b0)[2],
                                               uint32_t (&b1)[2]) {
    if constexpr (K == 4) {
        const uint32_t b = ld_stream_u32(tile + lane);
        const uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane + 31) & 31);
        decode_k4_mcg_words(a, b, b0, b1);
    } else {
        const uint2 v = ld_stream_u32x2(tile + (2 * lane));
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, v.y, (lane + 31) & 31);
        decode_k8_mcg_words(u0, v.x, v.y, b0, b1);
    }
}

template <int K>
__device__ __forceinline__ void smem_decode_mcg(const uint32_t* tile, int lane, uint32_t (&b0)[2],
                                                uint32_t (&b1)[2]) {
    if constexpr (K == 4) {
        const uint32_t a = tile[(lane + 31) & 31];
        const uint32_t b = tile[lane];
        decode_k4_mcg_words(a, b, b0, b1);
    } else {
        const uint32_t u0 = tile[(2 * lane + 63) & 63];
        const uint32_t u1 = tile[2 * lane];
        const uint32_t u2 = tile[2 * lane + 1];
        decode_k8_mcg_words(u0, u1, u2, b0, b1);
    }
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
}

__device__ __forceinline__ void load_f16x4(const __half* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
}

__device__ __forceinline__ void store_f16x4(__half* p, const float (&v)[4]) {
    const __half2 a = __floats2half2_rn(v[0], v[1]);
    const __half2 b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, const float (&v)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ void store_f32x4(float* p, const float (&v)[4]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void finish_had_out(float (&v)[4], int lane, const __half* svh,
                                               const __half* bias, int col) {
    fwht128(v, lane);
    float sv[4];
    load_f16x4(svh + col, sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * k_had_scale * sv[j];
    }
    if (bias != nullptr) {
        float bv[4];
        load_f16x4(bias + col, bv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += bv[j];
    }
}

}  // namespace seppia::kernels::exl3
