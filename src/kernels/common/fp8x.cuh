#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

#include "core/convert.h"
#include "kernels/common/arch.cuh"

namespace seppia::kernels::fp8x {

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_sw(uint32_t u) {
    // Bit-places E4M3 fields into FP16 (2^-8 scaled, subnormals preserved), multiplies by 2^8 (0x5C00),
    // and maps 0x7F/0xFF (0x5F80/0xDF80) to FP16 qNaN (0x7F80/0xFF80).
    const uint32_t w = __byte_perm(u, 0u, 0x4140u);
    const uint32_t b = ((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u);
    const __half2 scale = __halves2half2(__ushort_as_half(0x5C00), __ushort_as_half(0x5C00));
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&b), scale);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&h2);
    const uint32_t nan_bit = ((raw & 0x7FFF7FFFu) + 0x20802080u) & 0x80008000u;
    return raw | (nan_bit >> 2);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#else
    return e4m3x2_to_f16x2_sw(u);
#endif
}

__device__ __forceinline__ uint32_t f16x2_e4m3_to_bf16x2(uint32_t h) {
    // E4M3 subnormals normalize in FP16 (e16 in [6..23]); SWAR shift+bias preserves all 14 subnormals and qNaN.
    const uint32_t sign = h & 0x80008000u;
    const uint32_t mag = h & 0x7FFF7FFFu;
    const uint32_t nz = (mag + 0x7FFF7FFFu) & 0x80008000u;
    const uint32_t nan = (mag + 0x04000400u) & 0x80008000u;
    const uint32_t m = (nz >> 4) + (nan >> 4);
    const uint32_t bias = (m << 3) - m;
    return sign | (((mag >> 3) & 0x0FFF0FFFu) + bias);
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_sw(uint32_t u) {
    // Bit-places E4M3 into BF16 (2^-120 scaled, subnormals preserved), scales by 2^120 (+ -0.0),
    // and maps 0x7F/0xFF (|r| = 0x43F0 > 0x43E0 as FP16x2) to BF16 qNaN (0x7FFF/0xFFFF).
    uint32_t r;
    asm("{\n\t"
        ".reg .b32 w, c0, c1;\n\t"
        "prmt.b32 w, %1, 0, 0x1404;\n\t"
        "and.b32 %0, w, 0x7F007F00;\n\t"
        "shr.u32 %0, %0, 4;\n\t"
        "and.b32 w, w, 0x80008000;\n\t"
        "or.b32 %0, %0, w;\n\t"
        "mov.b32 c0, 0x7B807B80;\n\t"
        "mov.b32 c1, 0x80008000;\n\t"
        "fma.rn.bf16x2 %0, %0, c0, c1;\n\t"
        "and.b32 w, %0, 0x7FFF7FFF;\n\t"
        "mov.b32 c0, 0x43E043E0;\n\t"
        "set.gt.u32.f16x2 w, w, c0;\n\t"
        "and.b32 w, w, 0x7FFF7FFF;\n\t"
        "or.b32 %0, %0, w;\n\t"
        "}"
        : "=&r"(r)
        : "r"(u));
    return r;
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    uint32_t r;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // Plain sm_120 fallback keeps 72-reg moe_down_16_4wred_kernel at 0 spills.
    return f16x2_e4m3_to_bf16x2(e4m3x2_to_f16x2(u));
#else
    return e4m3x2_to_bf16x2_sw(u);
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t u) {
    const uint32_t h = e4m3x2_to_f16x2(u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t u, float* out) {
    const float2 lo = e4m3x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
    const float2 hi = e4m3x2_to_f32x2(static_cast<uint16_t>(u >> 16));
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = hi.x;
    out[3] = hi.y;
}

__device__ __forceinline__ void unpack_e4m3x16(const uint4& v, float* out) {
    unpack_e4m3x4(v.x, out + 0);
    unpack_e4m3x4(v.y, out + 4);
    unpack_e4m3x4(v.z, out + 8);
    unpack_e4m3x4(v.w, out + 12);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_sw(float lo, float hi) {
    return static_cast<uint16_t>(seppia::f32_to_fp8_e4m3(lo)) |
           (static_cast<uint16_t>(seppia::f32_to_fp8_e4m3(hi)) << 8);
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(x), "f"(0.0f));
    return static_cast<uint8_t>(r);
#else
    return seppia::f32_to_fp8_e4m3(x);
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // PTX packs 2nd source (%1=lo) into bits [7:0] and 1st source (%2=hi) into bits [15:8].
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
    return static_cast<uint16_t>(r);
#else
    return f32x2_to_e4m3x2_sw(lo, hi);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    return static_cast<uint32_t>(f32x2_to_e4m3x2(a, b)) |
           (static_cast<uint32_t>(f32x2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ float dot_e4m3x4_bf16(uint32_t w, uint32_t xlo, uint32_t xhi,
                                                 float acc) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    const uint32_t lo = e4m3x2_to_bf16x2(w & 0xFFFFu);
    acc = fmaf(__uint_as_float(lo << 16), __uint_as_float(xlo << 16), acc);
    acc = fmaf(__uint_as_float(lo & 0xFFFF0000u), __uint_as_float(xlo & 0xFFFF0000u), acc);
    const uint32_t hi = e4m3x2_to_bf16x2(w >> 16);
    acc = fmaf(__uint_as_float(hi << 16), __uint_as_float(xhi << 16), acc);
    acc = fmaf(__uint_as_float(hi & 0xFFFF0000u), __uint_as_float(xhi & 0xFFFF0000u), acc);
    return acc;
#else
    const float2 lo = e4m3x2_to_f32x2(static_cast<uint16_t>(w & 0xFFFFu));
    acc = fmaf(lo.x, __uint_as_float(xlo << 16), acc);
    acc = fmaf(lo.y, __uint_as_float(xlo & 0xFFFF0000u), acc);
    const float2 hi = e4m3x2_to_f32x2(static_cast<uint16_t>(w >> 16));
    acc = fmaf(hi.x, __uint_as_float(xhi << 16), acc);
    acc = fmaf(hi.y, __uint_as_float(xhi & 0xFFFF0000u), acc);
    return acc;
#endif
}

__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    return seppia::e4m3_pos_to_f32(u);
}

__device__ __forceinline__ float e4m3_round(float x) {
    return e4m3x2_to_f32x2(static_cast<uint16_t>(f32_to_e4m3(x))).x;
}

__device__ __forceinline__ void amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (isfinite(amax) && amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = static_cast<uint8_t>(e + 127);
        inv = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
    } else {
        ue8m0 = 0x7Fu;
        inv = 0.0f;
    }
}

__device__ __forceinline__ std::size_t sf_128x4_swizzle_idx(int r, int k_blk, int k_sf_tiles) {
    const int r_tile = r >> 7;
    const int r_in = r & 127;
    const int k_tile = k_blk >> 2;
    const int k_in = k_blk & 3;
    const int sub_r = r_in & 31;
    const int grp4 = r_in >> 5;
    return (static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(k_sf_tiles) +
            static_cast<std::size_t>(k_tile)) *
               512u +
           static_cast<std::size_t>(sub_r * 16 + grp4 * 4 + k_in);
}

}  // namespace seppia::kernels::fp8x
