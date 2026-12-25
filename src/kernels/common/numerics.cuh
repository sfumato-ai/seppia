#pragma once

#include "core/convert.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace seppia::kernels {

inline constexpr float k_f16_max = 65504.0f;
inline constexpr float k_quant_min_amax = 1e-30f;

__device__ __forceinline__ float clamp_f16_f32(float v) {
    return fminf(fmaxf(v, -k_f16_max), k_f16_max);
}

__device__ __forceinline__ __half f32_to_f16_clamped(float v) {
    return __float2half_rn(clamp_f16_f32(v));
}

__device__ __forceinline__ __half2 f32x2_to_f16x2_clamped(float lo, float hi) {
    return __floats2half2_rn(clamp_f16_f32(lo), clamp_f16_f32(hi));
}

__device__ __forceinline__ bool valid_quant_amax(float amax) {
    // Ordered compare against +Inf avoids LOP3 mask + ISETP extra GPR.
    return (amax >= k_quant_min_amax) && (amax < __int_as_float(0x7F800000));
}

__device__ __forceinline__ void quant_scale_pair(float amax, float qmax, float& d, float& inv_d,
                                                 float zero_d = 0.0f) {
    const bool valid = valid_quant_amax(amax);
    d = valid ? (amax * (1.0f / qmax)) : zero_d;
    inv_d = valid ? (qmax / amax) : 0.0f;
}

__device__ __forceinline__ float e4m3_scale_f32(uint8_t sb) {
    const uint32_t mag = static_cast<uint32_t>(sb) & 0x7Fu;
    const float norm = __uint_as_float((mag == 0x7Fu) ? 0u : ((mag << 20) + 0x3C000000u));
    const float sub = __uint_as_float(0x3C800000u | (mag << 20)) - 0.015625f;
    return (mag >= 8u) ? norm : sub;
}

__device__ __forceinline__ float ue8m0_scale_f32(uint8_t bits, uint8_t max_exp = 0xF6u) {
    const uint32_t b = min(static_cast<uint32_t>(bits), static_cast<uint32_t>(max_exp));
    const uint32_t u = (bits == 0xFFu) ? 0u : ((b == 0u) ? 0x00400000u : (b << 23));
    return __uint_as_float(u);
}

__device__ __forceinline__ float ue8m0_scale_half_f32(uint8_t bits, uint8_t max_exp = 0xFCu) {
    const uint32_t b = min(static_cast<uint32_t>(bits), static_cast<uint32_t>(max_exp));
    const uint32_t u = (bits == 0xFFu) ? 0u
                     : (b < 2u)        ? (0x00200000u << b)
                                       : ((b - 1u) << 23);
    return __uint_as_float(u);
}

__device__ __forceinline__ float online_softmax_alpha(float m_old, float m_new) {
    const float diff = m_old - m_new;
    return isfinite(diff) ? expf(diff) : ((m_old < m_new) ? 0.0f : 1.0f);
}

__device__ __forceinline__ float safe_inv_l(float l) {
    return (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
}

__device__ __forceinline__ float safe_inv_rms(float mean_sq, float eps) {
    const float denom = mean_sq + eps;
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
}

// Inline FP64 2^(pair * b) via degree-10 Horner + exponent shift avoids libm exp(double) spills
// while holding < 3e-13 rel error (~1e-7 rad at 1M context).
__device__ __forceinline__ double rope_base_inv_freq_f64(int pair,
                                                         double neg_2_log2_theta_over_d) {
    constexpr double k_ln2 = 0.693147180559945309417232121458176568;
    const double x = static_cast<double>(pair) * neg_2_log2_theta_over_d;
    const double rk = rint(x);
    const int k = static_cast<int>(rk);
    if (k < -1020) return 0.0;
    const int k_clamped = (k > 1020) ? 1020 : k;
    const double u = (x - rk) * k_ln2;
    double p = 1.0 / 3628800.0;
    p = fma(p, u, 1.0 / 362880.0);
    p = fma(p, u, 1.0 / 40320.0);
    p = fma(p, u, 1.0 / 5040.0);
    p = fma(p, u, 1.0 / 720.0);
    p = fma(p, u, 1.0 / 120.0);
    p = fma(p, u, 1.0 / 24.0);
    p = fma(p, u, 1.0 / 6.0);
    p = fma(p, u, 0.5);
    p = fma(p, u, 1.0);
    p = fma(p, u, 1.0);
    const long long bits = static_cast<long long>(
        static_cast<uint64_t>(__double_as_longlong(p)) +
        (static_cast<uint64_t>(static_cast<std::int64_t>(k_clamped)) << 52));
    return __longlong_as_double(bits);
}

// FP64 Cody-Waite 2*pi reduction before hardware __sincosf avoids libm stack spills at 512K-1M+.
__device__ __forceinline__ void sincos_cody_waite_f64(double angle, float& s, float& c) {
    constexpr double k_inv_two_pi = 0.159154943091895335768883763372514362;
    constexpr double k_two_pi_hi = 6.283185307179586231995926937088370323;
    constexpr double k_two_pi_lo = 2.449293598294706414186259899374837453e-16;
    const double turns = rint(angle * k_inv_two_pi);
    const double rem = fma(-turns, k_two_pi_lo, fma(-turns, k_two_pi_hi, angle));
    __sincosf(static_cast<float>(rem), &s, &c);
}

}  // namespace seppia::kernels
