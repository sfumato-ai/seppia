#pragma once

#include "core/convert.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace seppia::kernels {

inline constexpr float k_f16_max = 65504.0f;
inline constexpr float k_bf16_max = 3.38953139e38f;
inline constexpr float k_quant_min_amax = 1e-30f;

__device__ __forceinline__ float clamp_f16_f32(float v) {
    return fminf(fmaxf(v, -k_f16_max), k_f16_max);
}

__device__ __forceinline__ float clamp_bf16_f32(float v) {
    return fminf(fmaxf(v, -k_bf16_max), k_bf16_max);
}

__device__ __forceinline__ __half f32_to_f16_sat(float v) {
    return __float2half_rn(clamp_f16_f32(v));
}

__device__ __forceinline__ __half f32_to_f16_clamped(float v) { return f32_to_f16_sat(v); }

__device__ __forceinline__ __half2 f32x2_to_f16x2_clamped(float lo, float hi) {
    return __floats2half2_rn(clamp_f16_f32(lo), clamp_f16_f32(hi));
}

__device__ __forceinline__ uint32_t pack_f16x2_sat(float lo, float hi) {
    const __half2 h = f32x2_to_f16x2_clamped(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_sat(uint32_t w) {
    return pack_f16x2_sat(bf16_lo_to_f32(w), bf16_hi_to_f32(w));
}

__device__ __forceinline__ void store_f16x4_sat(__half* p, const float (&v)[4]) {
    *reinterpret_cast<uint2*>(p) =
        make_uint2(pack_f16x2_sat(v[0], v[1]), pack_f16x2_sat(v[2], v[3]));
}

__device__ __forceinline__ void split_f16_sat(float v, __half& hi, __half& lo,
                                              float lo_scale = 2048.0f) {
    const float c = isfinite(v) ? clamp_f16_f32(v) : 0.0f;
    hi = __float2half_rn(c);
    lo = f32_to_f16_sat((c - __half2float(hi)) * lo_scale);
}

// 3-term saturating BF16 split preserves all 24 FP32 significand bits without Inf - Inf = NaN.
__device__ __forceinline__ void split_bf16_3_sat(float x, uint16_t& b0, uint16_t& b1,
                                                 uint16_t& b2) {
    const float c = isfinite(x) ? clamp_bf16_f32(x) : 0.0f;
    const __nv_bfloat16 h0 = __float2bfloat16_rn(c);
    b0 = *reinterpret_cast<const uint16_t*>(&h0);
    const float r1 = c - __bfloat162float(h0);
    const __nv_bfloat16 h1 = __float2bfloat16_rn(r1);
    b1 = *reinterpret_cast<const uint16_t*>(&h1);
    const __nv_bfloat16 h2 = __float2bfloat16_rn(r1 - __bfloat162float(h1));
    b2 = *reinterpret_cast<const uint16_t*>(&h2);
}

__device__ __forceinline__ void split_bf16x2_3_sat(float x0, float x1, uint32_t& p0, uint32_t& p1,
                                                   uint32_t& p2) {
    const float c0 = isfinite(x0) ? clamp_bf16_f32(x0) : 0.0f;
    const float c1 = isfinite(x1) ? clamp_bf16_f32(x1) : 0.0f;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(c0, c1);
    p0 = *reinterpret_cast<const uint32_t*>(&b0);
    const float2 f0 = __bfloat1622float2(b0);
    const float r0 = c0 - f0.x;
    const float r1 = c1 - f0.y;
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(r0, r1);
    p1 = *reinterpret_cast<const uint32_t*>(&b1);
    const float2 f1 = __bfloat1622float2(b1);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(r0 - f1.x, r1 - f1.y);
    p2 = *reinterpret_cast<const uint32_t*>(&b2);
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

template <int kQmax = 127>
__device__ __forceinline__ bool safe_quant_scale(float amax, float& d, float& inv_d,
                                                 float zero_d = 0.0f) {
    static_assert(kQmax > 0);
    const bool valid = valid_quant_amax(amax);
    constexpr float k_qmax = static_cast<float>(kQmax);
    constexpr float k_inv_qmax = 1.0f / k_qmax;
    d = valid ? (amax * k_inv_qmax) : zero_d;
    inv_d = valid ? (k_qmax / amax) : 0.0f;
    return valid;
}

__device__ __forceinline__ float safe_f16_scale_to_f32(uint16_t bits) {
    if ((bits & 0x7C00u) == 0x7C00u) return 0.0f;
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float e4m3_scale_f32(uint8_t sb) {
    const uint32_t mag = static_cast<uint32_t>(sb) & 0x7Fu;
    const float norm = __uint_as_float((mag == 0x7Fu) ? 0u : ((mag << 20) + 0x3C000000u));
    const float sub = __uint_as_float(0x3C800000u | (mag << 20)) - 0.015625f;
    return (mag >= 8u) ? norm : sub;
}

__device__ __forceinline__ void ue4m3x2_to_bf16x2_splat_safe(uint16_t s, __nv_bfloat162& lo,
                                                             __nv_bfloat162& hi) {
    const uint32_t m = static_cast<uint32_t>(s) & 0x7F7Fu;
    const uint32_t b0 = ((m & 0x7Fu) == 0x7Fu) ? 0u : (m & 0x7Fu);
    const uint32_t b1 = (((m >> 8) & 0x7Fu) == 0x7Fu) ? 0u : ((m >> 8) & 0x7Fu);
    const uint32_t sb = fp8x::e4m3x2_to_bf16x2(b0 | (b1 << 8));
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&sb);
    lo = __low2bfloat162(v);
    hi = __high2bfloat162(v);
}

__device__ __forceinline__ float ue8m0_scale_f32(uint8_t bits, uint8_t max_exp = 0xF6u) {
    const uint32_t b = min(static_cast<uint32_t>(bits), static_cast<uint32_t>(max_exp));
    const uint32_t u = (bits == 0xFFu) ? 0u : ((b == 0u) ? 0x00400000u : (b << 23));
    return __uint_as_float(u);
}

__device__ __forceinline__ float safe_ue8m0_to_f32(uint8_t bits, uint8_t max_exp = 0xF6u) {
    return ue8m0_scale_f32(bits, max_exp);
}

__device__ __forceinline__ float ue8m0_scale_half_f32(uint8_t bits, uint8_t max_exp = 0xFCu) {
    const uint32_t b = min(static_cast<uint32_t>(bits), static_cast<uint32_t>(max_exp));
    const uint32_t u = (bits == 0xFFu) ? 0u
                     : (b < 2u)        ? (0x00200000u << b)
                                       : ((b - 1u) << 23);
    return __uint_as_float(u);
}

__device__ __forceinline__ float safe_exp_sub(float x, float m) {
    const float diff = x - m;
    return isfinite(diff) ? expf(diff) : 0.0f;
}

__device__ __forceinline__ float online_softmax_alpha(float m_old, float m_new) {
    const float diff = m_old - m_new;
    return isfinite(diff) ? expf(diff) : ((m_old < m_new) ? 0.0f : 1.0f);
}

__device__ __forceinline__ void online_softmax_step(float score, float& m, float& l, float& alpha,
                                                    float& p) {
    const float m_old = m;
    const float m_new = fmaxf(m_old, score);
    alpha = online_softmax_alpha(m_old, m_new);
    p = safe_exp_sub(score, m_new);
    m = m_new;
    l = fmaf(l, alpha, p);
}

__device__ __forceinline__ float safe_inv_l(float l) {
    return (l > 0.0f && isfinite(l)) ? __fdividef(1.0f, l) : 0.0f;
}

__device__ __forceinline__ float safe_sink_inv_l(float m_log2, float l, float sink_nlog,
                                                 float p_log2_bias = 0.0f) {
    if (!(l > 0.0f && isfinite(l) && isfinite(m_log2))) return 0.0f;
    constexpr float k_ln2 = 0.6931471805599453f;
    const float lse = (m_log2 + log2f(l) - p_log2_bias) * k_ln2;
    const float factor = 1.0f / (1.0f + expf(-(lse - sink_nlog)));
    return (isfinite(factor) && factor > 0.0f) ? (factor / l) : 0.0f;
}

__device__ __forceinline__ float safe_inv_rms(float mean_sq, float eps) {
    const float denom = mean_sq + eps;
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
}

__device__ __forceinline__ float safe_rmsnorm_inv(float mean_sq, float eps) {
    return safe_inv_rms(mean_sq, eps);
}

template <int kMaxExp = 109>
__device__ __forceinline__ int fp16_scale_exp_safe(float amax) {
    static_assert(kMaxExp > 0 && kMaxExp <= 109);
    if (!valid_quant_amax(amax)) return 0;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-kMaxExp, min(kMaxExp, 14 - e));
}

__device__ __forceinline__ float pow2_f32_safe(int e) {
    const int clamped = max(-126, min(127, e));
    return __uint_as_float(static_cast<uint32_t>(clamped + 127) << 23);
}

__host__ __device__ __forceinline__ float yarn_effective_mscale(float mscale,
                                                                float factor) noexcept {
    if (factor <= 1.0f || mscale <= 0.0f) return 1.0f;
    return static_cast<float>(0.1 * static_cast<double>(mscale) *
                                  std::log(static_cast<double>(factor)) +
                              1.0);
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

__device__ __forceinline__ double yarn_inv_freq_f64(int pair, double neg_2_log2_theta_over_d,
                                                    double inv_scale, double yarn_low,
                                                    double yarn_inv_span) {
    const double base = rope_base_inv_freq_f64(pair, neg_2_log2_theta_over_d);
    if (yarn_inv_span > 0.0) {
        const double t = (static_cast<double>(pair) - yarn_low) * yarn_inv_span;
        const double ramp = 1.0 - fmin(fmax(t, 0.0), 1.0);
        return base * fma(ramp, 1.0 - inv_scale, inv_scale);
    }
    return base * inv_scale;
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

__device__ __forceinline__ void rope_sincos_exact(double angle, float& s, float& c) {
    sincos_cody_waite_f64(angle, s, c);
}

__device__ __forceinline__ void rope_rotate_pair(float x0, float x1, float ce, float se, float& y0,
                                                 float& y1) {
    y0 = fmaf(x0, ce, -x1 * se);
    y1 = fmaf(x0, se, x1 * ce);
}

inline constexpr float k_dice_alpha = 2.0f;
inline constexpr float k_dice_sigma = 2.0f;

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t random64(uint64_t seed, uint64_t counter, uint32_t row,
                                                      uint32_t index) {
    const uint64_t k = splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    return splitmix64(k ^ ((static_cast<uint64_t>(row) << 32) | index));
}

__host__ __device__ __forceinline__ uint32_t random_bits(uint64_t seed, uint64_t counter,
                                                         uint32_t row, uint32_t index) {
    return static_cast<uint32_t>(random64(seed, counter, row, index) >> 40);
}

// 64-bit floating-point uniform preserves 24 significant bits down to 2^-64 for exact far-tail Gumbel draws.
__device__ __forceinline__ float gumbel(uint64_t seed, uint64_t counter, uint32_t row,
                                        uint32_t token_id) {
    const uint64_t k = random64(seed, counter, row, token_id);
    const int z = min(__clzll(static_cast<long long>(k)), 40);
    const float m =
        static_cast<float>(static_cast<uint32_t>(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
    const float v = m * __int_as_float((127 - 24 - z) << 23);
    const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__device__ __forceinline__ float dice_score(float draft_logit, float gumbel_noise, float temp,
                                            float alpha = k_dice_alpha,
                                            float sigma = k_dice_sigma) {
    if (!(temp > 0.0f)) return draft_logit;
    const float inv_sigma = (sigma > 0.0f) ? (1.0f / sigma) : 1.0f;
    return fmaf(alpha, draft_logit, temp * gumbel_noise) * inv_sigma;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
    float2 out;
    asm("{\n\t"
        ".reg .b64 ra, rb, rc, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mov.b64 rc, {%6, %7};\n\t"
        "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
    return out;
}
#endif

}  // namespace seppia::kernels
