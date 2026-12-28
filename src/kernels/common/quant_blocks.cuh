#pragma once

#include "weights/quant_blocks.h"

#include <cstdint>

namespace seppia::kernels {

using weights::bits_to_f32;
using weights::BlockIQ1_M;
using weights::BlockIQ1_S;
using weights::BlockIQ2_S;
using weights::BlockIQ2_XS;
using weights::BlockIQ2_XXS;
using weights::BlockIQ3_S;
using weights::BlockIQ3_XXS;
using weights::BlockIQ4_NL;
using weights::BlockIQ4_XS;
using weights::BlockMXFP4;
using weights::BlockMXFP8;
using weights::BlockQ2_0;
using weights::BlockQ2_K;
using weights::BlockQ3_K;
using weights::BlockQ4_0;
using weights::BlockQ4_1;
using weights::BlockQ4_K;
using weights::BlockQ5_0;
using weights::BlockQ5_1;
using weights::BlockQ5_K;
using weights::BlockQ6_K;
using weights::BlockQ8_0;
using weights::decode_k4_scale_min;
using weights::dequant_block;
using weights::iq4nl_value;
using weights::k_qk_iq1_m;
using weights::k_qk_iq1_s;
using weights::k_qk_iq2_s;
using weights::k_qk_iq2_xs;
using weights::k_qk_iq2_xxs;
using weights::k_qk_iq3_s;
using weights::k_qk_iq3_xxs;
using weights::k_qk_iq4_nl;
using weights::k_qk_iq4_xs;
using weights::k_qk_mxfp4;
using weights::k_qk_mxfp8_ggml;
using weights::k_qk_q2_0;
using weights::k_qk_q2_k;
using weights::k_qk_q3_k;
using weights::k_qk_q4_0;
using weights::k_qk_q4_1;
using weights::k_qk_q4_k;
using weights::k_qk_q5_0;
using weights::k_qk_q5_1;
using weights::k_qk_q5_k;
using weights::k_qk_q6_k;
using weights::k_qk_q8_0;
using weights::load_block_unaligned;
using weights::load_u16_unaligned;
using weights::load_u32_unaligned;
using weights::mxfp4_value;
using weights::q3_k_scale_at;
using weights::quant_e8m0_to_f32_half;
using weights::quant_f16_to_f32;

#ifdef __CUDACC__
// 4 packed 4-bit selectors -> 4 signed int8 kvalues_iq4nl via two prmt LUTs + high-bit blend.
__device__ __forceinline__ uint32_t iq4nl_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_lut0 = 0xBFAD9881u;
    constexpr uint32_t k_lut1 = 0xF6EADDCFu;
    constexpr uint32_t k_lut2 = 0x26190D01u;
    constexpr uint32_t k_lut3 = 0x71594535u;
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(k_lut0, k_lut1, sel7);
    const uint32_t hi8 = __byte_perm(k_lut2, k_lut3, sel7);
    const uint32_t hi_mask = __byte_perm(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (lo8 & ~hi_mask) | (hi8 & hi_mask);
}

__device__ __forceinline__ int32_t iq4nl_decode4_nibbles(uint32_t nibs) {
    const uint32_t sel = __byte_perm(nibs | (nibs >> 4), 0u, 0x4420u);
    return static_cast<int32_t>(iq4nl_sel_to_s8x4(sel));
}

// Branchless 4-way (u-32) for [0..63]: +0x60 never carries across bytes, ^0x80 sign-extends.
__device__ __forceinline__ uint32_t q6_sub32_u32(uint32_t u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint16_t ld16_b2(const uint16_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t ld32_b2(const uint16_t* p) {
    return static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 1)) << 16);
}

// 4 sign bits in nib[0..3] negate matching bytes of packed unsigned magnitudes (< 128).
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t mag4, uint32_t nib4) {
    const uint32_t mask = static_cast<uint32_t>(
        __vcmpne4(static_cast<int32_t>((nib4 * 0x01010101u) & 0x08040201u), 0));
    return static_cast<uint32_t>(__vsub4(static_cast<int32_t>(mag4 ^ mask), static_cast<int32_t>(mask)));
}

// 7-bit IQ sign code -> 8-bit even-parity sign mask in bits [7:0].
__device__ __forceinline__ uint32_t unpack_iq_ksigns(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

// 4 packed E2M1 nibbles -> 4 signed doubled int8 values in [-12, +12] via prmt LUT.
__device__ __forceinline__ uint32_t e2m1x4_lut(uint32_t nib4) {
    constexpr uint32_t k_lo = 0x03020100u;
    constexpr uint32_t k_hi = 0x0C080604u;
    const uint32_t mag = __byte_perm(k_lo, k_hi, nib4 & 0x7777u);
    const uint32_t smask = __byte_perm(0x0000FF00u, 0u, (nib4 >> 3) & 0x1111u);
    return static_cast<uint32_t>(__vsub4(static_cast<int32_t>(mag ^ smask), static_cast<int32_t>(smask)));
}

__device__ __forceinline__ uint32_t load_u32_tail_safe(const uint8_t* p, const uint8_t* row_end) {
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t end_a = reinterpret_cast<std::uintptr_t>(row_end);
    const unsigned rem = static_cast<unsigned>(ua & 3u);
    if (rem == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
    const std::uintptr_t aligned = ua & ~std::uintptr_t{3};
    const auto* a = reinterpret_cast<const uint32_t*>(aligned);
    const uint32_t w0 = __ldg(a);
    if (aligned + 7u < end_a) {
        const uint32_t w1 = __ldg(a + 1);
        return __funnelshift_r(w0, w1, rem * 8u);
    }
    uint32_t w1 = 0u;
    const auto* tail = reinterpret_cast<const uint8_t*>(aligned + 4u);
    for (unsigned i = 0u; i < rem; ++i) {
        w1 |= static_cast<uint32_t>(__ldg(tail + i)) << (i * 8u);
    }
    return (w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u));
}

__device__ __forceinline__ uint4 mxfp4_load_qs_u4_safe(const uint8_t* qs, const uint8_t* row_end) {
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(qs);
    const unsigned rem = static_cast<unsigned>(ua & 3u);
    if (rem == 0u) {
        const auto* p = reinterpret_cast<const uint32_t*>(qs);
        return make_uint4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    }
    const std::uintptr_t aligned = ua & ~std::uintptr_t{3};
    const auto* a = reinterpret_cast<const uint32_t*>(aligned);
    const uint32_t w0 = __ldg(a);
    const uint32_t w1 = __ldg(a + 1);
    const uint32_t w2 = __ldg(a + 2);
    const uint32_t w3 = __ldg(a + 3);
    uint32_t w4 = 0u;
    if (aligned + 19u < reinterpret_cast<std::uintptr_t>(row_end)) {
        w4 = __ldg(a + 4);
    } else {
        const auto* tail = reinterpret_cast<const uint8_t*>(aligned + 16u);
        if (rem >= 1u) w4 |= static_cast<uint32_t>(__ldg(tail));
        if (rem >= 2u) w4 |= static_cast<uint32_t>(__ldg(tail + 1)) << 8;
        if (rem >= 3u) w4 |= static_cast<uint32_t>(__ldg(tail + 2)) << 16;
    }
    const unsigned bits = rem * 8u;
    return make_uint4(__funnelshift_r(w0, w1, bits), __funnelshift_r(w1, w2, bits),
                      __funnelshift_r(w2, w3, bits), __funnelshift_r(w3, w4, bits));
}

__device__ __forceinline__ void mxfp4_load_qs_safe(const uint8_t* qs, const uint8_t* row_end,
                                                   uint32_t (&w)[4]) {
    const uint4 q = mxfp4_load_qs_u4_safe(qs, row_end);
    w[0] = q.x;
    w[1] = q.y;
    w[2] = q.z;
    w[3] = q.w;
}
#endif

}  // namespace seppia::kernels
