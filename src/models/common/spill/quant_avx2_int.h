#pragma once

#include "models/common/spill/quant.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::models::detail::quant {
namespace avx2_int {

using namespace seppia::kernels::iq_tables;

inline int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hsum_epi32_128(__m128i s) noexcept {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

template <bool UseVnni>
inline __m256i dpbusd(__m256i acc, __m256i u8, __m256i s8) noexcept {
    if constexpr (UseVnni) {
#if defined(__AVXVNNI__) || (defined(_MSC_VER) && _MSC_VER >= 1930)
        return _mm256_dpbusd_avx_epi32(acc, u8, s8);
#else
        const __m256i p = _mm256_maddubs_epi16(u8, s8);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
#endif
    } else {
        const __m256i p = _mm256_maddubs_epi16(u8, s8);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
    }
}

template <bool UseVnni>
inline int32_t dp32_u8_s8(__m256i u8, __m256i s8) noexcept {
    return hsum_epi32(dpbusd<UseVnni>(_mm256_setzero_si256(), u8, s8));
}

template <bool UseVnni>
inline int32_t dp32_s8_s8(__m256i w, __m256i x, int16_t x_bsum) noexcept {
    if constexpr (UseVnni) {
        const __m256i wu = _mm256_xor_si256(w, _mm256_set1_epi8(static_cast<char>(0x80u)));
        return dp32_u8_s8<true>(wu, x) - 128 * static_cast<int32_t>(x_bsum);
    } else {
        const __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
        const __m256i x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x));
        const __m256i w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
        const __m256i x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1));
        return hsum_epi32(_mm256_add_epi32(_mm256_madd_epi16(w0, x0), _mm256_madd_epi16(w1, x1)));
    }
}

inline __m256i expand_32bits_to_mask(uint32_t bits) noexcept {
    const __m256i v = _mm256_set1_epi32(static_cast<int>(bits));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u));
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, shuf), bit_mask), bit_mask);
}

inline __m256i expand_32bits_to_sign(uint32_t bits) noexcept {
    return _mm256_or_si256(expand_32bits_to_mask(bits), _mm256_set1_epi8(1));
}

inline __m256i unpack_nibbles_split32(const uint8_t* qs) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    return _mm256_set_m128i(hi, lo);
}

inline __m256i unpack_q2_0_32(const uint8_t* qs8) noexcept {
    int64_t q64 = 0;
    std::memcpy(&q64, qs8, sizeof(q64));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i rep = _mm256_shuffle_epi8(_mm256_set1_epi64x(q64), shuf);
    const __m256i b0 = _mm256_and_si256(rep, _mm256_set1_epi32(0x00000003));
    const __m256i b1 = _mm256_and_si256(_mm256_srli_epi32(rep, 2), _mm256_set1_epi32(0x00000300));
    const __m256i b2 = _mm256_and_si256(_mm256_srli_epi32(rep, 4), _mm256_set1_epi32(0x00030000));
    const __m256i b3 = _mm256_and_si256(_mm256_srli_epi32(rep, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
}

template <int NR, int NT>
inline void store_tile(const QuantMatvecArgs& args, int r0, int t0,
                       const float (&acc)[NR][NT]) noexcept {
    const float factor = args.factor;
    const int lr = r0 - args.row_begin;
    for (int dt = 0; dt < NT; ++dt) {
        float* dst = args.y_out + static_cast<std::size_t>(t0 + dt) * args.y_stride + lr;
        for (int dr = 0; dr < NR; ++dr) dst[dr] = acc[dr][dt] * factor;
    }
}

template <class BlockDot>
struct BlockQ8_0Driver {
    std::size_t block_bytes = 0;
    int qk = 32;
    BlockDot dot_fn{};

    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const int nblocks = args.cols / qk;
        const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * block_bytes;
        const int x_stride = args.act.row_stride_elems;
        const int q8_per_blk = qk / 32;
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * row_bytes;
        }
        float acc[NR][NT]{};
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * block_bytes;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + boff + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const uint8_t* blk = wp[dr] + boff;
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0* xb =
                        args.act.q8_0 + static_cast<std::size_t>(t0 + dt) * x_stride +
                        b * q8_per_blk;
                    acc[dr][dt] += dot_fn(blk, xb);
                }
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <class BlockDot>
struct BlockQ8_KDriver {
    std::size_t block_bytes = 0;
    BlockDot dot_fn{};

    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const int nblocks = args.cols / 256;
        const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * block_bytes;
        const int x_stride = args.act.row_stride_elems;
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * row_bytes;
        }
        float acc[NR][NT]{};
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * block_bytes;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + boff + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const uint8_t* blk = wp[dr] + boff;
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_K& xb =
                        args.act.q8_k[static_cast<std::size_t>(t0 + dt) * x_stride + b];
                    acc[dr][dt] += dot_fn(blk, xb);
                }
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <bool UseVnni>
inline float dot_q4_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i u = unpack_nibbles_split32(blk + 2);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    const int32_t dp = dp32_u8_s8<UseVnni>(u, x);
    return d * xb->d * static_cast<float>(dp - 8 * static_cast<int32_t>(xb->bsum));
}

template <bool UseVnni>
inline float dot_q4_1(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const __m256i u = unpack_nibbles_split32(blk + 4);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    const int32_t dp = dp32_u8_s8<UseVnni>(u, x);
    return xb->d * (d * static_cast<float>(dp) + m * static_cast<float>(xb->bsum));
}

template <bool UseVnni>
inline float dot_q5_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i hi =
        _mm256_and_si256(expand_32bits_to_mask(load_u32(blk + 2)), _mm256_set1_epi8(0x10));
    const __m256i u = _mm256_or_si256(unpack_nibbles_split32(blk + 6), hi);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    const int32_t dp = dp32_u8_s8<UseVnni>(u, x);
    return d * xb->d * static_cast<float>(dp - 16 * static_cast<int32_t>(xb->bsum));
}

template <bool UseVnni>
inline float dot_q5_1(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const __m256i hi =
        _mm256_and_si256(expand_32bits_to_mask(load_u32(blk + 4)), _mm256_set1_epi8(0x10));
    const __m256i u = _mm256_or_si256(unpack_nibbles_split32(blk + 8), hi);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    const int32_t dp = dp32_u8_s8<UseVnni>(u, x);
    return xb->d * (d * static_cast<float>(dp) + m * static_cast<float>(xb->bsum));
}

template <bool UseVnni>
inline float dot_q8_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return d * xb->d * static_cast<float>(dp32_s8_s8<UseVnni>(w, x, xb->bsum));
}

template <bool UseVnni>
inline float dot_iq4_nl(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(k_iq4nl_values)));
    const __m256i w = _mm256_shuffle_epi8(lut, unpack_nibbles_split32(blk + 2));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    const int32_t dp = dp32_u8_s8<UseVnni>(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    return d * xb->d * static_cast<float>(dp);
}

template <bool UseVnni>
inline float dot_q2_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i u0 = unpack_q2_0_32(blk + 2);
    const __m256i u1 = unpack_q2_0_32(blk + 10);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[0].qs));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[1].qs));
    const int32_t dp0 = dp32_u8_s8<UseVnni>(u0, x0) - static_cast<int32_t>(xb[0].bsum);
    const int32_t dp1 = dp32_u8_s8<UseVnni>(u1, x1) - static_cast<int32_t>(xb[1].bsum);
    return d * (xb[0].d * static_cast<float>(dp0) + xb[1].d * static_cast<float>(dp1));
}

template <bool UseVnni>
inline float dot_q2_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* scales = blk;
    const uint8_t* qs = blk + 16;
    const float d = f16_to_f32(load_u16(blk + 80));
    const float dmin = f16_to_f32(load_u16(blk + 82));
    const __m256i m3 = _mm256_set1_epi8(3);
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + n * 32));
        for (int j = 0; j < 4; ++j) {
            const __m256i u = _mm256_and_si256(_mm256_srli_epi16(q, 2 * j), m3);
            const __m256i x =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + is * 16));
            const __m256i dp = dpbusd<UseVnni>(_mm256_setzero_si256(), u, x);
            const int32_t dp0 = hsum_epi32_128(_mm256_castsi256_si128(dp));
            const int32_t dp1 = hsum_epi32_128(_mm256_extracti128_si256(dp, 1));
            const uint8_t s0 = scales[is];
            const uint8_t s1 = scales[is + 1];
            sum_d += static_cast<int32_t>(s0 & 0x0Fu) * dp0 +
                     static_cast<int32_t>(s1 & 0x0Fu) * dp1;
            sum_m += static_cast<int32_t>(s0 >> 4) * static_cast<int32_t>(xb.bsums[is]) +
                     static_cast<int32_t>(s1 >> 4) * static_cast<int32_t>(xb.bsums[is + 1]);
            is += 2;
        }
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

template <bool UseVnni>
inline float dot_q3_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
    const uint8_t* qs = blk + 32;
    const uint8_t* scales = blk + 96;
    const float d = f16_to_f32(load_u16(blk + 108));
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m4 = _mm256_set1_epi8(4);
    int32_t sumi = 0;
    int is = 0;
    uint8_t bit = 1u;
    for (int n = 0; n < 2; ++n) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + n * 32));
        for (int j = 0; j < 4; ++j) {
            const __m256i vbit = _mm256_set1_epi8(static_cast<char>(bit));
            const __m256i hi =
                _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, vbit), vbit), m4);
            const __m256i u = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 2 * j), m3), hi);
            const __m256i x =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + is * 16));
            const __m256i dp = dpbusd<UseVnni>(_mm256_setzero_si256(), u, x);
            const int32_t dp0 =
                hsum_epi32_128(_mm256_castsi256_si128(dp)) - 4 * static_cast<int32_t>(xb.bsums[is]);
            const int32_t dp1 = hsum_epi32_128(_mm256_extracti128_si256(dp, 1)) -
                                4 * static_cast<int32_t>(xb.bsums[is + 1]);
            sumi += q3_k_scale_at(scales, is) * dp0 + q3_k_scale_at(scales, is + 1) * dp1;
            is += 2;
            bit = static_cast<uint8_t>(bit << 1);
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_q4_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    for (int p = 0; p < 4; ++p) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + p * 32));
        const __m256i u0 = _mm256_and_si256(q, m0f);
        const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
        const int sub0 = 2 * p;
        const int sub1 = sub0 + 1;
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        decode_k4_scale_min(sub0, scales, sc0, mn0);
        decode_k4_scale_min(sub1, scales, sc1, mn1);
        const __m256i x0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub0 * 32));
        const __m256i x1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub1 * 32));
        sum_d += static_cast<int32_t>(sc0) * dp32_u8_s8<UseVnni>(u0, x0) +
                 static_cast<int32_t>(sc1) * dp32_u8_s8<UseVnni>(u1, x1);
        sum_m += static_cast<int32_t>(mn0) *
                     (static_cast<int32_t>(xb.bsums[2 * sub0]) +
                      static_cast<int32_t>(xb.bsums[2 * sub0 + 1])) +
                 static_cast<int32_t>(mn1) *
                     (static_cast<int32_t>(xb.bsums[2 * sub1]) +
                      static_cast<int32_t>(xb.bsums[2 * sub1 + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

template <bool UseVnni>
inline float dot_q5_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
    const uint8_t* qs = blk + 48;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    for (int p = 0; p < 4; ++p) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + p * 32));
        const int sub0 = 2 * p;
        const int sub1 = sub0 + 1;
        const __m256i b0 = _mm256_set1_epi8(static_cast<char>(1u << sub0));
        const __m256i b1 = _mm256_set1_epi8(static_cast<char>(1u << sub1));
        const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b0), b0), m10);
        const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), m10);
        const __m256i u0 = _mm256_or_si256(_mm256_and_si256(q, m0f), h0);
        const __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), h1);
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        decode_k4_scale_min(sub0, scales, sc0, mn0);
        decode_k4_scale_min(sub1, scales, sc1, mn1);
        const __m256i x0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub0 * 32));
        const __m256i x1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub1 * 32));
        sum_d += static_cast<int32_t>(sc0) * dp32_u8_s8<UseVnni>(u0, x0) +
                 static_cast<int32_t>(sc1) * dp32_u8_s8<UseVnni>(u1, x1);
        sum_m += static_cast<int32_t>(mn0) *
                     (static_cast<int32_t>(xb.bsums[2 * sub0]) +
                      static_cast<int32_t>(xb.bsums[2 * sub0 + 1])) +
                 static_cast<int32_t>(mn1) *
                     (static_cast<int32_t>(xb.bsums[2 * sub1]) +
                      static_cast<int32_t>(xb.bsums[2 * sub1 + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

template <bool UseVnni>
inline float dot_q6_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* ql_base = blk;
    const uint8_t* qh_base = blk + 128;
    const auto* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = f16_to_f32(load_u16(blk + 208));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    int32_t sumi = 0;
    for (int half = 0; half < 2; ++half) {
        const __m256i ql0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_base + half * 64));
        const __m256i ql1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_base + half * 64 + 32));
        const __m256i qh =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_base + half * 32));
        const __m256i u[4] = {
            _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                            _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)),
            _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                            _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                            _mm256_and_si256(qh, m30)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                            _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)),
        };
        for (int q_idx = 0; q_idx < 4; ++q_idx) {
            const int sub = 4 * half + q_idx;
            const int is = 2 * sub;
            const __m256i x =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32));
            const __m256i dp = dpbusd<UseVnni>(_mm256_setzero_si256(), u[q_idx], x);
            const int32_t dp0 = hsum_epi32_128(_mm256_castsi256_si128(dp)) -
                                32 * static_cast<int32_t>(xb.bsums[is]);
            const int32_t dp1 = hsum_epi32_128(_mm256_extracti128_si256(dp, 1)) -
                                32 * static_cast<int32_t>(xb.bsums[is + 1]);
            sumi += static_cast<int32_t>(scales[is]) * dp0 +
                    static_cast<int32_t>(scales[is + 1]) * dp1;
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq4_xs(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint16_t scales_h = load_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(k_iq4nl_values)));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        const __m256i w = _mm256_shuffle_epi8(lut, unpack_nibbles_split32(qs + ib * 16));
        const __m256i x =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + ib * 32));
        const int32_t dp = dp32_u8_s8<UseVnni>(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
        sumi += (ls - 32) * dp;
    }
    return d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline __m256i dp_grid4_signed_x(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
                                 uint32_t signs32, const int8_t* xq) noexcept {
    const __m256i g = _mm256_setr_epi64x(static_cast<int64_t>(g0), static_cast<int64_t>(g1),
                                         static_cast<int64_t>(g2), static_cast<int64_t>(g3));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
    const __m256i sx = _mm256_sign_epi8(x, expand_32bits_to_sign(signs32));
    return dpbusd<UseVnni>(_mm256_setzero_si256(), g, sx);
}

template <bool UseVnni>
inline float dot_iq2_xxs(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t a0 = load_u32(blk + 2 + ib * 8);
        const uint32_t a1 = load_u32(blk + 6 + ib * 8);
        const int ls = static_cast<int>(2u * (a1 >> 28) + 1u);
        const uint32_t s32 =
            static_cast<uint32_t>(k_ksigns_iq2xs[a1 & 0x7Fu]) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a1 >> 7) & 0x7Fu]) << 8) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a1 >> 14) & 0x7Fu]) << 16) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a1 >> 21) & 0x7Fu]) << 24);
        const __m256i dp = dp_grid4_signed_x<UseVnni>(
            k_iq2xxs_grid[a0 & 0xFFu], k_iq2xxs_grid[(a0 >> 8) & 0xFFu],
            k_iq2xxs_grid[(a0 >> 16) & 0xFFu], k_iq2xxs_grid[a0 >> 24], s32, xb.qs + ib * 32);
        sumi += ls * hsum_epi32(dp);
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq2_xs(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[66 + ib];
        const int ls0 = static_cast<int>(2u * (sc_b & 0x0Fu) + 1u);
        const int ls1 = static_cast<int>(2u * (sc_b >> 4) + 1u);
        const uint16_t q0 = load_u16(blk + 2 + (ib * 4 + 0) * 2);
        const uint16_t q1 = load_u16(blk + 2 + (ib * 4 + 1) * 2);
        const uint16_t q2 = load_u16(blk + 2 + (ib * 4 + 2) * 2);
        const uint16_t q3 = load_u16(blk + 2 + (ib * 4 + 3) * 2);
        const uint32_t s32 =
            static_cast<uint32_t>(k_ksigns_iq2xs[q0 >> 9]) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[q1 >> 9]) << 8) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[q2 >> 9]) << 16) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[q3 >> 9]) << 24);
        const __m256i dp = dp_grid4_signed_x<UseVnni>(
            k_iq2xs_grid[q0 & 511u], k_iq2xs_grid[q1 & 511u], k_iq2xs_grid[q2 & 511u],
            k_iq2xs_grid[q3 & 511u], s32, xb.qs + ib * 32);
        sumi += ls0 * hsum_epi32_128(_mm256_castsi256_si128(dp)) +
                ls1 * hsum_epi32_128(_mm256_extracti128_si256(dp, 1));
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq2_s(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[74 + ib];
        const int ls0 = static_cast<int>(2u * (sc_b & 0x0Fu) + 1u);
        const int ls1 = static_cast<int>(2u * (sc_b >> 4) + 1u);
        const uint32_t qh_b = blk[66 + ib];
        const uint32_t s32 = load_u32(blk + 34 + ib * 4);
        const uint8_t* qp = blk + 2 + ib * 4;
        const __m256i dp = dp_grid4_signed_x<UseVnni>(
            k_iq2s_grid[qp[0] | ((qh_b << 8) & 0x300u)],
            k_iq2s_grid[qp[1] | ((qh_b << 6) & 0x300u)],
            k_iq2s_grid[qp[2] | ((qh_b << 4) & 0x300u)],
            k_iq2s_grid[qp[3] | ((qh_b << 2) & 0x300u)], s32, xb.qs + ib * 32);
        sumi += ls0 * hsum_epi32_128(_mm256_castsi256_si128(dp)) +
                ls1 * hsum_epi32_128(_mm256_extracti128_si256(dp, 1));
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq3_xxs(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t a = load_u32(blk + 66 + ib * 4);
        const int ls = static_cast<int>(2u * (a >> 28) + 1u);
        const uint8_t* qp = blk + 2 + ib * 8;
        const uint64_t g0 = static_cast<uint64_t>(k_iq3xxs_grid[qp[0]]) |
                            (static_cast<uint64_t>(k_iq3xxs_grid[qp[1]]) << 32);
        const uint64_t g1 = static_cast<uint64_t>(k_iq3xxs_grid[qp[2]]) |
                            (static_cast<uint64_t>(k_iq3xxs_grid[qp[3]]) << 32);
        const uint64_t g2 = static_cast<uint64_t>(k_iq3xxs_grid[qp[4]]) |
                            (static_cast<uint64_t>(k_iq3xxs_grid[qp[5]]) << 32);
        const uint64_t g3 = static_cast<uint64_t>(k_iq3xxs_grid[qp[6]]) |
                            (static_cast<uint64_t>(k_iq3xxs_grid[qp[7]]) << 32);
        const uint32_t s32 =
            static_cast<uint32_t>(k_ksigns_iq2xs[a & 0x7Fu]) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a >> 7) & 0x7Fu]) << 8) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a >> 14) & 0x7Fu]) << 16) |
            (static_cast<uint32_t>(k_ksigns_iq2xs[(a >> 21) & 0x7Fu]) << 24);
        const __m256i dp = dp_grid4_signed_x<UseVnni>(g0, g1, g2, g3, s32, xb.qs + ib * 32);
        sumi += ls * hsum_epi32(dp);
    }
    return 0.25f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq3_s(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[106 + (ib >> 1)];
        const uint32_t ls_raw = (ib & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                         : static_cast<uint32_t>(sc_b & 0x0Fu);
        const int ls = static_cast<int>(1u + 2u * ls_raw);
        const uint32_t qh_b = blk[66 + ib];
        const uint8_t* qp = blk + 2 + ib * 8;
        const uint64_t g0 =
            static_cast<uint64_t>(k_iq3s_grid[qp[0] | ((qh_b << 8) & 0x100u)]) |
            (static_cast<uint64_t>(k_iq3s_grid[qp[1] | ((qh_b << 7) & 0x100u)]) << 32);
        const uint64_t g1 =
            static_cast<uint64_t>(k_iq3s_grid[qp[2] | ((qh_b << 6) & 0x100u)]) |
            (static_cast<uint64_t>(k_iq3s_grid[qp[3] | ((qh_b << 5) & 0x100u)]) << 32);
        const uint64_t g2 =
            static_cast<uint64_t>(k_iq3s_grid[qp[4] | ((qh_b << 4) & 0x100u)]) |
            (static_cast<uint64_t>(k_iq3s_grid[qp[5] | ((qh_b << 3) & 0x100u)]) << 32);
        const uint64_t g3 =
            static_cast<uint64_t>(k_iq3s_grid[qp[6] | ((qh_b << 2) & 0x100u)]) |
            (static_cast<uint64_t>(k_iq3s_grid[qp[7] | ((qh_b << 1) & 0x100u)]) << 32);
        const uint32_t s32 = load_u32(blk + 74 + ib * 4);
        const __m256i dp = dp_grid4_signed_x<UseVnni>(g0, g1, g2, g3, s32, xb.qs + ib * 32);
        sumi += ls * hsum_epi32(dp);
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline __m256i unpack_iq1_32(uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3) noexcept {
    const __m256i gv = _mm256_setr_epi32(
        static_cast<int>(g0), static_cast<int>(g0), static_cast<int>(g1), static_cast<int>(g1),
        static_cast<int>(g2), static_cast<int>(g2), static_cast<int>(g3), static_cast<int>(g3));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(gv, m0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(gv, 4), m0f);
    return _mm256_blend_epi32(lo, hi, 0xAA);
}

template <bool UseVnni>
inline float dot_iq1_s(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh_w = load_u16(blk + 34 + ib * 2);
        const int ls = static_cast<int>(2u * ((qh_w >> 12) & 7u) + 1u);
        const uint8_t* qp = blk + 2 + ib * 4;
        const __m256i u = unpack_iq1_32(
            k_iq1s_grid[qp[0] | ((static_cast<uint32_t>(qh_w) & 7u) << 8)],
            k_iq1s_grid[qp[1] | ((static_cast<uint32_t>(qh_w >> 3) & 7u) << 8)],
            k_iq1s_grid[qp[2] | ((static_cast<uint32_t>(qh_w >> 6) & 7u) << 8)],
            k_iq1s_grid[qp[3] | ((static_cast<uint32_t>(qh_w >> 9) & 7u) << 8)]);
        const __m256i x =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + ib * 32));
        const int32_t dp = dp32_u8_s8<UseVnni>(u, x);
        const int32_t sum_x32 =
            static_cast<int32_t>(xb.bsums[2 * ib]) + static_cast<int32_t>(xb.bsums[2 * ib + 1]);
        const int32_t d_term = (qh_w & 0x8000u) ? -sum_x32 : sum_x32;
        sumi += ls * (8 * (dp - sum_x32) + d_term);
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
inline float dot_iq1_m(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint16_t s0 = load_u16(blk + 48);
    const uint16_t s1 = load_u16(blk + 50);
    const uint16_t s2 = load_u16(blk + 52);
    const uint16_t s3 = load_u16(blk + 54);
    const uint16_t d_bits = static_cast<uint16_t>(
        (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = f16_to_f32(d_bits);
    const __m256i ones = _mm256_set1_epi8(1);
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc_w = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
        const int sh0 = 6 * (ib & 1);
        const int ls0 = static_cast<int>(2u * ((sc_w >> sh0) & 7u) + 1u);
        const int ls1 = static_cast<int>(2u * ((sc_w >> (sh0 + 3)) & 7u) + 1u);
        const uint8_t qh0 = blk[32 + 2 * ib];
        const uint8_t qh1 = blk[32 + 2 * ib + 1];
        const uint32_t qhl[4] = {
            static_cast<uint32_t>(qh0 & 0x0Fu), static_cast<uint32_t>(qh0 >> 4),
            static_cast<uint32_t>(qh1 & 0x0Fu), static_cast<uint32_t>(qh1 >> 4),
        };
        const uint8_t* qp = blk + ib * 4;
        const __m256i u = unpack_iq1_32(
            k_iq1s_grid[qp[0] | ((qhl[0] & 7u) << 8)], k_iq1s_grid[qp[1] | ((qhl[1] & 7u) << 8)],
            k_iq1s_grid[qp[2] | ((qhl[2] & 7u) << 8)], k_iq1s_grid[qp[3] | ((qhl[3] & 7u) << 8)]);
        const __m256i x =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + ib * 32));
        const __m256i dp4 = dpbusd<UseVnni>(_mm256_setzero_si256(), u, x);
        const __m256i sx4 = dpbusd<UseVnni>(_mm256_setzero_si256(), ones, x);
        const __m256i h = _mm256_hadd_epi32(dp4, sx4);
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), h);
        const int32_t dp8[4] = {lanes[0], lanes[1], lanes[4], lanes[5]};
        const int32_t sx8[4] = {lanes[2], lanes[3], lanes[6], lanes[7]};
        for (int l = 0; l < 4; ++l) {
            const int ls = (l < 2) ? ls0 : ls1;
            const int32_t d_term = (qhl[l] & 8u) ? -sx8[l] : sx8[l];
            sumi += ls * (8 * (dp8[l] - sx8[l]) + d_term);
        }
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

template <bool UseVnni>
struct Int8Avx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int nblocks = args.cols / 32;
        const int rem = args.cols - nblocks * 32;
        const int x_stride = args.act.row_stride_elems;
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        float acc[NR][NT]{};
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t off = static_cast<std::size_t>(b) * 32u;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + off + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[dr] + off));
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0& xb =
                        args.act.q8_0[static_cast<std::size_t>(t0 + dt) * x_stride + b];
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    acc[dr][dt] += xb.d * static_cast<float>(dp32_s8_s8<UseVnni>(w, x, xb.bsum));
                }
            }
        }
        if (rem > 0) {
            const std::size_t off = static_cast<std::size_t>(nblocks) * 32u;
            for (int dr = 0; dr < NR; ++dr) {
                const auto* wq = reinterpret_cast<const int8_t*>(wp[dr] + off);
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0& xb =
                        args.act.q8_0[static_cast<std::size_t>(t0 + dt) * x_stride + nblocks];
                    int32_t dp = 0;
                    for (int j = 0; j < rem; ++j) dp += static_cast<int>(wq[j]) * static_cast<int>(xb.qs[j]);
                    acc[dr][dt] += xb.d * static_cast<float>(dp);
                }
            }
        }
        for (int dr = 0; dr < NR; ++dr) {
            const float sc = scales != nullptr ? scales[r0 + dr] : 1.0f;
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] *= sc;
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <bool UseVnni>
inline bool dispatch_int_matvec(const QuantMatvecArgs& args) noexcept {
    using F = weights::ExpertFormat;
    switch (args.format) {
        case F::q4_0:    run_matvec_rows<4>(args, BlockQ8_0Driver{18, 32, dot_q4_0<UseVnni>}); return true;
        case F::q4_1:    run_matvec_rows<4>(args, BlockQ8_0Driver{20, 32, dot_q4_1<UseVnni>}); return true;
        case F::q5_0:    run_matvec_rows<4>(args, BlockQ8_0Driver{22, 32, dot_q5_0<UseVnni>}); return true;
        case F::q5_1:    run_matvec_rows<4>(args, BlockQ8_0Driver{24, 32, dot_q5_1<UseVnni>}); return true;
        case F::q8_0:    run_matvec_rows<4>(args, BlockQ8_0Driver{34, 32, dot_q8_0<UseVnni>}); return true;
        case F::iq4_nl:  run_matvec_rows<4>(args, BlockQ8_0Driver{18, 32, dot_iq4_nl<UseVnni>}); return true;
        case F::q2_0:    run_matvec_rows<4>(args, BlockQ8_0Driver{18, 64, dot_q2_0<UseVnni>}); return true;
        case F::q2_k:    run_matvec_rows<4>(args, BlockQ8_KDriver{84, dot_q2_k<UseVnni>}); return true;
        case F::q3_k:    run_matvec_rows<4>(args, BlockQ8_KDriver{110, dot_q3_k<UseVnni>}); return true;
        case F::q4_k:    run_matvec_rows<4>(args, BlockQ8_KDriver{144, dot_q4_k<UseVnni>}); return true;
        case F::q5_k:    run_matvec_rows<4>(args, BlockQ8_KDriver{176, dot_q5_k<UseVnni>}); return true;
        case F::q6_k:    run_matvec_rows<4>(args, BlockQ8_KDriver{210, dot_q6_k<UseVnni>}); return true;
        case F::iq4_xs:  run_matvec_rows<4>(args, BlockQ8_KDriver{136, dot_iq4_xs<UseVnni>}); return true;
        case F::iq3_s:   run_matvec_rows<4>(args, BlockQ8_KDriver{110, dot_iq3_s<UseVnni>}); return true;
        case F::iq3_xxs: run_matvec_rows<4>(args, BlockQ8_KDriver{98, dot_iq3_xxs<UseVnni>}); return true;
        case F::iq2_s:   run_matvec_rows<4>(args, BlockQ8_KDriver{82, dot_iq2_s<UseVnni>}); return true;
        case F::iq2_xs:  run_matvec_rows<4>(args, BlockQ8_KDriver{74, dot_iq2_xs<UseVnni>}); return true;
        case F::iq2_xxs: run_matvec_rows<4>(args, BlockQ8_KDriver{66, dot_iq2_xxs<UseVnni>}); return true;
        case F::iq1_s:   run_matvec_rows<4>(args, BlockQ8_KDriver{50, dot_iq1_s<UseVnni>}); return true;
        case F::iq1_m:   run_matvec_rows<4>(args, BlockQ8_KDriver{56, dot_iq1_m<UseVnni>}); return true;
        case F::int8:    run_matvec_rows<4>(args, Int8Avx2Kernel<UseVnni>{}); return true;
        case F::bf16:
        case F::fp8:
        case F::fp8_block:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::nvfp4:
        case F::mxfp4:
        case F::exl3:
            return false;
    }
    return false;
}

}  // namespace avx2_int
}  // namespace seppia::models::detail::quant

#endif
