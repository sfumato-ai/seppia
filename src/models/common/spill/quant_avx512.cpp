#include "models/common/spill/quant.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::models::detail::quant {
namespace {

using namespace seppia::kernels::iq_tables;

inline int32_t hsum_epi32_256(__m256i v) noexcept {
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

inline int32_t dp32_u8_s8(__m256i u8, __m256i s8) noexcept {
    return hsum_epi32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), u8, s8));
}

inline int32_t dp64_u8_s8(__m512i u8, __m512i s8) noexcept {
    return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), u8, s8));
}

inline __m256i unpack_nibbles_split32(const uint8_t* qs) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i mask = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
}

inline __m512i unpack_q2_0_64(const uint8_t* qs16) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m512i rep_raw = _mm512_broadcast_i32x4(raw);
    const __m512i shuf = _mm512_setr_epi32(
        0x00000000, 0x01010101, 0x02020202, 0x03030303,
        0x04040404, 0x05050505, 0x06060606, 0x07070707,
        0x08080808, 0x09090909, 0x0A0A0A0A, 0x0B0B0B0B,
        0x0C0C0C0C, 0x0D0D0D0D, 0x0E0E0E0E, 0x0F0F0F0F);
    const __m512i rep = _mm512_shuffle_epi8(rep_raw, shuf);
    const __m512i b0 = _mm512_and_si512(rep, _mm512_set1_epi32(0x00000003));
    const __m512i b1 = _mm512_and_si512(_mm512_srli_epi32(rep, 2), _mm512_set1_epi32(0x00000300));
    const __m512i b2 = _mm512_and_si512(_mm512_srli_epi32(rep, 4), _mm512_set1_epi32(0x00030000));
    const __m512i b3 = _mm512_and_si512(_mm512_srli_epi32(rep, 6), _mm512_set1_epi32(0x03000000));
    return _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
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
struct BlockQ8_0Driver512 {
    std::size_t block_bytes = 0;
    int qk = 32;
    BlockDot dot_fn{};

    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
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
struct BlockQ8_KDriver512 {
    std::size_t block_bytes = 0;
    BlockDot dot_fn{};

    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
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

inline float dot_q4_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i u = unpack_nibbles_split32(blk + 2);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return d * xb->d * static_cast<float>(dp32_u8_s8(u, x) - 8 * static_cast<int32_t>(xb->bsum));
}

inline float dot_q4_1(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const __m256i u = unpack_nibbles_split32(blk + 4);
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return xb->d * (d * static_cast<float>(dp32_u8_s8(u, x)) + m * static_cast<float>(xb->bsum));
}

inline float dot_q5_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __mmask32 qh_m = static_cast<__mmask32>(load_u32(blk + 2));
    const __m256i lo = unpack_nibbles_split32(blk + 6);
    const __m256i u = _mm256_mask_add_epi8(lo, qh_m, lo, _mm256_set1_epi8(0x10));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return d * xb->d * static_cast<float>(dp32_u8_s8(u, x) - 16 * static_cast<int32_t>(xb->bsum));
}

inline float dot_q5_1(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const __mmask32 qh_m = static_cast<__mmask32>(load_u32(blk + 4));
    const __m256i lo = unpack_nibbles_split32(blk + 8);
    const __m256i u = _mm256_mask_add_epi8(lo, qh_m, lo, _mm256_set1_epi8(0x10));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return xb->d * (d * static_cast<float>(dp32_u8_s8(u, x)) + m * static_cast<float>(xb->bsum));
}

inline float dot_q8_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
    const __m256i wu = _mm256_xor_si256(w, _mm256_set1_epi8(static_cast<char>(0x80u)));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return d * xb->d * static_cast<float>(dp32_u8_s8(wu, x) - 128 * static_cast<int32_t>(xb->bsum));
}

inline float dot_iq4_nl(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m256i lut_u8 = _mm256_add_epi8(
        _mm256_broadcastsi128_si256(
            _mm_load_si128(reinterpret_cast<const __m128i*>(k_iq4nl_values))),
        _mm256_set1_epi8(127));
    const __m256i u = _mm256_shuffle_epi8(lut_u8, unpack_nibbles_split32(blk + 2));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb->qs));
    return d * xb->d * static_cast<float>(dp32_u8_s8(u, x) - 127 * static_cast<int32_t>(xb->bsum));
}

inline float dot_q2_0(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const __m512i u64 = unpack_q2_0_64(blk + 2);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[0].qs));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[1].qs));
    const __m512i x64 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u64, x64);
    const int32_t dp0 = hsum_epi32_256(_mm512_castsi512_si256(dp)) - static_cast<int32_t>(xb[0].bsum);
    const int32_t dp1 =
        hsum_epi32_256(_mm512_extracti64x4_epi64(dp, 1)) - static_cast<int32_t>(xb[1].bsum);
    return d * (xb[0].d * static_cast<float>(dp0) + xb[1].d * static_cast<float>(dp1));
}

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
            const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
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
            const __mmask32 h_m =
                _mm256_test_epi8_mask(hm, _mm256_set1_epi8(static_cast<char>(bit)));
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(q, 2 * j), m3);
            const __m256i u = _mm256_mask_add_epi8(lo, h_m, lo, m4);
            const __m256i x =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + is * 16));
            const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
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
        const __m512i u64 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        const int sub0 = 2 * p;
        const int sub1 = sub0 + 1;
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        decode_k4_scale_min(sub0, scales, sc0, mn0);
        decode_k4_scale_min(sub1, scales, sc1, mn1);
        const __m512i x64 =
            _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + sub0 * 32));
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u64, x64);
        sum_d += static_cast<int32_t>(sc0) * hsum_epi32_256(_mm512_castsi512_si256(dp)) +
                 static_cast<int32_t>(sc1) * hsum_epi32_256(_mm512_extracti64x4_epi64(dp, 1));
        sum_m += static_cast<int32_t>(mn0) *
                     (static_cast<int32_t>(xb.bsums[2 * sub0]) +
                      static_cast<int32_t>(xb.bsums[2 * sub0 + 1])) +
                 static_cast<int32_t>(mn1) *
                     (static_cast<int32_t>(xb.bsums[2 * sub1]) +
                      static_cast<int32_t>(xb.bsums[2 * sub1 + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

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
        const __mmask32 hm0 =
            _mm256_test_epi8_mask(qh, _mm256_set1_epi8(static_cast<char>(1u << sub0)));
        const __mmask32 hm1 =
            _mm256_test_epi8_mask(qh, _mm256_set1_epi8(static_cast<char>(1u << sub1)));
        const __m256i lo0 = _mm256_and_si256(q, m0f);
        const __m256i lo1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
        const __m256i u0 = _mm256_mask_add_epi8(lo0, hm0, lo0, m10);
        const __m256i u1 = _mm256_mask_add_epi8(lo1, hm1, lo1, m10);
        const __m512i u64 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        decode_k4_scale_min(sub0, scales, sc0, mn0);
        decode_k4_scale_min(sub1, scales, sc1, mn1);
        const __m512i x64 =
            _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + sub0 * 32));
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u64, x64);
        sum_d += static_cast<int32_t>(sc0) * hsum_epi32_256(_mm512_castsi512_si256(dp)) +
                 static_cast<int32_t>(sc1) * hsum_epi32_256(_mm512_extracti64x4_epi64(dp, 1));
        sum_m += static_cast<int32_t>(mn0) *
                     (static_cast<int32_t>(xb.bsums[2 * sub0]) +
                      static_cast<int32_t>(xb.bsums[2 * sub0 + 1])) +
                 static_cast<int32_t>(mn1) *
                     (static_cast<int32_t>(xb.bsums[2 * sub1]) +
                      static_cast<int32_t>(xb.bsums[2 * sub1 + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

inline float dot_q6_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* ql_base = blk;
    const uint8_t* qh_base = blk + 128;
    const auto* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = f16_to_f32(load_u16(blk + 208));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    int32_t sumi = 0;
    for (int half = 0; half < 2; ++half) {
        const __m512i ql = _mm512_loadu_si512(reinterpret_cast<const void*>(ql_base + half * 64));
        const __m256i qh256 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_base + half * 32));
        const __m512i qh_lo = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_slli_epi16(qh256, 4), _mm256_set1_epi8(0x30))),
            _mm256_and_si256(_mm256_slli_epi16(qh256, 2), _mm256_set1_epi8(0x30)), 1);
        const __m512i qh_hi = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(qh256, _mm256_set1_epi8(0x30))),
            _mm256_and_si256(_mm256_srli_epi16(qh256, 2), _mm256_set1_epi8(0x30)), 1);
        const __m512i u_pair[2] = {
            _mm512_or_si512(_mm512_and_si512(ql, m0f), qh_lo),
            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m0f), qh_hi),
        };
        (void)m30;
        for (int p = 0; p < 2; ++p) {
            const int is0 = half * 8 + p * 4;
            const __m512i x64 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + is0 * 16));
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u_pair[p], x64);
            const __m256i d_lo = _mm512_castsi512_si256(dp);
            const __m256i d_hi = _mm512_extracti64x4_epi64(dp, 1);
            const int32_t vals[4] = {
                hsum_epi32_128(_mm256_castsi256_si128(d_lo)),
                hsum_epi32_128(_mm256_extracti128_si256(d_lo, 1)),
                hsum_epi32_128(_mm256_castsi256_si128(d_hi)),
                hsum_epi32_128(_mm256_extracti128_si256(d_hi, 1)),
            };
            for (int k = 0; k < 4; ++k) {
                sumi += static_cast<int32_t>(scales[is0 + k]) *
                        (vals[k] - 32 * static_cast<int32_t>(xb.bsums[is0 + k]));
            }
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq4_xs(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint16_t scales_h = load_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const __m512i lut_u8 = _mm512_add_epi8(
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(k_iq4nl_values))),
        _mm512_set1_epi8(127));
    int32_t sumi = 0;
    for (int p = 0; p < 4; ++p) {
        const int ib0 = 2 * p;
        const int ib1 = ib0 + 1;
        const __m256i n0 = unpack_nibbles_split32(qs + ib0 * 16);
        const __m256i n1 = unpack_nibbles_split32(qs + ib1 * 16);
        const __m512i u64 =
            _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1));
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + ib0 * 32));
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u64, x64);
        const int32_t ls0 = static_cast<int32_t>(((scales_l[ib0 >> 1] >> (4 * (ib0 & 1))) & 0x0Fu) |
                                                 (((scales_h >> (2 * ib0)) & 3u) << 4)) -
                            32;
        const int32_t ls1 = static_cast<int32_t>(((scales_l[ib1 >> 1] >> (4 * (ib1 & 1))) & 0x0Fu) |
                                                 (((scales_h >> (2 * ib1)) & 3u) << 4)) -
                            32;
        const int32_t bs0 =
            static_cast<int32_t>(xb.bsums[2 * ib0]) + static_cast<int32_t>(xb.bsums[2 * ib0 + 1]);
        const int32_t bs1 =
            static_cast<int32_t>(xb.bsums[2 * ib1]) + static_cast<int32_t>(xb.bsums[2 * ib1 + 1]);
        sumi += ls0 * (hsum_epi32_256(_mm512_castsi512_si256(dp)) - 127 * bs0) +
                ls1 * (hsum_epi32_256(_mm512_extracti64x4_epi64(dp, 1)) - 127 * bs1);
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline __m256i dp_grid4_signed_x(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
                                 uint32_t signs32, const int8_t* xq) noexcept {
    const __m256i g = _mm256_setr_epi64x(static_cast<int64_t>(g0), static_cast<int64_t>(g1),
                                         static_cast<int64_t>(g2), static_cast<int64_t>(g3));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
    const __m256i sx =
        _mm256_mask_sub_epi8(x, static_cast<__mmask32>(signs32), _mm256_setzero_si256(), x);
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), g, sx);
}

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
        const __m256i dp = dp_grid4_signed_x(
            k_iq2xxs_grid[a0 & 0xFFu], k_iq2xxs_grid[(a0 >> 8) & 0xFFu],
            k_iq2xxs_grid[(a0 >> 16) & 0xFFu], k_iq2xxs_grid[a0 >> 24], s32, xb.qs + ib * 32);
        sumi += ls * hsum_epi32_256(dp);
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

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
        const __m256i dp = dp_grid4_signed_x(
            k_iq2xs_grid[q0 & 511u], k_iq2xs_grid[q1 & 511u], k_iq2xs_grid[q2 & 511u],
            k_iq2xs_grid[q3 & 511u], s32, xb.qs + ib * 32);
        sumi += ls0 * hsum_epi32_128(_mm256_castsi256_si128(dp)) +
                ls1 * hsum_epi32_128(_mm256_extracti128_si256(dp, 1));
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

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
        const __m256i dp = dp_grid4_signed_x(
            k_iq2s_grid[qp[0] | ((qh_b << 8) & 0x300u)],
            k_iq2s_grid[qp[1] | ((qh_b << 6) & 0x300u)],
            k_iq2s_grid[qp[2] | ((qh_b << 4) & 0x300u)],
            k_iq2s_grid[qp[3] | ((qh_b << 2) & 0x300u)], s32, xb.qs + ib * 32);
        sumi += ls0 * hsum_epi32_128(_mm256_castsi256_si128(dp)) +
                ls1 * hsum_epi32_128(_mm256_extracti128_si256(dp, 1));
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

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
        sumi += ls * hsum_epi32_256(dp_grid4_signed_x(g0, g1, g2, g3, s32, xb.qs + ib * 32));
    }
    return 0.25f * d * xb.d * static_cast<float>(sumi);
}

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
        sumi += ls * hsum_epi32_256(dp_grid4_signed_x(g0, g1, g2, g3, s32, xb.qs + ib * 32));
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
        const int32_t dp = dp32_u8_s8(u, x);
        const int32_t sum_x32 =
            static_cast<int32_t>(xb.bsums[2 * ib]) + static_cast<int32_t>(xb.bsums[2 * ib + 1]);
        const int32_t d_term = (qh_w & 0x8000u) ? -sum_x32 : sum_x32;
        sumi += ls * (8 * (dp - sum_x32) + d_term);
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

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
        const __m256i dp4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
        const __m256i sx4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, x);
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

struct Int8Avx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int nblocks = args.cols / 32;
        const int rem = args.cols - nblocks * 32;
        const int x_stride = args.act.row_stride_elems;
        const __m512i x80_512 = _mm512_set1_epi8(static_cast<char>(0x80u));
        const __m256i x80_256 = _mm256_set1_epi8(static_cast<char>(0x80u));
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        float acc[NR][NT]{};
        int b = 0;
        for (; b + 1 < nblocks; b += 2) {
            const std::size_t off = static_cast<std::size_t>(b) * 32u;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + off + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m512i wu = _mm512_xor_si512(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(wp[dr] + off)), x80_512);
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0* xb =
                        args.act.q8_0 + static_cast<std::size_t>(t0 + dt) * x_stride + b;
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[0].qs));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[1].qs));
                    const __m512i x64 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
                    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, x64);
                    const int32_t d0 =
                        hsum_epi32_256(_mm512_castsi512_si256(dp)) - 128 * static_cast<int32_t>(xb[0].bsum);
                    const int32_t d1 = hsum_epi32_256(_mm512_extracti64x4_epi64(dp, 1)) -
                                       128 * static_cast<int32_t>(xb[1].bsum);
                    acc[dr][dt] += xb[0].d * static_cast<float>(d0) + xb[1].d * static_cast<float>(d1);
                }
            }
        }
        for (; b < nblocks; ++b) {
            const std::size_t off = static_cast<std::size_t>(b) * 32u;
            for (int dr = 0; dr < NR; ++dr) {
                const __m256i wu = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[dr] + off)), x80_256);
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0& xb =
                        args.act.q8_0[static_cast<std::size_t>(t0 + dt) * x_stride + b];
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    acc[dr][dt] += xb.d * static_cast<float>(dp32_u8_s8(wu, x) -
                                                             128 * static_cast<int32_t>(xb.bsum));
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

inline __m512 decode_e4m3_16_avx512(__m128i raw16) noexcept {
    const __m512i b = _mm512_cvtepu8_epi32(raw16);
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x80)), 24);
    const __m512i mag = _mm512_and_si512(b, _mm512_set1_epi32(0x7F));
    const __m512i norm =
        _mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(0x3C000000));
    const __m512 sub_f = _mm512_mul_ps(_mm512_cvtepi32_ps(mag), _mm512_set1_ps(1.0f / 512.0f));
    const __mmask16 is_sub = _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(8));
    const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(0x7F));
    __m512i u = _mm512_mask_mov_epi32(norm, is_sub, _mm512_castps_si512(sub_f));
    u = _mm512_mask_mov_epi32(u, is_nan, _mm512_set1_epi32(0x7FC00000));
    return _mm512_castsi512_ps(_mm512_or_si512(sign, u));
}

inline void fwht128_inplace_avx512(float* v) noexcept {
    const __m512 neg0 = _mm512_set1_ps(-0.0f);
    __m512 r[8];
    for (int i = 0; i < 8; ++i) {
        __m512 x = _mm512_loadu_ps(v + i * 16);
        x = _mm512_add_ps(_mm512_permute_ps(x, 0xB1), _mm512_mask_xor_ps(x, 0xAAAAu, x, neg0));
        x = _mm512_add_ps(_mm512_permute_ps(x, 0x4E), _mm512_mask_xor_ps(x, 0xCCCCu, x, neg0));
        x = _mm512_add_ps(_mm512_shuffle_f32x4(x, x, _MM_SHUFFLE(2, 3, 0, 1)),
                          _mm512_mask_xor_ps(x, 0xF0F0u, x, neg0));
        x = _mm512_add_ps(_mm512_shuffle_f32x4(x, x, _MM_SHUFFLE(1, 0, 3, 2)),
                          _mm512_mask_xor_ps(x, 0xFF00u, x, neg0));
        r[i] = x;
    }
    for (int step = 1; step < 8; step <<= 1) {
        for (int i = 0; i < 8; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const __m512 a = r[i + j];
                const __m512 b = r[i + j + step];
                r[i + j] = _mm512_add_ps(a, b);
                r[i + j + step] = _mm512_sub_ps(a, b);
            }
        }
    }
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + i * 16, r[i]);
}

inline void decode_mcg16_avx512(const uint32_t (&st)[16], float (&out)[16]) noexcept {
    const __m512i sv = _mm512_loadu_si512(reinterpret_cast<const void*>(st));
    const __m512i prod =
        _mm512_mullo_epi32(sv, _mm512_set1_epi32(static_cast<int>(weights::k_exl3_mcg_mult)));
    const __m512i x = _mm512_xor_si512(
        _mm512_and_si512(prod, _mm512_set1_epi32(static_cast<int>(0x8FFF8FFFu))),
        _mm512_set1_epi32(0x3B603B60));
    const __m256i lo16 = _mm512_cvtepi32_epi16(x);
    const __m256i hi16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(x, 16));
    const __m512 sum = _mm512_add_ps(_mm512_cvtph_ps(lo16), _mm512_cvtph_ps(hi16));
    const __m512 rounded = _mm512_cvtph_ps(_mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    _mm512_storeu_ps(out, rounded);
}

struct Bf16F32Avx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* w_u16 = reinterpret_cast<const uint16_t*>(args.w_data);
        const uint16_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = w_u16 + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        __m512 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm512_setzero_ps();
        }
        int c = 0;
        for (; c + 16 <= args.cols; c += 16) {
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c + 128), _MM_HINT_T0);
            }
            __m512 xv[NT];
            for (int dt = 0; dt < NT; ++dt) {
                xv[dt] = _mm512_loadu_ps(
                    args.act.f32 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp[dr] + c));
                const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm512_fmadd_ps(wv, xv[dt], vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = _mm512_reduce_add_ps(vacc[dr][dt]);
        }
        for (; c < args.cols; ++c) {
            for (int dr = 0; dr < NR; ++dr) {
                const float wv = bf16_to_f32(wp[dr][c]);
                for (int dt = 0; dt < NT; ++dt) {
                    acc[dr][dt] += wv *
                                   args.act.f32[static_cast<std::size_t>(t0 + dt) *
                                                    args.act.row_stride_elems +
                                                c];
                }
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

#if !defined(_MSC_VER) || defined(__clang__)
[[gnu::noinline, gnu::target("avx512bf16,avx512vbmi")]]
#endif
void bf16_matvec_avx512_bf16_impl(const QuantMatvecArgs& args) noexcept {
    if (args.row_begin >= args.row_end || args.nt <= 0) return;
    const auto* w_u16 = reinterpret_cast<const uint16_t*>(args.w_data);
    const uint16_t* x_bf16 = args.act.bf16;
    const float factor = args.factor;
    for (int t0 = 0; t0 < args.nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, args.nt - t0);
        int r = args.row_begin;
        for (; r + 1 < args.row_end; r += 2) {
            const uint16_t* w0 = w_u16 + static_cast<std::size_t>(r) * args.cols;
            const uint16_t* w1 = w0 + args.cols;
            __m512 acc0[k_spill_tile_nt];
            __m512 acc1[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) {
                acc0[dt] = _mm512_setzero_ps();
                acc1[dt] = _mm512_setzero_ps();
            }
            int c = 0;
            for (; c + 32 <= args.cols; c += 32) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + c + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + c + 128), _MM_HINT_T0);
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(w0 + c)));
                const __m512bh wb1 = std::bit_cast<__m512bh>(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(w1 + c)));
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512bh xb = std::bit_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const void*>(
                            x_bf16 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems +
                            c)));
                    acc0[dt] = _mm512_dpbf16_ps(acc0[dt], wb0, xb);
                    acc1[dt] = _mm512_dpbf16_ps(acc1[dt], wb1, xb);
                }
            }
            const int lr = r - args.row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                float s0 = _mm512_reduce_add_ps(acc0[dt]);
                float s1 = _mm512_reduce_add_ps(acc1[dt]);
                const uint16_t* xr =
                    x_bf16 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems;
                for (int tc = c; tc < args.cols; ++tc) {
                    const float xv = bf16_to_f32(xr[tc]);
                    s0 += bf16_to_f32(w0[tc]) * xv;
                    s1 += bf16_to_f32(w1[tc]) * xv;
                }
                float* dst = args.y_out + static_cast<std::size_t>(t0 + dt) * args.y_stride + lr;
                dst[0] = s0 * factor;
                dst[1] = s1 * factor;
            }
        }
        for (; r < args.row_end; ++r) {
            const uint16_t* w0 = w_u16 + static_cast<std::size_t>(r) * args.cols;
            __m512 acc0[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) acc0[dt] = _mm512_setzero_ps();
            int c = 0;
            for (; c + 32 <= args.cols; c += 32) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + c + 128), _MM_HINT_T0);
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(w0 + c)));
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512bh xb = std::bit_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const void*>(
                            x_bf16 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems +
                            c)));
                    acc0[dt] = _mm512_dpbf16_ps(acc0[dt], wb0, xb);
                }
            }
            const int lr = r - args.row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                float s0 = _mm512_reduce_add_ps(acc0[dt]);
                const uint16_t* xr =
                    x_bf16 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems;
                for (int tc = c; tc < args.cols; ++tc) s0 += bf16_to_f32(w0[tc]) * bf16_to_f32(xr[tc]);
                args.y_out[static_cast<std::size_t>(t0 + dt) * args.y_stride + lr] = s0 * factor;
            }
        }
    }
}

struct Fp8Avx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        __m512 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm512_setzero_ps();
        }
        int c = 0;
        for (; c + 16 <= args.cols; c += 16) {
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m512 xv[NT];
            for (int dt = 0; dt < NT; ++dt) {
                xv[dt] = _mm512_loadu_ps(
                    args.act.f32 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m512 wv = decode_e4m3_16_avx512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c)));
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm512_fmadd_ps(wv, xv[dt], vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = _mm512_reduce_add_ps(vacc[dr][dt]);
        }
        for (; c < args.cols; ++c) {
            for (int dr = 0; dr < NR; ++dr) {
                const float wv = k_e4m3_f32_lut[wp[dr][c]];
                for (int dt = 0; dt < NT; ++dt) {
                    acc[dr][dt] += wv *
                                   args.act.f32[static_cast<std::size_t>(t0 + dt) *
                                                    args.act.row_stride_elems +
                                                c];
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

struct Fp8BlockAvx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int col_blocks = args.cols >> 7;
        const uint8_t* wp[NR];
        const float* sp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            wp[dr] = args.w_data + static_cast<std::size_t>(r) * args.cols;
            sp[dr] = scales + static_cast<std::size_t>(r >> 7) * col_blocks;
        }
        __m512 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm512_setzero_ps();
        }
        for (int cb = 0; cb < col_blocks; ++cb) {
            const int c0 = cb << 7;
            __m512 bacc[NR][NT];
            for (int dr = 0; dr < NR; ++dr) {
                for (int dt = 0; dt < NT; ++dt) bacc[dr][dt] = _mm512_setzero_ps();
            }
            for (int k = 0; k < 128; k += 16) {
                for (int dr = 0; dr < NR; ++dr) {
                    _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c0 + k + k_prefetch_bytes),
                                 _MM_HINT_T0);
                }
                __m512 xv[NT];
                for (int dt = 0; dt < NT; ++dt) {
                    xv[dt] = _mm512_loadu_ps(
                        args.act.f32 +
                        static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c0 + k);
                }
                for (int dr = 0; dr < NR; ++dr) {
                    const __m512 wv = decode_e4m3_16_avx512(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0 + k)));
                    for (int dt = 0; dt < NT; ++dt) {
                        bacc[dr][dt] = _mm512_fmadd_ps(wv, xv[dt], bacc[dr][dt]);
                    }
                }
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m512 sc = _mm512_set1_ps(sp[dr][cb]);
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm512_fmadd_ps(bacc[dr][dt], sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = _mm512_reduce_add_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <bool kBlock32>
struct Mxfp8Avx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const uint8_t*>(args.w_scale);
        const int nblocks = args.cols >> 5;
        const uint8_t* wp[NR];
        const uint8_t* sp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            wp[dr] = args.w_data + static_cast<std::size_t>(r) * args.cols;
            const std::size_t sc_row =
                kBlock32 ? static_cast<std::size_t>(r >> 5) : static_cast<std::size_t>(r);
            sp[dr] = scales + sc_row * nblocks;
        }
        __m512 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm512_setzero_ps();
        }
        for (int b = 0; b < nblocks; ++b) {
            const int c0 = b << 5;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c0 + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m512 x0[NT], x1[NT];
            for (int dt = 0; dt < NT; ++dt) {
                const float* xp = args.act.f32 +
                                  static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c0;
                x0[dt] = _mm512_loadu_ps(xp);
                x1[dt] = _mm512_loadu_ps(xp + 16);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m512 sc = _mm512_set1_ps(k_e8m0_lut[sp[dr][b]]);
                const __m512 w0 = decode_e4m3_16_avx512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0)));
                const __m512 w1 = decode_e4m3_16_avx512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0 + 16)));
                for (int dt = 0; dt < NT; ++dt) {
                    const __m512 prod = _mm512_fmadd_ps(w1, x1[dt], _mm512_mul_ps(w0, x0[dt]));
                    vacc[dr][dt] = _mm512_fmadd_ps(prod, sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = _mm512_reduce_add_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Nvfp4Avx512Kernel {
    template <int NR, int NT>
    void eval(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const uint8_t*>(args.w_scale);
        const int nblocks = args.cols >> 4;
        const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * 8u;
        const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
        const __m128i mask = _mm_set1_epi8(0x0F);
        const uint8_t* wp[NR];
        const uint8_t* sp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            wp[dr] = args.w_data + static_cast<std::size_t>(r) * row_bytes;
            sp[dr] = scales + static_cast<std::size_t>(r) * nblocks;
        }
        __m512 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm512_setzero_ps();
        }
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * 8u;
            const int c0 = b << 4;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + boff + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m512 xv[NT];
            for (int dt = 0; dt < NT; ++dt) {
                xv[dt] = _mm512_loadu_ps(
                    args.act.f32 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems +
                    c0);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m128i raw8 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp[dr] + boff));
                const __m128i interleaved =
                    _mm_unpacklo_epi8(_mm_and_si128(raw8, mask),
                                      _mm_and_si128(_mm_srli_epi16(raw8, 4), mask));
                const __m512 wv =
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, interleaved)));
                const __m512 sc = _mm512_set1_ps(0.5f * k_e4m3_f32_lut[sp[dr][b]]);
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm512_fmadd_ps(_mm512_mul_ps(wv, xv[dt]), sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = _mm512_reduce_add_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <int K>
void matvec_exl3_avx512_k(const QuantMatvecArgs& args) noexcept {
    constexpr int k_tw = 8 * K;
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(args.w_data);
    const int kt = args.cols >> 4;
    const std::size_t nb_stride = static_cast<std::size_t>(kt) * 8u * k_tw;
    const int strip_begin = args.row_begin >> 7;
    const int strip_end = args.row_end >> 7;
    const __m512 vscale = _mm512_set1_ps(k_exl3_had_scale * args.factor);

    for (int t0 = 0; t0 < args.nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, args.nt - t0);
        for (int nb = strip_begin; nb < strip_end; ++nb) {
            alignas(64) float y_had[k_spill_tile_nt][128]{};
            const uint32_t* strip_ptr = w_u32 + static_cast<std::size_t>(nb) * nb_stride;
            for (int k = 0; k < kt; ++k) {
                const int k0 = k << 4;
                for (int wn = 0; wn < 8; ++wn) {
                    const uint32_t* tile =
                        strip_ptr + (static_cast<std::size_t>(k) * 8u + wn) * k_tw;
                    _mm_prefetch(reinterpret_cast<const char*>(tile + k_tw), _MM_HINT_T0);
                    for (int lane = 0; lane < 32; lane += 2) {
                        uint32_t st0[8], st1[8];
                        exl3_extract_lane_states<K>(tile, lane, st0);
                        exl3_extract_lane_states<K>(tile, lane + 1, st1);
                        alignas(64) uint32_t st16[16];
                        std::memcpy(st16, st0, sizeof(st0));
                        std::memcpy(st16 + 8, st1, sizeof(st1));
                        alignas(64) float wv[16];
                        decode_mcg16_avx512(st16, wv);
                        for (int dl = 0; dl < 2; ++dl) {
                            const int l = lane + dl;
                            const float* w = wv + dl * 8;
                            const int n_lo = wn * 16 + (l >> 2);
                            const int n_hi = n_lo + 8;
                            const int k_lo = k0 + 2 * (l & 3);
                            const int k_hi = k_lo + 8;
                            for (int dt = 0; dt < sub_nt; ++dt) {
                                const float* xp =
                                    args.act.f32 +
                                    static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems;
                                y_had[dt][n_lo] += w[0] * xp[k_lo] + w[1] * xp[k_lo + 1] +
                                                   w[2] * xp[k_hi] + w[3] * xp[k_hi + 1];
                                y_had[dt][n_hi] += w[4] * xp[k_lo] + w[5] * xp[k_lo + 1] +
                                                   w[6] * xp[k_hi] + w[7] * xp[k_hi + 1];
                            }
                        }
                    }
                }
            }
            const int row0 = nb << 7;
            const int lr0 = row0 - args.row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                fwht128_inplace_avx512(y_had[dt]);
                float* dst = args.y_out + static_cast<std::size_t>(t0 + dt) * args.y_stride + lr0;
                for (int i = 0; i < 128; i += 16) {
                    const __m512 yv = _mm512_load_ps(y_had[dt] + i);
                    const __m512 sv = args.w_svh != nullptr
                                          ? _mm512_cvtph_ps(_mm256_loadu_si256(
                                                reinterpret_cast<const __m256i*>(args.w_svh + row0 + i)))
                                          : _mm512_set1_ps(1.0f);
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(yv, sv), vscale));
                }
            }
        }
    }
}

inline bool has_nonfinite_16(__m512 v) noexcept {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i u = _mm512_castps_si512(v);
    return _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, exp_mask), exp_mask) != 0u;
}

inline int32_t hsum_epi8_16(__m128i v) noexcept {
    const __m128i s16 = _mm_add_epi16(_mm_cvtepi8_epi16(v), _mm_cvtepi8_epi16(_mm_srli_si128(v, 8)));
    return hsum_epi32_128(_mm_madd_epi16(s16, _mm_set1_epi16(1)));
}

inline __m128i quantize_16_avx512(__m512 v, __m512 vinv_d) noexcept {
    const __m512 clamped = _mm512_max_ps(
        _mm512_set1_ps(-127.0f), _mm512_min_ps(_mm512_set1_ps(127.0f), _mm512_mul_ps(v, vinv_d)));
    return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(clamped));
}

}  // namespace

void quantize_row_q8_0_avx512(const float* src, int cols, BlockQ8_0* dst) noexcept {
    const int full_blocks = cols / 32;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (int b = 0; b < full_blocks; ++b) {
        const float* x = src + static_cast<std::size_t>(b) * 32u;
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        BlockQ8_0& out = dst[b];
        if (has_nonfinite_16(v0) || has_nonfinite_16(v1)) {
            out.d = 0.0f;
            out.bsum = 0;
            out.pad = 0;
            std::memset(out.qs, 0, sizeof(out.qs));
            continue;
        }
        const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f && d > 0.0f) ? (127.0f / amax) : 0.0f;
        if (inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            out.bsum = 0;
            out.pad = 0;
            std::memset(out.qs, 0, sizeof(out.qs));
            continue;
        }
        const __m512 vinv = _mm512_set1_ps(inv_d);
        const __m128i q0 = quantize_16_avx512(v0, vinv);
        const __m128i q1 = quantize_16_avx512(v1, vinv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs), q0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs + 16), q1);
        out.d = d;
        out.bsum = static_cast<int16_t>(hsum_epi8_16(q0) + hsum_epi8_16(q1));
        out.pad = 0;
    }
    const int rem = cols - full_blocks * 32;
    if (rem > 0) {
        quantize_row_q8_0_scalar(src + static_cast<std::size_t>(full_blocks) * 32u, rem,
                                 dst + full_blocks);
    }
}

void quantize_row_q8_k_avx512(const float* src, int cols, BlockQ8_K* dst) noexcept {
    const int nblocks = cols / 256;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (int b = 0; b < nblocks; ++b) {
        const float* x = src + static_cast<std::size_t>(b) * 256u;
        BlockQ8_K& out = dst[b];
        __m512 vmax = _mm512_setzero_ps();
        bool nonfinite = false;
        for (int i = 0; i < 256; i += 16) {
            const __m512 v = _mm512_loadu_ps(x + i);
            if (has_nonfinite_16(v)) {
                nonfinite = true;
                break;
            }
            vmax = _mm512_max_ps(
                vmax, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask)));
        }
        const float amax = nonfinite ? 0.0f : _mm512_reduce_max_ps(vmax);
        const float d = amax / 127.0f;
        const float inv_d = (!nonfinite && amax > 0.0f && d > 0.0f) ? (127.0f / amax) : 0.0f;
        if (nonfinite || inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            std::memset(out.qs, 0, sizeof(out.qs));
            std::memset(out.bsums, 0, sizeof(out.bsums));
            continue;
        }
        const __m512 vinv = _mm512_set1_ps(inv_d);
        for (int g = 0; g < 16; ++g) {
            const __m128i q = quantize_16_avx512(_mm512_loadu_ps(x + g * 16), vinv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs + g * 16), q);
            out.bsums[g] = static_cast<int16_t>(hsum_epi8_16(q));
        }
        out.d = d;
    }
}

void fwht128_row_avx512(const float* src, const uint16_t* suh, int cols, float* dst) noexcept {
    const __m512 vscale = _mm512_set1_ps(k_exl3_had_scale);
    for (int c0 = 0; c0 < cols; c0 += 128) {
        float* out = dst + c0;
        if (suh != nullptr) {
            for (int j = 0; j < 128; j += 16) {
                const __m512 xv = _mm512_loadu_ps(src + c0 + j);
                const __m512 sv = _mm512_cvtph_ps(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(suh + c0 + j)));
                _mm512_storeu_ps(out + j, _mm512_mul_ps(xv, sv));
            }
        } else {
            std::memcpy(out, src + c0, 128u * sizeof(float));
        }
        fwht128_inplace_avx512(out);
        for (int j = 0; j < 128; j += 16) {
            _mm512_storeu_ps(out + j, _mm512_mul_ps(_mm512_loadu_ps(out + j), vscale));
        }
    }
}

void matvec_avx512(const QuantMatvecArgs& args, bool use_bf16) noexcept {
    using F = weights::ExpertFormat;
    switch (args.format) {
        case F::q4_0:          run_matvec_rows<8>(args, BlockQ8_0Driver512{18, 32, dot_q4_0}); return;
        case F::q4_1:          run_matvec_rows<8>(args, BlockQ8_0Driver512{20, 32, dot_q4_1}); return;
        case F::q5_0:          run_matvec_rows<8>(args, BlockQ8_0Driver512{22, 32, dot_q5_0}); return;
        case F::q5_1:          run_matvec_rows<8>(args, BlockQ8_0Driver512{24, 32, dot_q5_1}); return;
        case F::q8_0:          run_matvec_rows<8>(args, BlockQ8_0Driver512{34, 32, dot_q8_0}); return;
        case F::iq4_nl:        run_matvec_rows<8>(args, BlockQ8_0Driver512{18, 32, dot_iq4_nl}); return;
        case F::q2_0:          run_matvec_rows<8>(args, BlockQ8_0Driver512{18, 64, dot_q2_0}); return;
        case F::q2_k:          run_matvec_rows<8>(args, BlockQ8_KDriver512{84, dot_q2_k}); return;
        case F::q3_k:          run_matvec_rows<8>(args, BlockQ8_KDriver512{110, dot_q3_k}); return;
        case F::q4_k:          run_matvec_rows<8>(args, BlockQ8_KDriver512{144, dot_q4_k}); return;
        case F::q5_k:          run_matvec_rows<8>(args, BlockQ8_KDriver512{176, dot_q5_k}); return;
        case F::q6_k:          run_matvec_rows<8>(args, BlockQ8_KDriver512{210, dot_q6_k}); return;
        case F::iq4_xs:        run_matvec_rows<8>(args, BlockQ8_KDriver512{136, dot_iq4_xs}); return;
        case F::iq3_s:         run_matvec_rows<8>(args, BlockQ8_KDriver512{110, dot_iq3_s}); return;
        case F::iq3_xxs:       run_matvec_rows<8>(args, BlockQ8_KDriver512{98, dot_iq3_xxs}); return;
        case F::iq2_s:         run_matvec_rows<8>(args, BlockQ8_KDriver512{82, dot_iq2_s}); return;
        case F::iq2_xs:        run_matvec_rows<8>(args, BlockQ8_KDriver512{74, dot_iq2_xs}); return;
        case F::iq2_xxs:       run_matvec_rows<8>(args, BlockQ8_KDriver512{66, dot_iq2_xxs}); return;
        case F::iq1_s:         run_matvec_rows<8>(args, BlockQ8_KDriver512{50, dot_iq1_s}); return;
        case F::iq1_m:         run_matvec_rows<8>(args, BlockQ8_KDriver512{56, dot_iq1_m}); return;
        case F::int8:          run_matvec_rows<8>(args, Int8Avx512Kernel{}); return;
        case F::bf16:
            if (use_bf16 && args.act.kind == CpuActKind::bf16 && args.act.bf16 != nullptr) {
                bf16_matvec_avx512_bf16_impl(args);
            } else {
                run_matvec_rows<8>(args, Bf16F32Avx512Kernel{});
            }
            return;
        case F::fp8:           run_matvec_rows<8>(args, Fp8Avx512Kernel{}); return;
        case F::fp8_block:     run_matvec_rows<8>(args, Fp8BlockAvx512Kernel{}); return;
        case F::mxfp8:         run_matvec_rows<8>(args, Mxfp8Avx512Kernel<false>{}); return;
        case F::mxfp8_block32: run_matvec_rows<8>(args, Mxfp8Avx512Kernel<true>{}); return;
        case F::nvfp4:         run_matvec_rows<8>(args, Nvfp4Avx512Kernel{}); return;
        case F::exl3:
            if (args.exl3_bits == 2u) matvec_exl3_avx512_k<2>(args);
            else if (args.exl3_bits == 3u) matvec_exl3_avx512_k<3>(args);
            else if (args.exl3_bits == 4u) matvec_exl3_avx512_k<4>(args);
            return;
        case F::mxfp4:
            return;
    }
}

}  // namespace seppia::models::detail::quant

#endif
