#include "kernels/cpu/moe/quant.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::kernels::cpu::moe {
namespace {

constexpr std::size_t k_prefetch_ahead_bytes = 272;

alignas(64) constexpr uint16_t k_e2m1_bf16_lut[32] = {
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
};

inline __m512 dot_mxfp4_block_avx512_nt1(const uint8_t* blk, __m128i lut, __m128i mask, __m512 x_lo,
                                         __m512 x_hi, __m512 acc) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
    const __m128i hi_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_s8));
    const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_s8));
    const __m512 sc = _mm512_set1_ps(k_e8m0_half_lut[blk[0]]);
    const __m512 prod = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
    return _mm512_fmadd_ps(prod, sc, acc);
}

inline __m512 dot_mxfp4_pair_avx512_nt1(const uint8_t* blk0, const uint8_t* blk1, __m512i lut512,
                                        __m512i mask512, const float* xp, __m512 acc) noexcept {
    const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
    const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
    const __m256i raw01 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);
    const __m512i rep = _mm512_shuffle_i64x2(_mm512_castsi256_si512(raw01),
                                             _mm512_castsi256_si512(raw01), _MM_SHUFFLE(1, 1, 0, 0));
    const __m512i shifted = _mm512_mask_srli_epi16(rep, 0xFF00FF00u, rep, 4);
    const __m512i s8 = _mm512_shuffle_epi8(lut512, _mm512_and_si512(shifted, mask512));
    const __m256i s8_0 = _mm512_castsi512_si256(s8);
    const __m256i s8_1 = _mm512_extracti64x4_epi64(s8, 1);
    const __m512 w0_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(s8_0)));
    const __m512 w0_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(s8_0, 1)));
    const __m512 w1_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(s8_1)));
    const __m512 w1_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(s8_1, 1)));
    const __m512 p0 =
        _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0_lo, _mm512_loadu_ps(xp)));
    const __m512 p1 = _mm512_fmadd_ps(w1_hi, _mm512_loadu_ps(xp + 48),
                                      _mm512_mul_ps(w1_lo, _mm512_loadu_ps(xp + 32)));
    acc = _mm512_fmadd_ps(p0, _mm512_set1_ps(k_e8m0_half_lut[blk0[0]]), acc);
    return _mm512_fmadd_ps(p1, _mm512_set1_ps(k_e8m0_half_lut[blk1[0]]), acc);
}

void matvec_avx512_f32_nt1(const uint8_t* w_base, int row_begin, int row_end, int nblocks,
                           std::size_t row_bytes, const float* x_f32, float* y_out) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(lut);
    const __m512i mask512 = _mm512_set1_epi8(0x0F);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const uint8_t* w2 = w1 + row_bytes;
        const uint8_t* w3 = w2 + row_bytes;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        int b = 0;
        for (; b + 1 < nblocks; b += 2) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            acc0 = dot_mxfp4_pair_avx512_nt1(w0 + boff, w0 + boff + k_mxfp4_block_bytes, lut512,
                                             mask512, xp, acc0);
            acc1 = dot_mxfp4_pair_avx512_nt1(w1 + boff, w1 + boff + k_mxfp4_block_bytes, lut512,
                                             mask512, xp, acc1);
            acc2 = dot_mxfp4_pair_avx512_nt1(w2 + boff, w2 + boff + k_mxfp4_block_bytes, lut512,
                                             mask512, xp, acc2);
            acc3 = dot_mxfp4_pair_avx512_nt1(w3 + boff, w3 + boff + k_mxfp4_block_bytes, lut512,
                                             mask512, xp, acc3);
        }
        for (; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m512 x_lo = _mm512_loadu_ps(xp);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            acc0 = dot_mxfp4_block_avx512_nt1(w0 + boff, lut, mask, x_lo, x_hi, acc0);
            acc1 = dot_mxfp4_block_avx512_nt1(w1 + boff, lut, mask, x_lo, x_hi, acc1);
            acc2 = dot_mxfp4_block_avx512_nt1(w2 + boff, lut, mask, x_lo, x_hi, acc2);
            acc3 = dot_mxfp4_block_avx512_nt1(w3 + boff, lut, mask, x_lo, x_hi, acc3);
        }
        const int lr = r - row_begin;
        y_out[lr] = _mm512_reduce_add_ps(acc0);
        y_out[lr + 1] = _mm512_reduce_add_ps(acc1);
        y_out[lr + 2] = _mm512_reduce_add_ps(acc2);
        y_out[lr + 3] = _mm512_reduce_add_ps(acc3);
    }
    for (; r < row_end; ++r) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        __m512 acc0 = _mm512_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m512 x_lo = _mm512_loadu_ps(xp);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            acc0 = dot_mxfp4_block_avx512_nt1(w0 + boff, lut, mask, x_lo, x_hi, acc0);
        }
        y_out[r - row_begin] = _mm512_reduce_add_ps(acc0);
    }
}

#if !defined(_MSC_VER) || defined(__clang__)
[[gnu::target("avx512bf16,avx512vbmi")]]
#endif
void mxfp4_matvec_avx512_bf16_impl(const uint8_t* w_base, int row_begin, int row_end, int cols,
                                   const uint16_t* x_bf16, int nt, float* y_out,
                                   int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    const __m512i bf16_lut = _mm512_load_si512(reinterpret_cast<const void*>(k_e2m1_bf16_lut));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        int r = row_begin;
        for (; r + 1 < row_end; r += 2) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            __m512 acc0[k_spill_tile_nt];
            __m512 acc1[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) {
                acc0[dt] = _mm512_setzero_ps();
                acc1[dt] = _mm512_setzero_ps();
            }
            for (int b = 0; b < nblocks; ++b) {
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const uint8_t* blk1 = w1 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_lut[blk0[0]]);
                const __m512 sc1 = _mm512_set1_ps(k_e8m0_lut[blk1[0]]);

                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m256i nib0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), _mm_and_si128(raw0, mask_lo));
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib0), bf16_lut));

                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
                const __m256i nib1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo), _mm_and_si128(raw1, mask_lo));
                const __m512bh wb1 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib1), bf16_lut));

                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off));
                    const __m512bh xb = std::bit_cast<__m512bh>(xv);
                    const __m512 d0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wb0, xb);
                    const __m512 d1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wb1, xb);
                    acc0[dt] = _mm512_fmadd_ps(d0, sc0, acc0[dt]);
                    acc1[dt] = _mm512_fmadd_ps(d1, sc1, acc1[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr + 1] =
                    _mm512_reduce_add_ps(acc1[dt]);
            }
        }

        for (; r < row_end; ++r) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            __m512 acc0[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) acc0[dt] = _mm512_setzero_ps();
            for (int b = 0; b < nblocks; ++b) {
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_lut[blk0[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m256i nib0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), _mm_and_si128(raw0, mask_lo));
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib0), bf16_lut));
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off));
                    const __m512 d0 =
                        _mm512_dpbf16_ps(_mm512_setzero_ps(), wb0, std::bit_cast<__m512bh>(xv));
                    acc0[dt] = _mm512_fmadd_ps(d0, sc0, acc0[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
            }
        }
    }
}

inline __m512 round_bf16_avx512(__m512 x) noexcept {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 is_nan = _mm512_cmpgt_epi32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    const __m512i hi_mask = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(u, bias), hi_mask);
    const __m512i qnan =
        _mm512_or_si512(_mm512_and_si512(u, hi_mask), _mm512_set1_epi32(0x00400000));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(rounded, is_nan, qnan));
}

inline __m512 tanh_avx512(__m512 x) noexcept {
    const __m512 hi = _mm512_set1_ps(7.90531110763549805f);
    const __m512 lo = _mm512_set1_ps(-7.90531110763549805f);
    const __m512 xc = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 x2 = _mm512_mul_ps(xc, xc);
    __m512 p = _mm512_fmadd_ps(x2, _mm512_set1_ps(-2.76076847742355e-16f),
                               _mm512_set1_ps(2.00018790482477e-13f));
    p = _mm512_fmadd_ps(x2, p, _mm512_set1_ps(-8.60467152213735e-11f));
    p = _mm512_fmadd_ps(x2, p, _mm512_set1_ps(5.12229709037114e-08f));
    p = _mm512_fmadd_ps(x2, p, _mm512_set1_ps(1.48572235717979e-05f));
    p = _mm512_fmadd_ps(x2, p, _mm512_set1_ps(6.37261928875436e-04f));
    p = _mm512_fmadd_ps(x2, p, _mm512_set1_ps(4.89352455891786e-03f));
    p = _mm512_mul_ps(xc, p);

    __m512 q = _mm512_fmadd_ps(x2, _mm512_set1_ps(1.19825839466702e-06f),
                               _mm512_set1_ps(1.18534705686654e-04f));
    q = _mm512_fmadd_ps(x2, q, _mm512_set1_ps(2.26843463243900e-03f));
    q = _mm512_fmadd_ps(x2, q, _mm512_set1_ps(4.89352518554385e-03f));
    const __m512 res = _mm512_div_ps(p, q);
    const __mmask16 is_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    return _mm512_mask_mov_ps(res, is_nan, x);
}

inline __m512 decode_e8m0_half_avx512(__m512i e) noexcept {
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 m_zero = _mm512_cmpeq_epi32_mask(e, _mm512_setzero_si512());
    const __mmask16 m_one = _mm512_cmpeq_epi32_mask(e, _mm512_set1_epi32(1));
    const __mmask16 m_nan = _mm512_cmpeq_epi32_mask(e, _mm512_set1_epi32(255));
    __m512i bits = _mm512_mask_mov_epi32(normal, m_zero, _mm512_set1_epi32(0x00200000));
    bits = _mm512_mask_mov_epi32(bits, m_one, _mm512_set1_epi32(0x00400000));
    bits = _mm512_mask_mov_epi32(bits, m_nan, _mm512_set1_epi32(0x7FC00000));
    return _mm512_castsi512_ps(bits);
}

inline void decode_e8m0_pair_avx512(__m256i sc32, __m256i byte_lo_mask, __m512& sc_e,
                                    __m512& sc_o) noexcept {
    const __m256i sub2 = _mm256_sub_epi8(sc32, _mm256_set1_epi8(2));
    const __m256i cap = _mm256_set1_epi8(static_cast<char>(252));
    const __m512i ev = _mm512_cvtepu16_epi32(_mm256_and_si256(sc32, byte_lo_mask));
    const __m512i od = _mm512_cvtepu16_epi32(_mm256_srli_epi16(sc32, 8));
    if (_mm256_cmpgt_epu8_mask(sub2, cap) == 0u) {
        const __m512i one = _mm512_set1_epi32(1);
        sc_e = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(ev, one), 23));
        sc_o = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(od, one), 23));
        return;
    }
    sc_e = decode_e8m0_half_avx512(ev);
    sc_o = decode_e8m0_half_avx512(od);
}

inline uint32_t eval_sqrelu_group32_avx512(const float* raw, float act_clamp,
                                           float* act_out) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const bool has_clamp = act_clamp > 0.0f;
    const __m512 vclamp = _mm512_set1_ps(act_clamp);
    const __m512 vinv_clamp = _mm512_set1_ps(has_clamp ? (1.0f / act_clamp) : 1.0f);
    uint32_t nz_mask = 0u;
    for (int c = 0; c < k_mxfp4_qk; c += 16) {
        const __m512 g = _mm512_loadu_ps(raw + c);
        const __m512 x = round_bf16_avx512(g);
        if (_mm512_cmp_ps_mask(x, zero, _CMP_NLE_UQ) == 0u) continue;
        const __m512 t =
            has_clamp ? _mm512_mul_ps(vclamp, tanh_avx512(_mm512_mul_ps(x, vinv_clamp))) : x;
        const __m512 r = _mm512_max_ps(zero, t);
        const __m512 sq = _mm512_mul_ps(r, r);
        const __mmask16 gt_zero = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
        const __mmask16 is_nan = _mm512_cmp_ps_mask(g, g, _CMP_UNORD_Q);
        __m512 res = _mm512_maskz_mov_ps(gt_zero, sq);
        res = _mm512_mask_mov_ps(res, is_nan, g);
        const __m512 act = round_bf16_avx512(res);
        _mm512_storeu_ps(act_out + c, act);
        const uint32_t nz16 = static_cast<uint32_t>(_mm512_cmp_ps_mask(act, zero, _CMP_NEQ_UQ));
        nz_mask |= (nz16 << static_cast<unsigned>(c));
    }
    return nz_mask;
}

inline void prefetch_col_lines_512(const uint8_t* ptr, int bytes) noexcept {
    for (int off = 0; off < bytes; off += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(ptr + off), _MM_HINT_T0);
    }
}

void accumulate_group_w2_col_avx512(const uint8_t* w2_e, int hidden, int g, int nt,
                                    const float (&act_g)[k_spill_tile_nt][k_mxfp4_qk],
                                    const uint32_t (&nz_mask_t)[k_spill_tile_nt],
                                    uint32_t nz_mask_union, const FusedColG32Scratch& scratch,
                                    bool (&out_init)[k_spill_tile_nt]) noexcept {
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    const uint8_t* const grp_base = w2_e + static_cast<std::size_t>(g) * group_bytes;
    const uint8_t* const grp_scales = grp_base;
    const uint8_t* const grp_cols = grp_base + hidden;

    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i nib_mask = _mm_set1_epi8(0x0F);
    const __m256i byte_lo_mask = _mm256_set1_epi16(0x00FF);

    if (nt == 1) {
        const uint8_t* col_ptrs[k_mxfp4_qk];
        float act_vals[k_mxfp4_qk];
        const int n_k = gather_col_g32_active_cols(grp_cols, half_d, act_g[0], nz_mask_union,
                                                   col_ptrs, act_vals);

        float* const oe = scratch.out_even;
        float* const oo = scratch.out_odd;
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut);
        const __m256i mask256 = _mm256_set1_epi8(0x0F);
        const bool first_group = !out_init[0];
        for (int j = 0; j < half_d; j += 32) {
            const __m256i raw0 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_ptrs[0] + j));
            const __m256i lo0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw0, mask256));
            const __m256i hi0 =
                _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask256));
            const __m512 va0 = _mm512_set1_ps(act_vals[0]);
            __m512 acc_e0 =
                _mm512_mul_ps(va0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo0))));
            __m512 acc_o0 =
                _mm512_mul_ps(va0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi0))));
            __m512 acc_e1 = _mm512_mul_ps(
                va0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo0, 1))));
            __m512 acc_o1 = _mm512_mul_ps(
                va0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi0, 1))));

            for (int ki = 1; ki < n_k; ++ki) {
                const __m256i raw =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_ptrs[ki] + j));
                const __m256i lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask256));
                const __m256i hi = _mm256_shuffle_epi8(
                    lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask256));
                const __m512 va = _mm512_set1_ps(act_vals[ki]);
                acc_e0 = _mm512_fmadd_ps(
                    va, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo))),
                    acc_e0);
                acc_o0 = _mm512_fmadd_ps(
                    va, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi))),
                    acc_o0);
                acc_e1 = _mm512_fmadd_ps(
                    va, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo, 1))),
                    acc_e1);
                acc_o1 = _mm512_fmadd_ps(
                    va, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi, 1))),
                    acc_o1);
            }

            const __m256i sc32_a =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(grp_scales + 2 * j));
            const __m256i sc32_b =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(grp_scales + 2 * j + 32));
            __m512 sc_e0;
            __m512 sc_o0;
            __m512 sc_e1;
            __m512 sc_o1;
            decode_e8m0_pair_avx512(sc32_a, byte_lo_mask, sc_e0, sc_o0);
            decode_e8m0_pair_avx512(sc32_b, byte_lo_mask, sc_e1, sc_o1);

            if (first_group) {
                _mm512_store_ps(oe + j, _mm512_mul_ps(acc_e0, sc_e0));
                _mm512_store_ps(oe + j + 16, _mm512_mul_ps(acc_e1, sc_e1));
                _mm512_store_ps(oo + j, _mm512_mul_ps(acc_o0, sc_o0));
                _mm512_store_ps(oo + j + 16, _mm512_mul_ps(acc_o1, sc_o1));
            } else {
                _mm512_store_ps(oe + j, _mm512_fmadd_ps(acc_e0, sc_e0, _mm512_load_ps(oe + j)));
                _mm512_store_ps(oe + j + 16,
                                _mm512_fmadd_ps(acc_e1, sc_e1, _mm512_load_ps(oe + j + 16)));
                _mm512_store_ps(oo + j, _mm512_fmadd_ps(acc_o0, sc_o0, _mm512_load_ps(oo + j)));
                _mm512_store_ps(oo + j + 16,
                                _mm512_fmadd_ps(acc_o1, sc_o1, _mm512_load_ps(oo + j + 16)));
            }
        }
        out_init[0] = true;
        return;
    }

    bool grp_init[k_spill_tile_nt]{};
    uint32_t mask = nz_mask_union;
    while (mask != 0u) {
        const int k = std::countr_zero(mask);
        mask &= (mask - 1u);
        const uint8_t* const col_k = grp_cols + static_cast<std::size_t>(k) * half_d;
        if (mask != 0u) {
            const int next_k = std::countr_zero(mask);
            prefetch_col_lines_512(grp_cols + static_cast<std::size_t>(next_k) * half_d, half_d);
        } else {
            prefetch_col_lines_512(grp_scales, hidden);
        }
        int active_ts[k_spill_tile_nt];
        const int n_active = gather_active_tokens(nz_mask_t, nt, k, active_ts);
        for (int j = 0; j < half_d; j += 16) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_k + j));
            const __m128i lo_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, nib_mask));
            const __m128i hi_s8 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask));
            const __m512 w_even = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_s8));
            const __m512 w_odd = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_s8));
            for (int ai = 0; ai < n_active; ++ai) {
                const int t = active_ts[ai];
                const __m512 va = _mm512_set1_ps(act_g[t][k]);
                const std::size_t t_off = static_cast<std::size_t>(t) * half_d + j;
                float* const ge = scratch.grp_even + t_off;
                float* const go = scratch.grp_odd + t_off;
                if (!grp_init[t]) {
                    _mm512_store_ps(ge, _mm512_mul_ps(va, w_even));
                    _mm512_store_ps(go, _mm512_mul_ps(va, w_odd));
                } else {
                    _mm512_store_ps(ge, _mm512_fmadd_ps(va, w_even, _mm512_load_ps(ge)));
                    _mm512_store_ps(go, _mm512_fmadd_ps(va, w_odd, _mm512_load_ps(go)));
                }
            }
        }
        for (int ai = 0; ai < n_active; ++ai) grp_init[active_ts[ai]] = true;
    }

    int scale_ts[k_spill_tile_nt];
    const int n_scale = gather_flagged_tokens(grp_init, nt, scale_ts);
    for (int j = 0; j < half_d; j += 16) {
        const __m256i sc32 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(grp_scales + 2 * j));
        __m512 sc_e;
        __m512 sc_o;
        decode_e8m0_pair_avx512(sc32, byte_lo_mask, sc_e, sc_o);
        for (int si = 0; si < n_scale; ++si) {
            const int t = scale_ts[si];
            const std::size_t t_off = static_cast<std::size_t>(t) * half_d + j;
            const float* const ge = scratch.grp_even + t_off;
            const float* const go = scratch.grp_odd + t_off;
            float* const oe = scratch.out_even + t_off;
            float* const oo = scratch.out_odd + t_off;
            if (!out_init[t]) {
                _mm512_store_ps(oe, _mm512_mul_ps(_mm512_load_ps(ge), sc_e));
                _mm512_store_ps(oo, _mm512_mul_ps(_mm512_load_ps(go), sc_o));
            } else {
                _mm512_store_ps(oe, _mm512_fmadd_ps(_mm512_load_ps(ge), sc_e, _mm512_load_ps(oe)));
                _mm512_store_ps(oo, _mm512_fmadd_ps(_mm512_load_ps(go), sc_o, _mm512_load_ps(oo)));
            }
        }
    }
    for (int si = 0; si < n_scale; ++si) out_init[scale_ts[si]] = true;
}

void finalize_interleave_avx512(int hidden, int nt, const FusedColG32Scratch& scratch,
                                const bool (&out_init)[k_spill_tile_nt], float* out_f32,
                                int out_stride) noexcept {
    const int half_d = hidden / 2;
    const __m512i idx_lo =
        _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi =
        _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    for (int t = 0; t < nt; ++t) {
        float* const dst = out_f32 + static_cast<std::size_t>(t) * out_stride;
        if (!out_init[t]) {
            std::memset(dst, 0, static_cast<std::size_t>(hidden) * sizeof(float));
            continue;
        }
        const float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
        const float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
        for (int j = 0; j < half_d; j += 16) {
            const __m512 ev = _mm512_load_ps(oe + j);
            const __m512 od = _mm512_load_ps(oo + j);
            _mm512_storeu_ps(dst + 2 * j, _mm512_permutex2var_ps(ev, idx_lo, od));
            _mm512_storeu_ps(dst + 2 * j + 16, _mm512_permutex2var_ps(ev, idx_hi, od));
        }
    }
}

template <class MatvecFn>
void fused_sqrelu_mxfp4_col_g32_avx512_impl(const uint8_t* w2_e, int hidden, int g_begin,
                                            int g_end, float act_clamp, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride, MatvecFn&& matvec_fn) noexcept {
    alignas(64) float raw_g[k_spill_tile_nt][k_mxfp4_qk];
    alignas(64) float act_g[k_spill_tile_nt][k_mxfp4_qk];
    bool out_init[k_spill_tile_nt]{};

    for (int g = g_begin; g < g_end; ++g) {
        matvec_fn(g * k_mxfp4_qk, (g + 1) * k_mxfp4_qk, &raw_g[0][0]);
        uint32_t nz_mask_t[k_spill_tile_nt]{};
        uint32_t nz_mask_union = 0u;
        for (int t = 0; t < nt; ++t) {
            nz_mask_t[t] = eval_sqrelu_group32_avx512(raw_g[t], act_clamp, act_g[t]);
            nz_mask_union |= nz_mask_t[t];
        }
        if (nz_mask_union == 0u) continue;
        accumulate_group_w2_col_avx512(w2_e, hidden, g, nt, act_g, nz_mask_t, nz_mask_union,
                                       scratch, out_init);
    }
    finalize_interleave_avx512(hidden, nt, scratch, out_init, out_f32, out_stride);
}

}  // namespace

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    if (nt == 1) {
        matvec_avx512_f32_nt1(w_base, row_begin, row_end, nblocks, row_bytes, x_f32, y_out);
        return;
    }
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);

    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        if (sub_nt == 1) {
            matvec_avx512_f32_nt1(w_base, row_begin, row_end, nblocks, row_bytes,
                                  x_f32 + static_cast<std::size_t>(t0) * cols,
                                  y_out + static_cast<std::size_t>(t0) * y_stride);
            continue;
        }
        int r = row_begin;
        for (; r + 1 < row_end; r += 2) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            __m512 acc0[k_spill_tile_nt];
            __m512 acc1[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) {
                acc0[dt] = _mm512_setzero_ps();
                acc1[dt] = _mm512_setzero_ps();
            }
            for (int b = 0; b < nblocks; ++b) {
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const uint8_t* blk1 = w1 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_half_lut[blk0[0]]);
                const __m512 sc1 = _mm512_set1_ps(k_e8m0_half_lut[blk1[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
                const __m512 w0_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask)))),
                    sc0);
                const __m512 w0_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask)))),
                    sc0);
                const __m512 w1_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask)))),
                    sc1);
                const __m512 w1_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask)))),
                    sc1);
                const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xp = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    const __m512 x_lo = _mm512_loadu_ps(xp);
                    const __m512 x_hi = _mm512_loadu_ps(xp + 16);
                    acc0[dt] = _mm512_fmadd_ps(w0_lo, x_lo, acc0[dt]);
                    acc0[dt] = _mm512_fmadd_ps(w0_hi, x_hi, acc0[dt]);
                    acc1[dt] = _mm512_fmadd_ps(w1_lo, x_lo, acc1[dt]);
                    acc1[dt] = _mm512_fmadd_ps(w1_hi, x_hi, acc1[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr + 1] =
                    _mm512_reduce_add_ps(acc1[dt]);
            }
        }
        for (; r < row_end; ++r) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            __m512 acc0[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) acc0[dt] = _mm512_setzero_ps();
            for (int b = 0; b < nblocks; ++b) {
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_half_lut[blk0[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m512 w0_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask)))),
                    sc0);
                const __m512 w0_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask)))),
                    sc0);
                const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xp = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    acc0[dt] = _mm512_fmadd_ps(w0_lo, _mm512_loadu_ps(xp), acc0[dt]);
                    acc0[dt] = _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xp + 16), acc0[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
            }
        }
    }
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_avx512_bf16_impl(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_avx512_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_avx512_f32(w1_e, r0, r1, hidden, x_f32, nt, dst, k_mxfp4_qk);
        });
}

void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_avx512_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_avx512_bf16_impl(w1_e, r0, r1, hidden, x_bf16, nt, dst, k_mxfp4_qk);
        });
}

}  // namespace seppia::kernels::cpu::moe

#endif
