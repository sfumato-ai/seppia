#include "models/common/spill/quant_avx2_int.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::models::detail::quant {
namespace {

inline float hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline __m256 decode_e4m3_8_avx2(__m128i raw8) noexcept {
    const __m256i b = _mm256_cvtepu8_epi32(raw8);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x80)), 24);
    const __m256i mag = _mm256_and_si256(b, _mm256_set1_epi32(0x7F));
    const __m256i norm =
        _mm256_add_epi32(_mm256_slli_epi32(mag, 20), _mm256_set1_epi32(0x3C000000));
    const __m256 sub_f = _mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), mag);
    const __m256i is_nan = _mm256_cmpeq_epi32(mag, _mm256_set1_epi32(0x7F));
    __m256i u = _mm256_blendv_epi8(norm, _mm256_castps_si256(sub_f), is_sub);
    u = _mm256_blendv_epi8(u, _mm256_set1_epi32(0x7FC00000), is_nan);
    return _mm256_castsi256_ps(_mm256_or_si256(sign, u));
}

inline void fwht128_inplace_avx2(float* v) noexcept {
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    __m256 r[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(v + i * 8);
        x = _mm256_add_ps(_mm256_permute_ps(x, 0xB1), _mm256_xor_ps(x, s1));
        x = _mm256_add_ps(_mm256_permute_ps(x, 0x4E), _mm256_xor_ps(x, s2));
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x01), _mm256_xor_ps(x, s4));
        r[i] = x;
    }
    for (int step = 1; step < 16; step <<= 1) {
        for (int i = 0; i < 16; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const __m256 a = r[i + j];
                const __m256 b = r[i + j + step];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + step] = _mm256_sub_ps(a, b);
            }
        }
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + i * 8, r[i]);
}

inline void decode_mcg8_avx2(const uint32_t (&st)[8], float (&out)[8]) noexcept {
    const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st));
    const __m256i prod =
        _mm256_mullo_epi32(sv, _mm256_set1_epi32(static_cast<int>(weights::k_exl3_mcg_mult)));
    const __m256i x = _mm256_xor_si256(
        _mm256_and_si256(prod, _mm256_set1_epi32(static_cast<int>(0x8FFF8FFFu))),
        _mm256_set1_epi32(0x3B603B60));
    const __m256i lo32 = _mm256_and_si256(x, _mm256_set1_epi32(0xFFFF));
    const __m256i hi32 = _mm256_srli_epi32(x, 16);
    const __m256i packed = _mm256_packus_epi32(lo32, hi32);
    const __m256i perm = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256 f_lo = _mm256_cvtph_ps(_mm256_castsi256_si128(perm));
    const __m256 f_hi = _mm256_cvtph_ps(_mm256_extracti128_si256(perm, 1));
    const __m256 sum = _mm256_add_ps(f_lo, f_hi);
    const __m256 rounded = _mm256_cvtph_ps(_mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    _mm256_storeu_ps(out, rounded);
}

struct Bf16Avx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* w_u16 = reinterpret_cast<const uint16_t*>(args.w_data);
        const uint16_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = w_u16 + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        __m256 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm256_setzero_ps();
        }
        int c = 0;
        for (; c + 8 <= args.cols; c += 8) {
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c + 128), _MM_HINT_T0);
            }
            __m256 xv[NT];
            for (int dt = 0; dt < NT; ++dt) {
                xv[dt] = _mm256_loadu_ps(
                    args.act.f32 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c));
                const __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm256_fmadd_ps(wv, xv[dt], vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = hsum_ps(vacc[dr][dt]);
        }
        for (; c < args.cols; ++c) {
            for (int dr = 0; dr < NR; ++dr) {
                const float wv = bf16_to_f32(wp[dr][c]);
                for (int dt = 0; dt < NT; ++dt) {
                    const float xv =
                        args.act.f32[static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c];
                    acc[dr][dt] += wv * xv;
                }
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Fp8Avx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const uint8_t* wp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            wp[dr] = args.w_data + static_cast<std::size_t>(r0 + dr) * args.cols;
        }
        __m256 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm256_setzero_ps();
        }
        int c = 0;
        for (; c + 8 <= args.cols; c += 8) {
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m256 xv[NT];
            for (int dt = 0; dt < NT; ++dt) {
                xv[dt] = _mm256_loadu_ps(
                    args.act.f32 + static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp[dr] + c));
                const __m256 wv = decode_e4m3_8_avx2(raw8);
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm256_fmadd_ps(wv, xv[dt], vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = hsum_ps(vacc[dr][dt]);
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

struct Fp8BlockAvx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int col_blocks = args.cols >> 7;
        const uint8_t* wp[NR];
        const float* sp[NR];
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            wp[dr] = args.w_data + static_cast<std::size_t>(r) * args.cols;
            sp[dr] = scales + static_cast<std::size_t>(r >> 7) * col_blocks;
        }
        __m256 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm256_setzero_ps();
        }
        for (int cb = 0; cb < col_blocks; ++cb) {
            const int c0 = cb << 7;
            __m256 bacc[NR][NT];
            for (int dr = 0; dr < NR; ++dr) {
                for (int dt = 0; dt < NT; ++dt) bacc[dr][dt] = _mm256_setzero_ps();
            }
            for (int k = 0; k < 128; k += 16) {
                for (int dr = 0; dr < NR; ++dr) {
                    _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c0 + k + k_prefetch_bytes),
                                 _MM_HINT_T0);
                }
                __m256 x0[NT], x1[NT];
                for (int dt = 0; dt < NT; ++dt) {
                    const float* xp = args.act.f32 +
                                      static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems +
                                      c0 + k;
                    x0[dt] = _mm256_loadu_ps(xp);
                    x1[dt] = _mm256_loadu_ps(xp + 8);
                }
                for (int dr = 0; dr < NR; ++dr) {
                    const __m128i raw =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0 + k));
                    const __m256 w0 = decode_e4m3_8_avx2(raw);
                    const __m256 w1 = decode_e4m3_8_avx2(_mm_srli_si128(raw, 8));
                    for (int dt = 0; dt < NT; ++dt) {
                        bacc[dr][dt] = _mm256_fmadd_ps(w0, x0[dt], bacc[dr][dt]);
                        bacc[dr][dt] = _mm256_fmadd_ps(w1, x1[dt], bacc[dr][dt]);
                    }
                }
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m256 sc = _mm256_set1_ps(sp[dr][cb]);
                for (int dt = 0; dt < NT; ++dt) {
                    vacc[dr][dt] = _mm256_fmadd_ps(bacc[dr][dt], sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = hsum_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <bool kBlock32>
struct Mxfp8Avx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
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
        __m256 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm256_setzero_ps();
        }
        for (int b = 0; b < nblocks; ++b) {
            const int c0 = b << 5;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + c0 + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m256 x0[NT], x1[NT], x2[NT], x3[NT];
            for (int dt = 0; dt < NT; ++dt) {
                const float* xp = args.act.f32 +
                                  static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c0;
                x0[dt] = _mm256_loadu_ps(xp);
                x1[dt] = _mm256_loadu_ps(xp + 8);
                x2[dt] = _mm256_loadu_ps(xp + 16);
                x3[dt] = _mm256_loadu_ps(xp + 24);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m256 sc = _mm256_set1_ps(k_e8m0_lut[sp[dr][b]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0));
                const __m128i raw1 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp[dr] + c0 + 16));
                const __m256 w0 = decode_e4m3_8_avx2(raw0);
                const __m256 w1 = decode_e4m3_8_avx2(_mm_srli_si128(raw0, 8));
                const __m256 w2 = decode_e4m3_8_avx2(raw1);
                const __m256 w3 = decode_e4m3_8_avx2(_mm_srli_si128(raw1, 8));
                for (int dt = 0; dt < NT; ++dt) {
                    __m256 p0 = _mm256_fmadd_ps(w1, x1[dt], _mm256_mul_ps(w0, x0[dt]));
                    __m256 p1 = _mm256_fmadd_ps(w3, x3[dt], _mm256_mul_ps(w2, x2[dt]));
                    vacc[dr][dt] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = hsum_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Nvfp4Avx2Kernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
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
        __m256 vacc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) vacc[dr][dt] = _mm256_setzero_ps();
        }
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * 8u;
            const int c0 = b << 4;
            for (int dr = 0; dr < NR; ++dr) {
                _mm_prefetch(reinterpret_cast<const char*>(wp[dr] + boff + k_prefetch_bytes),
                             _MM_HINT_T0);
            }
            __m256 x0[NT], x1[NT];
            for (int dt = 0; dt < NT; ++dt) {
                const float* xp = args.act.f32 +
                                  static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c0;
                x0[dt] = _mm256_loadu_ps(xp);
                x1[dt] = _mm256_loadu_ps(xp + 8);
            }
            for (int dr = 0; dr < NR; ++dr) {
                const __m128i raw8 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wp[dr] + boff));
                const __m128i lo_n = _mm_and_si128(raw8, mask);
                const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask);
                const __m128i interleaved = _mm_unpacklo_epi8(lo_n, hi_n);
                const __m128i s8 = _mm_shuffle_epi8(lut, interleaved);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
                const __m256 sc = _mm256_set1_ps(0.5f * k_e4m3_f32_lut[sp[dr][b]]);
                for (int dt = 0; dt < NT; ++dt) {
                    const __m256 prod = _mm256_fmadd_ps(w1, x1[dt], _mm256_mul_ps(w0, x0[dt]));
                    vacc[dr][dt] = _mm256_fmadd_ps(prod, sc, vacc[dr][dt]);
                }
            }
        }
        float acc[NR][NT];
        for (int dr = 0; dr < NR; ++dr) {
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] = hsum_ps(vacc[dr][dt]);
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <int K>
void matvec_exl3_avx2_k(const QuantMatvecArgs& args) noexcept {
    constexpr int k_tw = 8 * K;
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(args.w_data);
    const int kt = args.cols >> 4;
    const std::size_t nb_stride = static_cast<std::size_t>(kt) * 8u * k_tw;
    const int strip_begin = args.row_begin >> 7;
    const int strip_end = args.row_end >> 7;
    const __m256 vscale = _mm256_set1_ps(k_exl3_had_scale * args.factor);

    for (int t0 = 0; t0 < args.nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, args.nt - t0);
        for (int nb = strip_begin; nb < strip_end; ++nb) {
            alignas(32) float y_had[k_spill_tile_nt][128]{};
            const uint32_t* strip_ptr = w_u32 + static_cast<std::size_t>(nb) * nb_stride;
            for (int k = 0; k < kt; ++k) {
                const int k0 = k << 4;
                for (int wn = 0; wn < 8; ++wn) {
                    const uint32_t* tile =
                        strip_ptr + (static_cast<std::size_t>(k) * 8u + wn) * k_tw;
                    _mm_prefetch(reinterpret_cast<const char*>(tile + k_tw), _MM_HINT_T0);
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t st[8];
                        exl3_extract_lane_states<K>(tile, lane, st);
                        alignas(32) float wv[8];
                        decode_mcg8_avx2(st, wv);
                        const int n_lo = wn * 16 + (lane >> 2);
                        const int n_hi = n_lo + 8;
                        const int k_lo = k0 + 2 * (lane & 3);
                        const int k_hi = k_lo + 8;
                        for (int dt = 0; dt < sub_nt; ++dt) {
                            const float* xp =
                                args.act.f32 +
                                static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems;
                            y_had[dt][n_lo] += wv[0] * xp[k_lo] + wv[1] * xp[k_lo + 1] +
                                               wv[2] * xp[k_hi] + wv[3] * xp[k_hi + 1];
                            y_had[dt][n_hi] += wv[4] * xp[k_lo] + wv[5] * xp[k_lo + 1] +
                                               wv[6] * xp[k_hi] + wv[7] * xp[k_hi + 1];
                        }
                    }
                }
            }
            const int row0 = nb << 7;
            const int lr0 = row0 - args.row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                fwht128_inplace_avx2(y_had[dt]);
                float* dst = args.y_out + static_cast<std::size_t>(t0 + dt) * args.y_stride + lr0;
                for (int i = 0; i < 128; i += 8) {
                    const __m256 yv = _mm256_load_ps(y_had[dt] + i);
                    const __m256 sv = args.w_svh != nullptr
                                          ? _mm256_cvtph_ps(_mm_loadu_si128(
                                                reinterpret_cast<const __m128i*>(args.w_svh + row0 + i)))
                                          : _mm256_set1_ps(1.0f);
                    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(yv, sv), vscale));
                }
            }
        }
    }
}

inline bool has_nonfinite_8(__m256 v) noexcept {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i u = _mm256_castps_si256(v);
    const __m256i is_nf = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
    return _mm256_movemask_epi8(is_nf) != 0;
}

inline float hmax_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

inline __m128i quantize_16_avx2(__m256 v0, __m256 v1, __m256 vinv_d) noexcept {
    const __m256 lo = _mm256_set1_ps(-127.0f);
    const __m256 hi = _mm256_set1_ps(127.0f);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(v0, vinv_d))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(v1, vinv_d))));
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    return _mm_packs_epi16(p0, p1);
}

}  // namespace

void quantize_row_q8_0_avx2(const float* src, int cols, BlockQ8_0* dst) noexcept {
    const int full_blocks = cols / 32;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < full_blocks; ++b) {
        const float* x = src + static_cast<std::size_t>(b) * 32u;
        const __m256 v0 = _mm256_loadu_ps(x);
        const __m256 v1 = _mm256_loadu_ps(x + 8);
        const __m256 v2 = _mm256_loadu_ps(x + 16);
        const __m256 v3 = _mm256_loadu_ps(x + 24);
        BlockQ8_0& out = dst[b];
        if (has_nonfinite_8(v0) || has_nonfinite_8(v1) || has_nonfinite_8(v2) ||
            has_nonfinite_8(v3)) {
            out.d = 0.0f;
            out.bsum = 0;
            out.pad = 0;
            std::memset(out.qs, 0, sizeof(out.qs));
            continue;
        }
        const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        constexpr float k_min_amax = 1e-30f;
        const float amax = hmax_ps(_mm256_max_ps(m01, m23));
        const bool valid = std::isfinite(amax) && amax >= k_min_amax;
        const float d = valid ? (amax / 127.0f) : 0.0f;
        const float inv_d = valid ? (127.0f / amax) : 0.0f;
        if (inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            out.bsum = 0;
            out.pad = 0;
            std::memset(out.qs, 0, sizeof(out.qs));
            continue;
        }
        const __m256 vinv = _mm256_set1_ps(inv_d);
        const __m128i q0 = quantize_16_avx2(v0, v1, vinv);
        const __m128i q1 = quantize_16_avx2(v2, v3, vinv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs), q0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs + 16), q1);
        out.d = d;
        out.bsum = static_cast<int16_t>(avx2_int::hsum_epi8_16(q0) + avx2_int::hsum_epi8_16(q1));
        out.pad = 0;
    }
    const int rem = cols - full_blocks * 32;
    if (rem > 0) {
        quantize_row_q8_0_scalar(src + static_cast<std::size_t>(full_blocks) * 32u, rem,
                                 dst + full_blocks);
    }
}

void quantize_row_q8_k_avx2(const float* src, int cols, BlockQ8_K* dst) noexcept {
    const int nblocks = cols / 256;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < nblocks; ++b) {
        const float* x = src + static_cast<std::size_t>(b) * 256u;
        BlockQ8_K& out = dst[b];
        __m256 vmax = _mm256_setzero_ps();
        bool nonfinite = false;
        for (int i = 0; i < 256; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            if (has_nonfinite_8(v)) {
                nonfinite = true;
                break;
            }
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, abs_mask));
        }
        constexpr float k_min_amax = 1e-30f;
        const float amax = nonfinite ? 0.0f : hmax_ps(vmax);
        const bool valid = !nonfinite && std::isfinite(amax) && amax >= k_min_amax;
        const float d = valid ? (amax / 127.0f) : 0.0f;
        const float inv_d = valid ? (127.0f / amax) : 0.0f;
        if (nonfinite || inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            std::memset(out.qs, 0, sizeof(out.qs));
            std::memset(out.bsums, 0, sizeof(out.bsums));
            continue;
        }
        const __m256 vinv = _mm256_set1_ps(inv_d);
        for (int g = 0; g < 16; ++g) {
            const __m256 v0 = _mm256_loadu_ps(x + g * 16);
            const __m256 v1 = _mm256_loadu_ps(x + g * 16 + 8);
            const __m128i q = quantize_16_avx2(v0, v1, vinv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs + g * 16), q);
            out.bsums[g] = static_cast<int16_t>(avx2_int::hsum_epi8_16(q));
        }
        out.d = d;
    }
}

void fwht128_row_avx2(const float* src, const uint16_t* suh, int cols, float* dst) noexcept {
    const __m256 vscale = _mm256_set1_ps(k_exl3_had_scale);
    for (int c0 = 0; c0 < cols; c0 += 128) {
        float* out = dst + c0;
        if (suh != nullptr) {
            for (int j = 0; j < 128; j += 8) {
                const __m256 xv = _mm256_loadu_ps(src + c0 + j);
                const __m256 sv =
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh + c0 + j)));
                _mm256_storeu_ps(out + j, _mm256_mul_ps(xv, sv));
            }
        } else {
            std::memcpy(out, src + c0, 128u * sizeof(float));
        }
        fwht128_inplace_avx2(out);
        for (int j = 0; j < 128; j += 8) {
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(out + j), vscale));
        }
    }
}

void matvec_avx2(const QuantMatvecArgs& args) noexcept {
    if (avx2_int::dispatch_int_matvec<avx2_int::IntDotIsa::avx2>(args)) return;
    using F = weights::QuantFormat;
    switch (args.format) {
        case F::bf16:          run_matvec_rows<4>(args, Bf16Avx2Kernel{}); return;
        case F::fp8:           run_matvec_rows<4>(args, Fp8Avx2Kernel{}); return;
        case F::fp8_block:     run_matvec_rows<4>(args, Fp8BlockAvx2Kernel{}); return;
        case F::mxfp8:         run_matvec_rows<4>(args, Mxfp8Avx2Kernel<false>{}); return;
        case F::mxfp8_block32: run_matvec_rows<4>(args, Mxfp8Avx2Kernel<true>{}); return;
        case F::nvfp4:         run_matvec_rows<4>(args, Nvfp4Avx2Kernel{}); return;
        case F::exl3:
            if (args.exl3_bits == 2u) matvec_exl3_avx2_k<2>(args);
            else if (args.exl3_bits == 3u) matvec_exl3_avx2_k<3>(args);
            else if (args.exl3_bits == 4u) matvec_exl3_avx2_k<4>(args);
            return;
        case F::q4_0:
        case F::q4_1:
        case F::q5_0:
        case F::q5_1:
        case F::q8_0:
        case F::iq4_nl:
        case F::q2_0:
        case F::q2_k:
        case F::q3_k:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_xs:
        case F::iq3_s:
        case F::iq3_xxs:
        case F::iq2_s:
        case F::iq2_xs:
        case F::iq2_xxs:
        case F::iq1_s:
        case F::iq1_m:
        case F::int8:
        case F::mxfp4:
        case F::f32:
        case F::f16:
        case F::fp8_e5m2:
        case F::mxfp6_e3m2:
        case F::mxfp6_e2m3:
        case F::int4:
        case F::aqlm:
        case F::tq1_0:
        case F::tq2_0:
        case F::q8_1:
        case F::q8_k:
            return;
    }
}

}  // namespace seppia::models::detail::quant

#endif
