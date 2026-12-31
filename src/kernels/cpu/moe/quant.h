#pragma once

#include "core/convert.h"
#include "seppia/weights.h"
#include "weights/iq_grids.h"
#include "weights/quant_blocks.h"
#include "weights/tile_layout.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#include <immintrin.h>
#elif defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace seppia::kernels::cpu::moe {

inline constexpr int k_spill_tile_nt = 8;
inline constexpr std::size_t k_mxfp4_block_bytes = 17;
inline constexpr int k_mxfp4_qk = 32;
inline constexpr int k_max_fused_parts = 4;

enum class UpActMode : uint8_t {
    nongated_sqrelu_tanh = 0,
    gated_interleaved = 1,
    gated_interleaved_softcap = 2,
    gated_split = 3,
    gated_split_softcap = 4,
};

constexpr UpActMode resolve_up_act_mode(weights::GateUpLayout layout,
                                        const weights::MoeShape& shape) noexcept {
    if (layout == weights::GateUpLayout::nongated) return UpActMode::nongated_sqrelu_tanh;
    if (layout == weights::GateUpLayout::split) {
        return shape.softcap_act ? UpActMode::gated_split_softcap : UpActMode::gated_split;
    }
    return shape.softcap_act ? UpActMode::gated_interleaved_softcap : UpActMode::gated_interleaved;
}

float eval_up_act_host(UpActMode mode, float gate, float up, float swiglu_limit, float act_clamp,
                       bool is_exl3 = false) noexcept;

struct FusedColG32Scratch {
    float* out_even = nullptr;
    float* out_odd = nullptr;
    float* grp_even = nullptr;
    float* grp_odd = nullptr;
};
static_assert(std::is_trivially_copyable_v<FusedColG32Scratch>);

constexpr std::array<float, 256> make_e8m0_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t b = std::min(static_cast<uint32_t>(i), uint32_t{0xFCu});
        const uint32_t u = (i == 0xFF) ? 0u
                         : (b == 0u)   ? 0x00400000u
                                       : (b << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

constexpr std::array<float, 256> make_e8m0_half_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t b = std::min(static_cast<uint32_t>(i), uint32_t{0xFCu});
        const uint32_t u = (i == 0xFF) ? 0u
                         : (b < 2u)    ? (0x00200000u << b)
                                       : ((b - 1u) << 23);
        lut[static_cast<std::size_t>(i)] = std::bit_cast<float>(u);
    }
    return lut;
}

inline constexpr std::array<float, 256> k_e8m0_lut = make_e8m0_lut();
inline constexpr std::array<float, 256> k_e8m0_half_lut = make_e8m0_half_lut();

alignas(16) inline constexpr int8_t k_mxfp4_s8_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct BlockQ8_0 {
    float d = 0.0f;
    int16_t bsum = 0;
    int16_t pad = 0;
    int8_t qs[32]{};
};
static_assert(sizeof(BlockQ8_0) == 40);
static_assert(std::is_trivially_copyable_v<BlockQ8_0>);

struct BlockQ8_K {
    float d = 0.0f;
    int8_t qs[256]{};
    int16_t bsums[16]{};
};
static_assert(sizeof(BlockQ8_K) == 292);
static_assert(std::is_trivially_copyable_v<BlockQ8_K>);

struct ActivationView {
    weights::ActMode kind = weights::ActMode::f32;
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    const BlockQ8_0* q8_0 = nullptr;
    const BlockQ8_K* q8_k = nullptr;
    int row_stride_elems = 0;
};
static_assert(std::is_trivially_copyable_v<ActivationView>);

struct QuantMatvecArgs {
    weights::QuantFormat format = weights::QuantFormat::q4_0;
    const uint8_t* w_data = nullptr;
    const void* w_scale = nullptr;
    const uint16_t* w_svh = nullptr;
    float factor = 1.0f;
    int row_begin = 0;
    int row_end = 0;
    int total_rows = 0;
    int cols = 0;
    uint8_t exl3_bits = 0;
    ActivationView act{};
    int nt = 1;
    float* y_out = nullptr;
    int y_stride = 0;
};
static_assert(std::is_trivially_copyable_v<QuantMatvecArgs>);

constexpr std::array<float, 256> make_e4m3_f32_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        lut[static_cast<std::size_t>(i)] = fp8_e4m3_to_f32(static_cast<uint8_t>(i));
    }
    return lut;
}

inline constexpr std::array<float, 256> k_e4m3_f32_lut = make_e4m3_f32_lut();
inline constexpr float k_exl3_had_scale = 0.08838834764831845f;
inline constexpr std::size_t k_prefetch_bytes = 256;

namespace {

constexpr weights::ActMode act_kind_for(weights::QuantFormat fmt, bool prefer_bf16 = false) noexcept {
    const uint32_t caps = weights::format_spec(fmt).caps;
    if (weights::has_cap(caps, weights::QuantCap::cpu_vnni_q8_0)) return weights::ActMode::q8_0;
    if (weights::has_cap(caps, weights::QuantCap::cpu_vnni_q8_k)) return weights::ActMode::q8_k;
    if (fmt == weights::QuantFormat::exl3) return weights::ActMode::exl3_had128;
    if (fmt == weights::QuantFormat::bf16 || fmt == weights::QuantFormat::mxfp4) {
        return prefer_bf16 ? weights::ActMode::a16 : weights::ActMode::f32;
    }
    return weights::ActMode::f32;
}

constexpr bool is_int_vnni_format(weights::QuantFormat fmt) noexcept {
    const weights::ActMode kind = act_kind_for(fmt, false);
    return kind == weights::ActMode::q8_0 || kind == weights::ActMode::q8_k;
}

inline int gather_col_g32_active_cols(const uint8_t* grp_cols, int half_d,
                                      const float (&act_row)[k_mxfp4_qk], uint32_t mask,
                                      const uint8_t* (&col_ptrs)[k_mxfp4_qk],
                                      float (&act_vals)[k_mxfp4_qk]) noexcept {
    int count = 0;
    while (mask != 0u) {
        const int k = std::countr_zero(mask);
        mask &= (mask - 1u);
        col_ptrs[count] = grp_cols + static_cast<std::size_t>(k) * half_d;
        act_vals[count] = act_row[k];
        ++count;
    }
    return count;
}

inline int gather_active_tokens(const uint32_t (&nz_mask_t)[k_spill_tile_nt], int nt, int k,
                                int (&active_ts)[k_spill_tile_nt]) noexcept {
    int count = 0;
    const uint32_t k_bit = uint32_t{1} << static_cast<unsigned>(k);
    for (int t = 0; t < nt; ++t) {
        if ((nz_mask_t[t] & k_bit) != 0u) active_ts[count++] = t;
    }
    return count;
}

inline int gather_flagged_tokens(const bool (&flags)[k_spill_tile_nt], int nt,
                                 int (&out_ts)[k_spill_tile_nt]) noexcept {
    int count = 0;
    for (int t = 0; t < nt; ++t) {
        if (flags[t]) out_ts[count++] = t;
    }
    return count;
}

inline void prefetch_t0(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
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
                prefetch_t0(wp[dr] + boff + k_prefetch_bytes);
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
                prefetch_t0(wp[dr] + boff + k_prefetch_bytes);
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

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

using weights::decode_k4_scale_min;
using weights::q3_k_scale_at;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
inline float hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}
#endif

constexpr uint32_t fshr_u32(uint32_t lo, uint32_t hi, unsigned shift) noexcept {
    const unsigned s = shift & 31u;
    return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
}

template <int K>
inline void exl3_extract_lane_states(const uint32_t* tile, int lane, uint32_t (&st)[8]) noexcept {
    static_assert(K == 2 || K == 3 || K == 4);
    if constexpr (K == 2) {
        const int p = lane >> 1;
        const uint32_t cur = tile[p];
        const uint32_t prev = tile[(p + 15) & 15];
        const uint32_t comb = (lane & 1) ? cur : fshr_u32(cur, prev, 16u);
        st[0] = (comb >> 14) & 0xFFFFu;
        st[1] = (comb >> 12) & 0xFFFFu;
        st[2] = (comb >> 10) & 0xFFFFu;
        st[3] = (comb >> 8) & 0xFFFFu;
        st[4] = (comb >> 6) & 0xFFFFu;
        st[5] = (comb >> 4) & 0xFFFFu;
        st[6] = (comb >> 2) & 0xFFFFu;
        st[7] = comb & 0xFFFFu;
    } else if constexpr (K == 3) {
        const int wb = 3 * (lane >> 2);
        const int r = lane & 3;
        const int wp = (wb == 0) ? 23 : (wb - 1);
        const uint32_t w_cur = tile[wb + (r < 3 ? r : 2)];
        const uint32_t w_prev = tile[r == 0 ? wp : (wb + (r < 3 ? (r - 1) : 1))];
        uint32_t v_lo = w_cur;
        uint32_t v_hi = w_prev;
        if (r == 0) {
            v_lo = fshr_u32(w_cur, w_prev, 8u);
            v_hi = w_prev >> 8;
        } else if (r == 1) {
            v_lo = fshr_u32(w_cur, w_prev, 16u);
            v_hi = w_prev >> 16;
        } else if (r == 2) {
            v_lo = fshr_u32(w_cur, w_prev, 24u);
            v_hi = w_prev >> 24;
        }
        st[0] = fshr_u32(v_lo, v_hi, 21u) & 0xFFFFu;
        st[1] = fshr_u32(v_lo, v_hi, 18u) & 0xFFFFu;
        st[2] = (v_lo >> 15) & 0xFFFFu;
        st[3] = (v_lo >> 12) & 0xFFFFu;
        st[4] = (v_lo >> 9) & 0xFFFFu;
        st[5] = (v_lo >> 6) & 0xFFFFu;
        st[6] = (v_lo >> 3) & 0xFFFFu;
        st[7] = v_lo & 0xFFFFu;
    } else {
        const uint32_t a = tile[(lane + 31) & 31];
        const uint32_t b = tile[lane];
        const uint32_t s = fshr_u32(b, a, 20u);
        st[0] = (s >> 8) & 0xFFFFu;
        st[1] = (s >> 4) & 0xFFFFu;
        st[2] = s & 0xFFFFu;
        st[3] = b >> 16;
        st[4] = (b >> 12) & 0xFFFFu;
        st[5] = (b >> 8) & 0xFFFFu;
        st[6] = (b >> 4) & 0xFFFFu;
        st[7] = b & 0xFFFFu;
    }
}

inline float exl3_decode_mcg_state(uint32_t s) noexcept {
    const uint32_t x = ((s * weights::k_exl3_mcg_mult) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = f16_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = f16_to_f32(static_cast<uint16_t>(x >> 16));
    return f16_to_f32(f32_to_f16(lo + hi));
}

template <int kSubNt, class RowKernel>
inline void run_matvec_rows_tile(const QuantMatvecArgs& args, int t0,
                                 const RowKernel& kernel) noexcept {
    int r = args.row_begin;
    if constexpr (kSubNt == 1) {
        for (; r + 3 < args.row_end; r += 4) kernel.template operator()<4, 1>(r, t0, args);
        for (; r + 1 < args.row_end; r += 2) kernel.template operator()<2, 1>(r, t0, args);
        for (; r < args.row_end; ++r) kernel.template operator()<1, 1>(r, t0, args);
    } else {
        for (; r + 1 < args.row_end; r += 2) kernel.template operator()<2, kSubNt>(r, t0, args);
        for (; r < args.row_end; ++r) kernel.template operator()<1, kSubNt>(r, t0, args);
    }
}

template <int kMaxSubNt, class RowKernel>
inline void run_matvec_rows(const QuantMatvecArgs& args, const RowKernel& kernel) noexcept {
    static_assert(kMaxSubNt == 4 || kMaxSubNt == 8);
    if (args.row_begin >= args.row_end || args.nt <= 0) return;
    for (int t0 = 0; t0 < args.nt; t0 += kMaxSubNt) {
        const int sub_nt = std::min(kMaxSubNt, args.nt - t0);
        switch (sub_nt) {
            case 1: run_matvec_rows_tile<1>(args, t0, kernel); break;
            case 2: run_matvec_rows_tile<2>(args, t0, kernel); break;
            case 3: run_matvec_rows_tile<3>(args, t0, kernel); break;
            case 4: run_matvec_rows_tile<4>(args, t0, kernel); break;
            default:
                if constexpr (kMaxSubNt == 8) {
                    switch (sub_nt) {
                        case 5: run_matvec_rows_tile<5>(args, t0, kernel); break;
                        case 6: run_matvec_rows_tile<6>(args, t0, kernel); break;
                        case 7: run_matvec_rows_tile<7>(args, t0, kernel); break;
                        default: run_matvec_rows_tile<8>(args, t0, kernel); break;
                    }
                }
                break;
        }
    }
}

}  // namespace

void quantize_row_q8_0_scalar(const float* src, int cols, BlockQ8_0* dst) noexcept;
void quantize_row_q8_k_scalar(const float* src, int cols, BlockQ8_K* dst) noexcept;
void fwht128_row_scalar(const float* src, const uint16_t* suh, int cols, float* dst) noexcept;
void matvec_scalar(const QuantMatvecArgs& args) noexcept;

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;
void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept;
void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept;
void eval_up_act_row_avx2(UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept;
void eval_up_act_row_scalar(UpActMode mode, const float* gate, const float* up, int count,
                            float swiglu_limit, float act_clamp, float* dst,
                            bool is_exl3 = false) noexcept;

void fused_sqrelu_mxfp4_col_g32_scalar(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                       int g_begin, int g_end, float act_clamp,
                                       const uint16_t* x_bf16, int nt,
                                       const FusedColG32Scratch& scratch, float* out_f32,
                                       int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx2(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                     int g_begin, int g_end, float act_clamp,
                                     const float* x_f32, int nt,
                                     const FusedColG32Scratch& scratch, float* out_f32,
                                     int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept;
void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept;

#if defined(__x86_64__) || defined(_M_X64)
void quantize_row_q8_0_avx2(const float* src, int cols, BlockQ8_0* dst) noexcept;
void quantize_row_q8_k_avx2(const float* src, int cols, BlockQ8_K* dst) noexcept;
void fwht128_row_avx2(const float* src, const uint16_t* suh, int cols, float* dst) noexcept;
void matvec_avx2(const QuantMatvecArgs& args) noexcept;
void matvec_vnni(const QuantMatvecArgs& args) noexcept;

void quantize_row_q8_0_avx512(const float* src, int cols, BlockQ8_0* dst) noexcept;
void quantize_row_q8_k_avx512(const float* src, int cols, BlockQ8_K* dst) noexcept;
void fwht128_row_avx512(const float* src, const uint16_t* suh, int cols, float* dst) noexcept;
void matvec_avx512(const QuantMatvecArgs& args, bool use_bf16 = false) noexcept;
#endif

}  // namespace seppia::kernels::cpu::moe
