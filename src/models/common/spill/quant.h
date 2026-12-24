#pragma once

#include "core/convert.h"
#include "kernels/common/iq_grids.h"
#include "models/common/spill/host.h"
#include "seppia/expert_types.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace seppia::models {

constexpr bool supports_cpu_miss_compute_format(weights::ExpertFormat fmt,
                                                weights::ExpertLayout layout) noexcept {
    switch (fmt) {
        case weights::ExpertFormat::mxfp4:
            return layout == weights::ExpertLayout::row_major ||
                   layout == weights::ExpertLayout::mxfp4_col_g32;
        case weights::ExpertFormat::nvfp4:
        case weights::ExpertFormat::mxfp8:
        case weights::ExpertFormat::bf16:
        case weights::ExpertFormat::fp8:
        case weights::ExpertFormat::fp8_block:
        case weights::ExpertFormat::int8:
        case weights::ExpertFormat::q4_0:
        case weights::ExpertFormat::q5_0:
        case weights::ExpertFormat::q8_0:
        case weights::ExpertFormat::q2_k:
        case weights::ExpertFormat::q3_k:
        case weights::ExpertFormat::q4_k:
        case weights::ExpertFormat::q5_k:
        case weights::ExpertFormat::q6_k:
        case weights::ExpertFormat::iq4_nl:
        case weights::ExpertFormat::iq4_xs:
        case weights::ExpertFormat::exl3:
        case weights::ExpertFormat::q4_1:
        case weights::ExpertFormat::q5_1:
        case weights::ExpertFormat::q2_0:
        case weights::ExpertFormat::iq1_s:
        case weights::ExpertFormat::iq1_m:
        case weights::ExpertFormat::iq2_xxs:
        case weights::ExpertFormat::iq2_xs:
        case weights::ExpertFormat::iq2_s:
        case weights::ExpertFormat::iq3_xxs:
        case weights::ExpertFormat::iq3_s:
        case weights::ExpertFormat::mxfp8_block32:
            return layout == weights::ExpertLayout::row_major;
    }
    return false;
}

constexpr bool supports_cpu_miss_compute_layer(weights::ExpertFormat w13_fmt,
                                               weights::ExpertLayout w13_layout,
                                               weights::ExpertFormat w2_fmt,
                                               weights::ExpertLayout w2_layout,
                                               weights::GateUpLayout gate_up, int hidden,
                                               int inter, uint8_t exl3_w13_bits = 0,
                                               uint8_t exl3_w2_bits = 0,
                                               uint8_t exl3_codebook = 0,
                                               uint8_t exl3_flags = 0) noexcept {
    if (hidden <= 0 || inter <= 0) return false;
    if (!supports_cpu_miss_compute_format(w13_fmt, w13_layout) ||
        !supports_cpu_miss_compute_format(w2_fmt, w2_layout)) {
        return false;
    }
    if (w13_layout == weights::ExpertLayout::mxfp4_col_g32) return false;
    if (w2_layout == weights::ExpertLayout::mxfp4_col_g32 &&
        ((hidden % 64) != 0 || (inter % 32) != 0)) {
        return false;
    }
    constexpr uint8_t k_exl3_req_flags =
        weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh;
    const auto check_matrix = [&](weights::ExpertFormat fmt, bool is_w13, int rows, int cols,
                                  uint8_t exl3_bits) noexcept -> bool {
        const weights::FormatSpec spec = weights::expert_spec(fmt);
        if (spec.qk <= 0 || spec.group_rows <= 0) return false;
        if ((cols % spec.qk) != 0 || (rows % spec.group_rows) != 0) return false;
        if (fmt == weights::ExpertFormat::fp8_block ||
            fmt == weights::ExpertFormat::mxfp8_block32) {
            if ((hidden % spec.group_rows) != 0 || (inter % spec.group_rows) != 0) return false;
            if (is_w13 && gate_up != weights::GateUpLayout::split) return false;
        }
        if (fmt == weights::ExpertFormat::exl3) {
            if ((hidden % 128) != 0 || (inter % 128) != 0) return false;
            if (exl3_bits != 2u && exl3_bits != 3u && exl3_bits != 4u) return false;
            if (exl3_codebook != static_cast<uint8_t>(weights::Exl3Codebook::mcg)) return false;
            if ((exl3_flags & k_exl3_req_flags) != k_exl3_req_flags) return false;
        }
        return true;
    };
    const int up_rows = kernels::w13_rows(gate_up, inter);
    return check_matrix(w13_fmt, true, up_rows, hidden, exl3_w13_bits) &&
           check_matrix(w2_fmt, false, hidden, inter, exl3_w2_bits);
}

namespace detail::quant {

enum class CpuActKind : uint8_t {
    f32 = 0,
    bf16 = 1,
    q8_0 = 2,
    q8_k = 3,
    exl3_had128 = 4,
};

constexpr CpuActKind act_kind_for(weights::ExpertFormat fmt, bool prefer_bf16 = false) noexcept {
    switch (fmt) {
        case weights::ExpertFormat::q4_0:
        case weights::ExpertFormat::q4_1:
        case weights::ExpertFormat::q5_0:
        case weights::ExpertFormat::q5_1:
        case weights::ExpertFormat::q8_0:
        case weights::ExpertFormat::iq4_nl:
        case weights::ExpertFormat::q2_0:
        case weights::ExpertFormat::int8:
            return CpuActKind::q8_0;
        case weights::ExpertFormat::q2_k:
        case weights::ExpertFormat::q3_k:
        case weights::ExpertFormat::q4_k:
        case weights::ExpertFormat::q5_k:
        case weights::ExpertFormat::q6_k:
        case weights::ExpertFormat::iq4_xs:
        case weights::ExpertFormat::iq3_s:
        case weights::ExpertFormat::iq3_xxs:
        case weights::ExpertFormat::iq2_s:
        case weights::ExpertFormat::iq2_xs:
        case weights::ExpertFormat::iq2_xxs:
        case weights::ExpertFormat::iq1_s:
        case weights::ExpertFormat::iq1_m:
            return CpuActKind::q8_k;
        case weights::ExpertFormat::bf16:
        case weights::ExpertFormat::mxfp4:
            return prefer_bf16 ? CpuActKind::bf16 : CpuActKind::f32;
        case weights::ExpertFormat::fp8:
        case weights::ExpertFormat::fp8_block:
        case weights::ExpertFormat::mxfp8:
        case weights::ExpertFormat::mxfp8_block32:
        case weights::ExpertFormat::nvfp4:
            return CpuActKind::f32;
        case weights::ExpertFormat::exl3:
            return CpuActKind::exl3_had128;
    }
    return CpuActKind::f32;
}

constexpr bool is_int_vnni_format(weights::ExpertFormat fmt) noexcept {
    const CpuActKind kind = act_kind_for(fmt, false);
    return kind == CpuActKind::q8_0 || kind == CpuActKind::q8_k;
}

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
    CpuActKind kind = CpuActKind::f32;
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    const BlockQ8_0* q8_0 = nullptr;
    const BlockQ8_K* q8_k = nullptr;
    int row_stride_elems = 0;
};
static_assert(std::is_trivially_copyable_v<ActivationView>);

struct QuantMatvecArgs {
    weights::ExpertFormat format = weights::ExpertFormat::q4_0;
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

inline void decode_k4_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        m = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

inline int q3_k_scale_at(const uint8_t* scales, int is) noexcept {
    const int us = is < 4  ? ((scales[is] & 0x0F) | (((scales[is + 8] >> 0) & 3) << 4))
                 : is < 8  ? ((scales[is] & 0x0F) | (((scales[is + 4] >> 2) & 3) << 4))
                 : is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4))
                           : ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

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
        for (; r + 3 < args.row_end; r += 4) kernel.template eval<4, 1>(r, t0, args);
        for (; r + 1 < args.row_end; r += 2) kernel.template eval<2, 1>(r, t0, args);
        for (; r < args.row_end; ++r) kernel.template eval<1, 1>(r, t0, args);
    } else {
        for (; r + 1 < args.row_end; r += 2) kernel.template eval<2, kSubNt>(r, t0, args);
        for (; r < args.row_end; ++r) kernel.template eval<1, kSubNt>(r, t0, args);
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

void quantize_row_q8_0_scalar(const float* src, int cols, BlockQ8_0* dst) noexcept;
void quantize_row_q8_k_scalar(const float* src, int cols, BlockQ8_K* dst) noexcept;
void fwht128_row_scalar(const float* src, const uint16_t* suh, int cols, float* dst) noexcept;
void matvec_scalar(const QuantMatvecArgs& args) noexcept;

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

}  // namespace detail::quant

}  // namespace seppia::models
