#pragma once

#include "core/math.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#ifdef __CUDACC__
#define SEPPIA_TILE_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_TILE_HD inline
#endif

namespace seppia::weights {

struct Q8WorkspaceView {
    void* data = nullptr;
    std::size_t bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Q8WorkspaceView>);

inline constexpr uint32_t k_exl3_mcg_mult = 0xCBAC1FEDu;
inline constexpr uint8_t k_exl3_flag_strips = 1u << 0;
inline constexpr uint8_t k_exl3_flag_shared_w13_suh = 1u << 1;
inline constexpr uint8_t k_exl3_flag_moe_strips = 1u << 2;
inline constexpr uint8_t k_exl3_flag_shared_gu_suh = 1u << 3;
static_assert((k_exl3_flag_strips & k_exl3_flag_shared_w13_suh) == 0u);
static_assert((k_exl3_flag_strips & k_exl3_flag_moe_strips) == 0u);
static_assert((k_exl3_flag_shared_w13_suh & k_exl3_flag_moe_strips) == 0u);
static_assert((k_exl3_flag_shared_gu_suh &
               (k_exl3_flag_strips | k_exl3_flag_shared_w13_suh | k_exl3_flag_moe_strips)) == 0u);

struct PrefillWaveSource {
    virtual ~PrefillWaveSource() = default;
    virtual Expert prepare_wave(int wave_idx, Stream stream) = 0;
    virtual void finish_wave(int wave_idx, Stream stream) = 0;
};

struct PrefillMissStage {
    Expert staged_experts{};
    const int32_t* slot_table_dev = nullptr;
    const int32_t* miss_slot_map_dev = nullptr;
    int wave_slots = 0;
    int wave_count = 1;
    PrefillWaveSource* waves = nullptr;
};
static_assert(std::is_trivially_copyable_v<PrefillMissStage>);

inline constexpr int k_s8tc_repack_chunk_rows = 16384;
inline constexpr int k_moe_s8tc_tile_rows = 16;
inline constexpr int k_moe_s8tc_tile_cols = 256;
inline constexpr int k_moe_s8tc_k_tile_cols = 8192;
inline constexpr std::size_t k_moe_s8tc_block_iq4_xs_bytes = 136;
inline constexpr std::size_t k_moe_s8tc_block_q4_k_bytes = 144;
inline constexpr std::size_t k_moe_s8tc_block_q2_k_bytes = 84;
inline constexpr std::size_t k_moe_s8tc_block_q3_k_bytes = 110;
inline constexpr int k_wgemm_q8_tn = 128;

inline constexpr int k_moe_max_decode_m = 8;
inline constexpr int k_moe_mxfp4_max_decode_m = 32;
inline constexpr int k_moe_mxfp4_max_slots = 320;
inline constexpr int k_moe_nvfp4_max_decode_m = 32;
inline constexpr int k_moe_nvfp4_max_slots = 256;
inline constexpr int k_moe_s8tc_max_decode_m = 64;
inline constexpr int k_moe_s8tc_max_slots = 512;
inline constexpr int k_exl3_moe_max_m = 16;
inline constexpr int k_exl3_moe_max_topk = 16;
inline constexpr int k_exl3_v2_wave_slots = 128;
inline constexpr int k_moe_tile_rows_decode = 16;

constexpr std::size_t swizzled_scale_128x4_bytes(int rows, int cols, int group_elems) noexcept {
    if (rows <= 0 || cols <= 0 || group_elems <= 0 || (cols % group_elems) != 0) return 0;
    const std::size_t rows_pad = (static_cast<std::size_t>(rows) + 127u) & ~std::size_t{127u};
    const std::size_t k_sf = static_cast<std::size_t>(cols / group_elems);
    const std::size_t k_sf_pad = (k_sf + 3u) & ~std::size_t{3u};
    return rows_pad * k_sf_pad;
}

constexpr std::size_t mxfp8_swizzled_scale_bytes(int rows, int cols) noexcept {
    return swizzled_scale_128x4_bytes(rows, cols, 32);
}

constexpr std::size_t nvfp4_swizzled_scale_bytes(int rows, int cols) noexcept {
    return swizzled_scale_128x4_bytes(rows, cols, 16);
}

constexpr bool s8tc_supports_format(QuantFormat fmt) noexcept {
    return format_spec(fmt).dense_s8tc_tile_bytes > 0;
}

constexpr std::size_t s8tc_tile_bytes(QuantFormat fmt) noexcept {
    return format_spec(fmt).dense_s8tc_tile_bytes;
}

constexpr std::size_t s8tc_matrix_bytes(QuantFormat fmt, int rows, int cols) noexcept {
    const FormatSpec spec = format_spec(fmt);
    if (spec.dense_s8tc_tile_bytes == 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0 ||
        (cols % spec.qk) != 0) {
        return 0;
    }
    const std::size_t row_tiles = (static_cast<std::size_t>(rows) + 15u) / 16u;
    const std::size_t col_tiles = static_cast<std::size_t>(cols / 32);
    if (row_tiles >
        ((std::numeric_limits<std::size_t>::max)() / spec.dense_s8tc_tile_bytes) / col_tiles) {
        return 0;
    }
    return row_tiles * col_tiles * spec.dense_s8tc_tile_bytes;
}

constexpr std::size_t q4_0_s8tc_chunk_scratch_bytes(
    int rows, int cols, int chunk_rows = k_s8tc_repack_chunk_rows) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    const int eff_chunk = (chunk_rows >= 16 ? (chunk_rows & ~15) : 16);
    const int n = rows < eff_chunk ? rows : eff_chunk;
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(cols / 32) * 18u;
}

struct alignas(8) S8tcU32x2 {
    uint32_t x;
    uint32_t y;
};
static_assert(sizeof(S8tcU32x2) == 8 && alignof(S8tcU32x2) == 8);
static_assert(std::is_trivially_copyable_v<S8tcU32x2>);

struct alignas(16) S8tcU32x4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};
static_assert(sizeof(S8tcU32x4) == 16 && alignof(S8tcU32x4) == 16);
static_assert(std::is_trivially_copyable_v<S8tcU32x4>);

// MMA m16n8k32 operand-A lane-coalesced 16x256 super-tile: lane = gid*4 + gth,
// ql[g][lane] packs sub-blocks (2*g, 2*g+1) as {sub0_row0, sub0_row1, sub1_row0, sub1_row1}
// for 16-byte coalesced LDG.E.128 (512 B/warp per load).
struct alignas(16) MoeS8tcTileIQ4_XS {
    S8tcU32x4 ql[4][32];
    S8tcU32x2 hdr[16];
};
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * k_moe_s8tc_block_iq4_xs_bytes);
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 2176u);
static_assert(alignof(MoeS8tcTileIQ4_XS) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ4_XS>);

struct alignas(16) MoeS8tcTileQ4_K {
    S8tcU32x4 ql[4][32];
    S8tcU32x4 hdr[16];
};
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * k_moe_s8tc_block_q4_k_bytes);
static_assert(sizeof(MoeS8tcTileQ4_K) == 2304u);
static_assert(alignof(MoeS8tcTileQ4_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ4_K>);

struct alignas(16) MoeS8tcTileQ2_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 sc[16];
    uint32_t dm[16];
};
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * k_moe_s8tc_block_q2_k_bytes);
static_assert(sizeof(MoeS8tcTileQ2_K) == 1344u);
static_assert(alignof(MoeS8tcTileQ2_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ2_K>);

struct alignas(16) MoeS8tcTileQ3_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 hm[32];
    uint32_t sc[16][3];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * k_moe_s8tc_block_q3_k_bytes);
static_assert(sizeof(MoeS8tcTileQ3_K) == 1760u);
static_assert(alignof(MoeS8tcTileQ3_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ3_K>);

SEPPIA_TILE_HD S8tcU32x2 moe_s8tc_ql_sub(const S8tcU32x4 (&ql)[4][32], int sub, int lane) noexcept {
    const S8tcU32x4 v = ql[sub >> 1][lane];
    return (sub & 1) ? S8tcU32x2{v.z, v.w} : S8tcU32x2{v.x, v.y};
}

SEPPIA_TILE_HD constexpr bool supports_moe_s8tc(QuantFormat fmt, int rows, int cols) noexcept {
    const FormatSpec spec = format_spec(fmt);
    return spec.moe_s8tc_tile_bytes != 0 && rows > 0 && cols > 0 &&
           (rows % k_moe_s8tc_tile_rows) == 0 && (cols % k_moe_s8tc_tile_cols) == 0;
}

SEPPIA_TILE_HD constexpr bool supports_moe_s8tc_gate_up(QuantFormat fmt, GateUpLayout gate_up,
                                                        int inter, int hidden) noexcept {
    if (inter <= 0) return false;
    if (gate_up == GateUpLayout::nongated) return supports_moe_s8tc(fmt, inter, hidden);
    if (gate_up == GateUpLayout::split && (inter % k_moe_s8tc_tile_rows) != 0) return false;
    return supports_moe_s8tc(fmt, 2 * inter, hidden);
}

SEPPIA_TILE_HD constexpr std::size_t moe_s8tc_block_bytes(QuantFormat fmt) noexcept {
    const FormatSpec spec = format_spec(fmt);
    return spec.moe_s8tc_tile_bytes != 0 ? spec.block_bytes : 0;
}

SEPPIA_TILE_HD constexpr std::size_t moe_s8tc_tile_bytes(QuantFormat fmt) noexcept {
    return format_spec(fmt).moe_s8tc_tile_bytes;
}

template <QuantFormat k_fmt>
struct MoeS8tcTileTrait;
template <>
struct MoeS8tcTileTrait<QuantFormat::iq4_xs> {
    using Type = MoeS8tcTileIQ4_XS;
};
template <>
struct MoeS8tcTileTrait<QuantFormat::q4_k> {
    using Type = MoeS8tcTileQ4_K;
};
template <>
struct MoeS8tcTileTrait<QuantFormat::q2_k> {
    using Type = MoeS8tcTileQ2_K;
};
template <>
struct MoeS8tcTileTrait<QuantFormat::q3_k> {
    using Type = MoeS8tcTileQ3_K;
};

template <QuantFormat k_fmt>
using MoeS8tcTile = typename MoeS8tcTileTrait<k_fmt>::Type;

template <class Fn>
inline void dispatch_moe_s8tc_fmt(QuantFormat fmt, Fn&& fn) {
    if (fmt == QuantFormat::iq4_xs) {
        fn(std::integral_constant<QuantFormat, QuantFormat::iq4_xs>{});
    } else if (fmt == QuantFormat::q4_k) {
        fn(std::integral_constant<QuantFormat, QuantFormat::q4_k>{});
    } else if (fmt == QuantFormat::q2_k) {
        fn(std::integral_constant<QuantFormat, QuantFormat::q2_k>{});
    } else {
        fn(std::integral_constant<QuantFormat, QuantFormat::q3_k>{});
    }
}

SEPPIA_TILE_HD uint16_t s8tc_load_u16(const void* ptr) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

SEPPIA_TILE_HD uint32_t s8tc_load_u32(const void* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

template <QuantFormat k_fmt>
SEPPIA_TILE_HD S8tcU32x2 s8tc_pack_ql(const uint8_t* blk_row0, const uint8_t* blk_row1, int sub,
                                      int gth) noexcept {
    static_assert(k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k);
    if constexpr (k_fmt == QuantFormat::iq4_xs) {
        const std::size_t off =
            8u + static_cast<std::size_t>(sub) * 16u + static_cast<std::size_t>(gth) * 4u;
        return S8tcU32x2{s8tc_load_u32(blk_row0 + off), s8tc_load_u32(blk_row1 + off)};
    } else {
        const int grp = sub >> 1;
        const int shift = (sub & 1) * 4;
        const std::size_t off_lo =
            16u + static_cast<std::size_t>(grp) * 32u + static_cast<std::size_t>(gth) * 4u;
        const std::size_t off_hi = off_lo + 16u;
        const uint32_t a0 = (s8tc_load_u32(blk_row0 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a2 = (s8tc_load_u32(blk_row0 + off_hi) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a1 = (s8tc_load_u32(blk_row1 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a3 = (s8tc_load_u32(blk_row1 + off_hi) >> shift) & 0x0F0F0F0Fu;
        return S8tcU32x2{a0 | (a2 << 4), a1 | (a3 << 4)};
    }
}

template <QuantFormat k_fmt>
SEPPIA_TILE_HD auto s8tc_pack_hdr(const uint8_t* blk_row) noexcept {
    static_assert(k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k);
    if constexpr (k_fmt == QuantFormat::iq4_xs) {
        return S8tcU32x2{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u)};
    } else {
        return S8tcU32x4{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u),
                         s8tc_load_u32(blk_row + 8u), s8tc_load_u32(blk_row + 12u)};
    }
}

template <QuantFormat k_fmt>
SEPPIA_TILE_HD void s8tc_repack_lane(const uint8_t* strip_src, std::size_t row_bytes,
                                     std::size_t sb_off, int lane,
                                     MoeS8tcTile<k_fmt>* tile) noexcept {
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* b0 = strip_src + static_cast<std::size_t>(gid) * row_bytes + sb_off;
    const uint8_t* b1 = strip_src + static_cast<std::size_t>(gid + 8) * row_bytes + sb_off;
    if constexpr (k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k) {
        for (int g = 0; g < 4; ++g) {
            const S8tcU32x2 q0 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
            const S8tcU32x2 q1 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
            tile->ql[g][lane] = S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->hdr[lane] = s8tc_pack_hdr<k_fmt>(bh);
        }
    } else if constexpr (k_fmt == QuantFormat::q2_k) {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo =
                16u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane] = S8tcU32x4{s8tc_load_u32(bh), s8tc_load_u32(bh + 4u),
                                       s8tc_load_u32(bh + 8u), s8tc_load_u32(bh + 12u)};
            tile->dm[lane] = s8tc_load_u32(bh + 80u);
        }
    } else {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo =
                32u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        const std::size_t hlo = static_cast<std::size_t>(gth) * 4u;
        const std::size_t hhi = hlo + 16u;
        tile->hm[lane] = S8tcU32x4{s8tc_load_u32(b0 + hlo), s8tc_load_u32(b1 + hlo),
                                   s8tc_load_u32(b0 + hhi), s8tc_load_u32(b1 + hhi)};
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane][0] = s8tc_load_u32(bh + 96u);
            tile->sc[lane][1] = s8tc_load_u32(bh + 100u);
            tile->sc[lane][2] = s8tc_load_u32(bh + 104u);
            tile->d[lane] = s8tc_load_u16(bh + 108u);
        }
    }
}

constexpr int wgemm_q8_k_align(QuantFormat fmt) noexcept {
    return format_spec(fmt).wgemm_q8_k_align;
}

constexpr bool wgemm_q8_supported_shape(QuantFormat fmt, GateUpLayout layout, bool is_up, int m,
                                        int n, int k, bool is_swiglu = true) noexcept {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (is_up && ((layout == GateUpLayout::nongated) == is_swiglu)) return false;
    const int k_align = wgemm_q8_k_align(fmt);
    if (k_align == 0) return false;
    return (k % k_align) == 0 && (n % k_wgemm_q8_tn) == 0;
}

constexpr bool supports_s8tc_decode_shape(QuantFormat w13_fmt, QuantFormat w2_fmt,
                                          GateUpLayout gate_up, int m, int hidden, int inter,
                                          int experts, int top_k, bool is_swiglu = true) noexcept {
    if (m <= 1 || m > 64) return false;
    if ((gate_up == GateUpLayout::nongated) == is_swiglu) return false;
    if (hidden <= 0 || inter <= 0 || experts <= 0 || top_k <= 0) return false;
    if (m * top_k > 512 || (inter % 32) != 0) return false;
    return supports_moe_s8tc_gate_up(w13_fmt, gate_up, inter, hidden) &&
           supports_moe_s8tc(w2_fmt, hidden, inter);
}

inline bool is_split_q8_0_weight(const Dense& w) noexcept {
    return w.format == QuantFormat::q8_0 && w.layout == DenseLayout::row_major &&
           w.scales != nullptr && w.row_map == nullptr && w.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u;
}

inline bool supports_q8_tc_gemm_shape(const Dense& w, const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8) return false;
    if (w.format != QuantFormat::q8_0 || w.layout != DenseLayout::row_major) return false;
    if (w.row_map != nullptr || w.zeros != nullptr || w.group_elems != 0 || w.data == nullptr) {
        return false;
    }
    if (w.rows < 64 || w.cols < 256 || (w.cols % 64) != 0) return false;
    if (w.scales != nullptr) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
    } else if ((reinterpret_cast<std::uintptr_t>(w.data) & 3u) != 0u) {
        return false;
    }
    return true;
}

constexpr int moe_down_tiles(int hidden) noexcept {
    return hidden > 0 ? math::ceil_div(hidden, k_moe_tile_rows_decode) : 0;
}

constexpr bool is_supported_exl3_moe_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4;
}

constexpr bool supports_nvfp4_bf16tc_decode_shape(const Expert& expert,
                                                  const MoeShape& shape) noexcept {
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act) ||
        shape.act == Activation::swiglu7) {
        return false;
    }
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.experts <= 0 || shape.top_k <= 0) {
        return false;
    }
    if ((shape.hidden % 32) != 0 || (shape.inter % 32) != 0) return false;
    return expert.w13_format == QuantFormat::nvfp4 && expert.w2_format == QuantFormat::nvfp4;
}

constexpr bool supports_mxfp4_decode_shape(const Expert& expert, const MoeShape& shape) noexcept {
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act) ||
        shape.act == Activation::swiglu7) {
        return false;
    }
    if (expert.w13_format != QuantFormat::mxfp4 || expert.w2_format != QuantFormat::mxfp4) {
        return false;
    }
    if (expert.w13_layout != ExpertLayout::row_major) return false;
    if (expert.w2_layout == ExpertLayout::mxfp4_col_g32) {
        if ((shape.hidden % 64) != 0) return false;
    } else if (expert.w2_layout != ExpertLayout::row_major) {
        return false;
    }
    return shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0 &&
           (shape.hidden % 32) == 0 && (shape.inter % 32) == 0;
}

constexpr bool supports_exl3_v2_decode_shape(const Expert& expert, const MoeShape& shape) noexcept {
    if (shape.swiglu_limit > 0.0f) return false;
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act) ||
        shape.act == Activation::swiglu7) {
        return false;
    }
    if (expert.w13_format != QuantFormat::exl3 || expert.w2_format != QuantFormat::exl3) {
        return false;
    }
    if (!is_supported_exl3_moe_bits(expert.exl3_w13_bits) ||
        !is_supported_exl3_moe_bits(expert.exl3_w2_bits)) {
        return false;
    }
    if (expert.exl3_codebook != static_cast<uint8_t>(Exl3Codebook::mcg)) return false;
    constexpr uint8_t k_req = k_exl3_flag_moe_strips;
    if ((expert.exl3_flags & k_req) != k_req) return false;
    if ((expert.exl3_flags & k_exl3_flag_shared_gu_suh) != 0u) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || (shape.hidden % 128) != 0 ||
        (shape.inter % 128) != 0) {
        return false;
    }
    if (shape.top_k < 1 || shape.top_k > k_exl3_v2_wave_slots) return false;
    return shape.experts >= 1;
}

struct MoeSplitFillCaps {
    bool fused_s8tc = false;
    bool aux_ready = false;
    bool pdl = false;
};

constexpr bool can_split_moe_fill(int rows, int live_slots, int experts, int plane_count,
                                  MoeSplitFillCaps caps) noexcept {
    return rows > 1 && rows <= k_moe_max_decode_m && live_slots < experts && plane_count == 2 &&
           caps.fused_s8tc && caps.aux_ready && !caps.pdl;
}

constexpr int clamp_decode_rows(int max_rows, int max_slots, int top_k) noexcept {
    const int by_slots = max_slots / top_k;
    const int lim = by_slots < max_rows ? by_slots : max_rows;
    return lim > 1 ? lim : 1;
}

struct MoeDecodeCaps {
    bool has_conv = false;
    bool has_tree_mask = false;
    bool has_lora_up = false;
    bool has_lora_down = false;
};

constexpr int moe_decode_chunk_limit(const Expert& experts, const MoeShape& shape,
                                     MoeDecodeCaps caps = {}) noexcept {
    if (caps.has_conv || caps.has_tree_mask || shape.hidden <= 0 || shape.inter <= 0 ||
        shape.experts <= 0 || shape.top_k <= 0) {
        return k_moe_max_decode_m;
    }
    if (!caps.has_lora_down && experts.w13_layout == ExpertLayout::s8tc_16x256 &&
        experts.w2_layout == ExpertLayout::s8tc_16x256 &&
        supports_s8tc_decode_shape(experts.w13_format, experts.w2_format, experts.gate_up, 2,
                                   shape.hidden, shape.inter, shape.experts, shape.top_k,
                                   shape.act == Activation::swiglu)) {
        return clamp_decode_rows(k_moe_s8tc_max_decode_m, k_moe_s8tc_max_slots, shape.top_k);
    }
    if (!caps.has_lora_down && supports_nvfp4_bf16tc_decode_shape(experts, shape)) {
        return clamp_decode_rows(k_moe_nvfp4_max_decode_m, k_moe_nvfp4_max_slots, shape.top_k);
    }
    if (!caps.has_lora_up && !caps.has_lora_down && supports_mxfp4_decode_shape(experts, shape)) {
        return clamp_decode_rows(k_moe_mxfp4_max_decode_m, k_moe_mxfp4_max_slots, shape.top_k);
    }
    if (!caps.has_lora_up && !caps.has_lora_down && supports_exl3_v2_decode_shape(experts, shape)) {
        return k_exl3_moe_max_m;
    }
    return k_moe_max_decode_m;
}

}  // namespace seppia::weights

#undef SEPPIA_TILE_HD
