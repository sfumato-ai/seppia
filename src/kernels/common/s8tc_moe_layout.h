#pragma once

#include "kernels/common/expert_types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef __CUDACC__
#define SEPPIA_S8TC_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_S8TC_HD inline
#endif

namespace seppia::kernels {

inline constexpr int k_moe_s8tc_tile_rows = 16;
inline constexpr int k_moe_s8tc_tile_cols = 256;
inline constexpr int k_moe_s8tc_max_cols = 4096;
inline constexpr std::size_t k_moe_s8tc_block_iq4_xs_bytes = 136;
inline constexpr std::size_t k_moe_s8tc_block_q4_k_bytes = 144;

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

SEPPIA_S8TC_HD S8tcU32x2 moe_s8tc_ql_sub(const S8tcU32x4 (&ql)[4][32], int sub, int lane) noexcept {
    const S8tcU32x4 v = ql[sub >> 1][lane];
    return (sub & 1) ? S8tcU32x2{v.z, v.w} : S8tcU32x2{v.x, v.y};
}

SEPPIA_S8TC_HD constexpr bool supports_moe_s8tc(ExpertFormat fmt, int rows, int cols) noexcept {
    return (fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k) &&
           rows > 0 && cols > 0 && cols <= k_moe_s8tc_max_cols &&
           (rows % k_moe_s8tc_tile_rows) == 0 && (cols % k_moe_s8tc_tile_cols) == 0;
}

SEPPIA_S8TC_HD constexpr bool supports_moe_s8tc_gate_up(ExpertFormat fmt, GateUpLayout gate_up,
                                                        int inter, int hidden) noexcept {
    if (inter <= 0) return false;
    if (gate_up == GateUpLayout::split && (inter % k_moe_s8tc_tile_rows) != 0) return false;
    return supports_moe_s8tc(fmt, 2 * inter, hidden);
}

SEPPIA_S8TC_HD constexpr std::size_t moe_s8tc_block_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return k_moe_s8tc_block_iq4_xs_bytes;
    if (fmt == ExpertFormat::q4_k) return k_moe_s8tc_block_q4_k_bytes;
    return 0;
}

SEPPIA_S8TC_HD constexpr std::size_t moe_s8tc_tile_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return sizeof(MoeS8tcTileIQ4_XS);
    if (fmt == ExpertFormat::q4_k) return sizeof(MoeS8tcTileQ4_K);
    return 0;
}

template <ExpertFormat k_fmt>
using MoeS8tcTile =
    std::conditional_t<k_fmt == ExpertFormat::iq4_xs, MoeS8tcTileIQ4_XS, MoeS8tcTileQ4_K>;

template <class Fn>
inline void dispatch_moe_s8tc_fmt(ExpertFormat fmt, Fn&& fn) {
    if (fmt == ExpertFormat::iq4_xs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{});
    } else {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
    }
}

SEPPIA_S8TC_HD uint32_t s8tc_load_u32(const void* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

template <ExpertFormat k_fmt>
SEPPIA_S8TC_HD S8tcU32x2 s8tc_pack_ql(const uint8_t* blk_row0, const uint8_t* blk_row1, int sub,
                                      int gth) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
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

template <ExpertFormat k_fmt>
SEPPIA_S8TC_HD auto s8tc_pack_hdr(const uint8_t* blk_row) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        return S8tcU32x2{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u)};
    } else {
        return S8tcU32x4{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u),
                         s8tc_load_u32(blk_row + 8u), s8tc_load_u32(blk_row + 12u)};
    }
}

}  // namespace seppia::kernels

#undef SEPPIA_S8TC_HD
