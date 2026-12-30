#pragma once

#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/seal_codec.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {

inline constexpr int k_gqa_nw = 8;
inline constexpr int k_gqa_nt = k_gqa_nw * 32;
inline constexpr int k_gqa_tile = 8;
inline constexpr int k_gqa_d = k_gqa_head_dim;
inline constexpr int k_gqa_ring_overlay_bit = 1 << 30;
inline constexpr int k_gqa_tc_dch = k_gqa_d / 8;
inline constexpr int k_gqa_halves = k_gqa_seal_halves;

constexpr bool gqa_valid_head_dim(int head_dim) noexcept {
    return head_dim == 128 || head_dim == 256;
}

template <class Fn>
inline void dispatch_gqa_head_dim(int head_dim, Fn&& fn) {
    if (head_dim == 128) {
        fn(std::integral_constant<int, 128>{});
        return;
    }
    if (head_dim == 256) {
        fn(std::integral_constant<int, 256>{});
        return;
    }
    SEPPIA_CHECK(false, "gqa: unsupported head_dim (expected 128 or 256)");
}

inline int64_t resolve_k_stride(kv::Format fmt, int kv_heads, int head_dim, int64_t s) noexcept {
    return s > 0 ? s : static_cast<int64_t>(gqa_k_bytes(fmt, k_kv_page_tokens, kv_heads, head_dim));
}

inline int64_t resolve_v_stride(kv::Format fmt, int kv_heads, int head_dim, int64_t s) noexcept {
    return s > 0 ? s : static_cast<int64_t>(gqa_v_bytes(fmt, k_kv_page_tokens, kv_heads, head_dim));
}

inline int64_t resolve_aux_stride(kv::Format fmt, int kv_heads, int head_dim, int64_t s) noexcept {
    return s > 0 ? s
                 : static_cast<int64_t>(gqa_aux_bytes(fmt, k_kv_page_tokens, kv_heads, head_dim));
}

template <bool Pdl = true, class T>
__device__ __forceinline__ T gqa_pdl_ldg(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Pdl) {
        if constexpr (std::is_same_v<T, int32_t>) {
            return pdl_load_gpu_relaxed_i32(ptr);
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            return pdl_load_gpu_relaxed_u32(ptr);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            return pdl_load_gpu_relaxed_u16(ptr);
        } else if constexpr (std::is_same_v<T, uint2>) {
            return pdl_load_gpu_relaxed_u2(ptr);
        } else {
            static_assert(std::is_same_v<T, uint4>);
            return pdl_load_gpu_relaxed_u4(ptr);
        }
    }
#endif
    return __ldg(ptr);
}

__device__ __forceinline__ int gqa_map_tok(const int32_t* __restrict__ bt, int max_pages,
                                           int tok) {
    if (bt == nullptr) return tok;
    const int lp = tok >> 4;
    const int pp = (lp >= 0 && lp < max_pages) ? gqa_pdl_ldg(bt + lp) : 0;
    return (pp << 4) | (tok & 15);
}

__device__ __forceinline__ int64_t gqa_map_tok64(const int32_t* __restrict__ bt, int max_pages,
                                                 int64_t tok) {
    if (bt == nullptr) return tok;
    const int lp = static_cast<int>(tok >> 4);
    const int pp = (lp >= 0 && lp < max_pages) ? gqa_pdl_ldg(bt + lp) : 0;
    return (static_cast<int64_t>(pp) << 4) | (tok & 15);
}

__device__ __forceinline__ int gqa_map_block(const int32_t* __restrict__ bt, int max_pages,
                                             int bi) {
    if (bt == nullptr) return bi;
    return (bi >= 0 && bi < max_pages) ? gqa_pdl_ldg(bt + bi) : 0;
}

template <bool HasResTable>
__device__ __forceinline__ int gqa_map_tok_res(const int32_t* __restrict__ bt, int max_pages,
                                               const int32_t* __restrict__ res_table,
                                               int res_table_pages, int tok) {
    if constexpr (!HasResTable) {
        (void)res_table;
        (void)res_table_pages;
        return gqa_map_tok(bt, max_pages, tok);
    } else {
        const int lp = tok >> 4;
        const int hpid = (bt != nullptr)
                             ? ((lp >= 0 && lp < max_pages) ? gqa_pdl_ldg(bt + lp) : -1)
                             : lp;
        if (hpid < 0 || hpid >= res_table_pages) return -1;
        const int vslot = pdl_load_res_table(res_table, hpid);
        if (vslot < 0) return -1;
        return (vslot << 4) | (tok & 15);
    }
}

template <bool HasResTable>
__device__ __forceinline__ int gqa_map_page_res(const int32_t* __restrict__ bt, int max_pages,
                                                const int32_t* __restrict__ res_table,
                                                int res_table_pages, int lp) {
    const int hpid = (lp >= 0 && lp < max_pages) ? gqa_pdl_ldg(bt + lp) : -1;
    if constexpr (!HasResTable) {
        (void)res_table;
        (void)res_table_pages;
        return hpid >= 0 ? hpid : 0;
    } else {
        if (hpid < 0 || hpid >= res_table_pages) return -1;
        return pdl_load_res_table(res_table, hpid);
    }
}

__device__ __forceinline__ void pdl_load_bf16x4(const uint16_t* p, float (&f)[4]) {
    const uint2 u = gqa_pdl_ldg(reinterpret_cast<const uint2*>(p));
    f[0] = bf16_lo_to_f32(u.x);
    f[1] = bf16_hi_to_f32(u.x);
    f[2] = bf16_lo_to_f32(u.y);
    f[3] = bf16_hi_to_f32(u.y);
}

enum class GqaKvKind : int { bf16 = 0, fp8 = 1, int8 = 2, seal = 3 };

template <GqaKvKind Kind, int BK = 0, int BV = 0>
struct GqaFmtTag {
    static constexpr GqaKvKind k_kind = Kind;
    static constexpr int k_bk = BK;
    static constexpr int k_bv = BV;
    static constexpr bool k_is_seal = (Kind == GqaKvKind::seal);
};

template <bool IsSeal, int HeadDim = k_gqa_head_dim>
struct GqaSmem {
    static constexpr int k_k_off = 0;
    static constexpr int k_v_off = k_k_off + k_gqa_tile * HeadDim * 4;
    static constexpr int k_scores_off = k_v_off + k_gqa_tile * HeadDim * 4;
    static constexpr int k_toks_off = k_scores_off + k_gqa_nw * k_gqa_tile * 4;
    static constexpr int k_lut_off = k_toks_off + k_gqa_tile * 4;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};
static_assert(GqaSmem<true, 256>::k_bytes <= 49152);
static_assert(GqaSmem<true, 128>::k_bytes <= 49152);

template <int B, bool Pdl = true>
__device__ __forceinline__ void decode_seal_half_lut(const char* __restrict__ blk_half, int slot,
                                                     const uint16_t* s_lut, int lane,
                                                     const float (&mu)[4], float (&out)[4]) {
    constexpr int k_nw_tok = 4 * B;
    const auto* const words = reinterpret_cast<const uint32_t*>(blk_half + slot * B * 16);
    // Warp-shuffle circular word broadcast avoids local-memory array indexing spills.
    const uint32_t w_lane = (lane < k_nw_tok) ? gqa_pdl_ldg<Pdl>(words + lane) : 0u;
    const int bit0 = B * 4 * lane;
    const int wi0 = bit0 >> 5;
    const int rel0 = bit0 & 31;
    const int wi1 = (wi0 + 1 < k_nw_tok) ? (wi0 + 1) : 0;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_lane, wi0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_lane, wi1);
    uint32_t s2 = 0u;
    if constexpr (B == 3) {
        const int wi2 = (wi1 + 1 < k_nw_tok) ? (wi1 + 1) : 0;
        s2 = __shfl_sync(0xFFFFFFFFu, w_lane, wi2);
    }

    const float a_sc = bf16_bits_to_f32(
        gqa_pdl_ldg<Pdl>(reinterpret_cast<const uint16_t*>(blk_half + B * 256) + slot));
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t w10 = extract_w10<B>(s0, s1, s2, rel0 + B * e);
        const uint16_t h16 = read_seal_lut(s_lut, w10);
        out[e] = fmaf(a_sc, __half2float(__ushort_as_half(h16)), mu[e]);
    }
}

template <int B, bool Pdl = true>
__device__ __forceinline__ void decode_seal_half_token(const char* __restrict__ blk_half,
                                                       const char* __restrict__ aux_half, int kv,
                                                       int slot, const uint16_t* s_lut, int lane,
                                                       float (&out)[4]) {
    float mu[4];
    decode_seal_half_aux(aux_half, kv, lane, mu);
    decode_seal_half_lut<B, Pdl>(blk_half, slot, s_lut, lane, mu, out);
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_store_f32x8_f16(uint16_t* dst, int row,
                                                       const float (&v0)[4],
                                                       const float (&v1)[4], int lane) {
    constexpr int k_dch = HeadDim / 8;
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, c0) + h0) =
        make_uint2(clamped_f16x2(v0[0], v0[1]), clamped_f16x2(v0[2], v0[3]));
    if constexpr (HeadDim == 256) {
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, 16 + c0) + h0) =
            make_uint2(clamped_f16x2(v1[0], v1[1]), clamped_f16x2(v1[2], v1[3]));
    } else {
        (void)v1;
    }
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_store_bf16x8_as_f16(uint16_t* dst, int row, int c,
                                                           const uint4& raw) {
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<HeadDim / 8>(row, c)) =
        make_uint4(bf16x2_to_f16x2_clamped(raw.x), bf16x2_to_f16x2_clamped(raw.y),
                   bf16x2_to_f16x2_clamped(raw.z), bf16x2_to_f16x2_clamped(raw.w));
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_store_zero_row(uint16_t* dst, int row, int lane) {
    constexpr int k_dch = HeadDim / 8;
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, c0) + h0) = make_uint2(0u, 0u);
    if constexpr (HeadDim == 256) {
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, 16 + c0) + h0) =
            make_uint2(0u, 0u);
    }
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_stage_seal_q_row(uint16_t* dst, int row,
                                                        const uint16_t* __restrict__ src,
                                                        int lane) {
    float q0[4];
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    pdl_load_bf16x4(src + 4 * lane, q0);
    rotate_seal(q0, lane);
    if constexpr (HeadDim == 256) {
        pdl_load_bf16x4(src + 128 + 4 * lane, q1);
        rotate_seal(q1, lane);
    }
    gqa_tc_store_f32x8_f16<HeadDim>(dst, row, q0, q1, lane);
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_stage_bf16_q_row_as_f16(uint16_t* dst, int row,
                                                               const uint16_t* __restrict__ src,
                                                               int lane) {
    if constexpr (HeadDim == 256) {
        const uint4 raw = gqa_pdl_ldg(reinterpret_cast<const uint4*>(src + 8 * lane));
        gqa_tc_store_bf16x8_as_f16<256>(dst, row, lane, raw);
    } else {
        const uint2 raw = gqa_pdl_ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<HeadDim / 8>(row, c0) + h0) =
            make_uint2(bf16x2_to_f16x2_clamped(raw.x), bf16x2_to_f16x2_clamped(raw.y));
    }
}

__device__ __forceinline__ uint16_t gqa_i8_scale_bits(float amax) {
    const float raw = (amax > 0.0f) ? fminf(amax * (1.0f / 127.0f), 65504.0f) : 0.0f;
    return __half_as_ushort(f32_to_f16_sat(raw));
}

__device__ __forceinline__ float gqa_i8_inv_scale(uint16_t scale_bits) {
    const float s = __half2float(__ushort_as_half(scale_bits));
    return (s > 0.0f) ? (1.0f / s) : 0.0f;
}

__device__ __forceinline__ int8_t gqa_i8_quant_elem(float x, float inv_scale) {
    const int q = __float2int_rn(x * inv_scale);
    return static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
}

__device__ __forceinline__ void gqa_i8_store_warp32(float x, int tid, int head_dim,
                                                    int8_t* __restrict__ dst_i8,
                                                    uint16_t* __restrict__ dst_scales) {
    if (tid < head_dim) {
        float a = fabsf(x);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, off));
        }
        const uint16_t sc_bits = gqa_i8_scale_bits(a);
        const float inv_sc = gqa_i8_inv_scale(sc_bits);
        dst_i8[tid] = gqa_i8_quant_elem(x, inv_sc);
        if ((tid & 31) == 0) dst_scales[tid >> 5] = sc_bits;
    }
}

__device__ __forceinline__ void gqa_i8_store_warp_hd128(float a0, float a1, float b0, float b1,
                                                        int lane, int8_t* __restrict__ dst_i8,
                                                        uint16_t* __restrict__ dst_scales) {
    float amax_lo = fmaxf(fabsf(a0), fabsf(a1));
    float amax_hi = fmaxf(fabsf(b0), fabsf(b1));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, off));
        amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, off));
    }
    const uint16_t sc_lo = gqa_i8_scale_bits(amax_lo);
    const uint16_t sc_hi = gqa_i8_scale_bits(amax_hi);
    const float inv_lo = gqa_i8_inv_scale(sc_lo);
    const float inv_hi = gqa_i8_inv_scale(sc_hi);
    const uint8_t qa0 = static_cast<uint8_t>(gqa_i8_quant_elem(a0, inv_lo));
    const uint8_t qa1 = static_cast<uint8_t>(gqa_i8_quant_elem(a1, inv_lo));
    const uint8_t qb0 = static_cast<uint8_t>(gqa_i8_quant_elem(b0, inv_hi));
    const uint8_t qb1 = static_cast<uint8_t>(gqa_i8_quant_elem(b1, inv_hi));
    *reinterpret_cast<uint16_t*>(dst_i8 + 2 * lane) =
        static_cast<uint16_t>(static_cast<uint16_t>(qa0) | (static_cast<uint16_t>(qa1) << 8));
    *reinterpret_cast<uint16_t*>(dst_i8 + 64 + 2 * lane) =
        static_cast<uint16_t>(static_cast<uint16_t>(qb0) | (static_cast<uint16_t>(qb1) << 8));
    if ((lane & 15) == 0) {
        const int grp = lane >> 4;
        dst_scales[grp] = sc_lo;
        dst_scales[grp + 2] = sc_hi;
    }
}

__device__ __forceinline__ uint32_t gqa_i8_pack4(const float (&x)[4], float inv_scale) {
    const uint32_t b0 = static_cast<uint8_t>(gqa_i8_quant_elem(x[0], inv_scale));
    const uint32_t b1 = static_cast<uint8_t>(gqa_i8_quant_elem(x[1], inv_scale));
    const uint32_t b2 = static_cast<uint8_t>(gqa_i8_quant_elem(x[2], inv_scale));
    const uint32_t b3 = static_cast<uint8_t>(gqa_i8_quant_elem(x[3], inv_scale));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <bool DualWrite = false>
__device__ __forceinline__ void gqa_i8_pack_warp_half(
    const float (&x)[4], int lane, int8_t* __restrict__ dst, uint16_t* __restrict__ dst_scales,
    int8_t* __restrict__ dst2 = nullptr, uint16_t* __restrict__ dst_scales2 = nullptr) {
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 4));
    const uint16_t sc_bits = gqa_i8_scale_bits(a);
    const float inv_sc = gqa_i8_inv_scale(sc_bits);
    const uint32_t packed = gqa_i8_pack4(x, inv_sc);
    *reinterpret_cast<uint32_t*>(dst + 4 * lane) = packed;
    if ((lane & 7) == 0) dst_scales[lane >> 3] = sc_bits;
    if constexpr (DualWrite) {
        if (dst2 != nullptr) {
            *reinterpret_cast<uint32_t*>(dst2 + 4 * lane) = packed;
            if ((lane & 7) == 0) dst_scales2[lane >> 3] = sc_bits;
        }
    } else {
        (void)dst2;
        (void)dst_scales2;
    }
}

template <int HeadDim = k_gqa_head_dim, bool DualWrite = false>
__device__ __forceinline__ void gqa_i8_pack_warp_token(
    const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src, int lane,
    int8_t* __restrict__ k_dst, int8_t* __restrict__ v_dst, uint16_t* __restrict__ aux_dst,
    int8_t* __restrict__ k_dst2 = nullptr, int8_t* __restrict__ v_dst2 = nullptr,
    uint16_t* __restrict__ aux_dst2 = nullptr) {
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    {
        float k0[4];
        pdl_load_bf16x4(k_src + 4 * lane, k0);
        gqa_i8_pack_warp_half<DualWrite>(k0, lane, k_dst, aux_dst, k_dst2, aux_dst2);
    }
    {
        float v0[4];
        pdl_load_bf16x4(v_src + 4 * lane, v0);
        gqa_i8_pack_warp_half<DualWrite>(v0, lane, v_dst, aux_dst + k_i8_grps, v_dst2,
                                         aux_dst2 != nullptr ? (aux_dst2 + k_i8_grps) : nullptr);
    }
    if constexpr (HeadDim == 256) {
        {
            float k1[4];
            pdl_load_bf16x4(k_src + 128 + 4 * lane, k1);
            gqa_i8_pack_warp_half<DualWrite>(
                k1, lane, k_dst + 128, aux_dst + 4, k_dst2 != nullptr ? (k_dst2 + 128) : nullptr,
                aux_dst2 != nullptr ? (aux_dst2 + 4) : nullptr);
        }
        {
            float v1[4];
            pdl_load_bf16x4(v_src + 128 + 4 * lane, v1);
            gqa_i8_pack_warp_half<DualWrite>(
                v1, lane, v_dst + 128, aux_dst + k_i8_grps + 4,
                v_dst2 != nullptr ? (v_dst2 + 128) : nullptr,
                aux_dst2 != nullptr ? (aux_dst2 + k_i8_grps + 4) : nullptr);
        }
    }
}

__device__ __forceinline__ void gqa_i8_unpack4_f32(uint32_t w, float scale_f, float (&out)[4]) {
    out[0] = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * scale_f;
    out[1] = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * scale_f;
    out[2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * scale_f;
    out[3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * scale_f;
}

__device__ __forceinline__ uint32_t gqa_i8_lo_f16x2_scaled(uint32_t u, __half2 sc2) {
    constexpr uint32_t k_bias = 0x64806480u;
    const uint32_t raw_h2 = __byte_perm(u, 0x64646464u, 0x4140u);
    const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&raw_h2),
                              *reinterpret_cast<const __half2*>(&k_bias));
    const __half2 prod = __hmul2(v, sc2);
    return *reinterpret_cast<const uint32_t*>(&prod);
}

__device__ __forceinline__ uint32_t gqa_i8_hi_f16x2_scaled(uint32_t u, __half2 sc2) {
    constexpr uint32_t k_bias = 0x64806480u;
    const uint32_t raw_h2 = __byte_perm(u, 0x64646464u, 0x4342u);
    const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&raw_h2),
                              *reinterpret_cast<const __half2*>(&k_bias));
    const __half2 prod = __hmul2(v, sc2);
    return *reinterpret_cast<const uint32_t*>(&prod);
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_store_i8x16_f16(uint16_t* dst, int row, int c,
                                                       const uint4& raw, uint16_t scale_bits) {
    constexpr int k_dch = HeadDim / 8;
    const __half2 sc2 = __half2half2(__ushort_as_half(scale_bits));
    const uint32_t u0 = raw.x ^ 0x80808080u;
    const uint32_t u1 = raw.y ^ 0x80808080u;
    const uint32_t u2 = raw.z ^ 0x80808080u;
    const uint32_t u3 = raw.w ^ 0x80808080u;
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c)) = make_uint4(
        gqa_i8_lo_f16x2_scaled(u0, sc2), gqa_i8_hi_f16x2_scaled(u0, sc2),
        gqa_i8_lo_f16x2_scaled(u1, sc2), gqa_i8_hi_f16x2_scaled(u1, sc2));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c + 1)) = make_uint4(
        gqa_i8_lo_f16x2_scaled(u2, sc2), gqa_i8_hi_f16x2_scaled(u2, sc2),
        gqa_i8_lo_f16x2_scaled(u3, sc2), gqa_i8_hi_f16x2_scaled(u3, sc2));
}

__device__ __forceinline__ float gqa_fp8_scale_f32(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
}

__device__ __forceinline__ float gqa_fp8_inv_scale(float scale) {
    return (scale > 1e-37f) ? __fdividef(1.0f, scale) : 0.0f;
}

template <int k_n_threads>
__device__ __forceinline__ void gqa_fp8_store_block(float x, int tid, int head_dim,
                                                    float* smem_warp_max,
                                                    uint8_t* __restrict__ dst_fp8,
                                                    float* __restrict__ dst_scale) {
    constexpr int k_warps = k_n_threads >> 5;
    float a = (tid < head_dim) ? fabsf(x) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, off));
    }
    if ((tid & 31) == 0) smem_warp_max[tid >> 5] = a;
    __syncthreads();
    if (tid < 32) {
        float amax = (tid < k_warps) ? smem_warp_max[tid] : 0.0f;
#pragma unroll
        for (int off = k_warps >> 1; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        if (tid == 0) smem_warp_max[0] = amax;
    }
    __syncthreads();
    const float sc = gqa_fp8_scale_f32(smem_warp_max[0]);
    const float inv = gqa_fp8_inv_scale(sc);
    if (tid < head_dim) dst_fp8[tid] = fp8x::f32_to_e4m3(x * inv);
    if (tid == 0) *dst_scale = sc;
}

__device__ __forceinline__ void gqa_fp8_store_warp_hd128(float a0, float a1, float b0, float b1,
                                                         int lane, uint8_t* __restrict__ dst_fp8,
                                                         float* __restrict__ dst_scale) {
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = gqa_fp8_scale_f32(amax);
    const float inv = gqa_fp8_inv_scale(sc);
    const uint8_t qa0 = fp8x::f32_to_e4m3(a0 * inv);
    const uint8_t qa1 = fp8x::f32_to_e4m3(a1 * inv);
    const uint8_t qb0 = fp8x::f32_to_e4m3(b0 * inv);
    const uint8_t qb1 = fp8x::f32_to_e4m3(b1 * inv);
    *reinterpret_cast<uint16_t*>(dst_fp8 + 2 * lane) =
        static_cast<uint16_t>(static_cast<uint16_t>(qa0) | (static_cast<uint16_t>(qa1) << 8));
    *reinterpret_cast<uint16_t*>(dst_fp8 + 64 + 2 * lane) =
        static_cast<uint16_t>(static_cast<uint16_t>(qb0) | (static_cast<uint16_t>(qb1) << 8));
    if (lane == 0) *dst_scale = sc;
}

template <int HeadDim = k_gqa_head_dim, bool DualWrite = false>
__device__ __forceinline__ void gqa_fp8_pack_warp_token(
    const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src, int lane,
    uint8_t* __restrict__ k_dst, uint8_t* __restrict__ v_dst, float2* __restrict__ aux_dst,
    uint8_t* __restrict__ k_dst2 = nullptr, uint8_t* __restrict__ v_dst2 = nullptr,
    float2* __restrict__ aux_dst2 = nullptr) {
    float k0[4], v0[4];
    pdl_load_bf16x4(k_src + 4 * lane, k0);
    pdl_load_bf16x4(v_src + 4 * lane, v0);
    float km = fmaxf(fmaxf(fabsf(k0[0]), fabsf(k0[1])), fmaxf(fabsf(k0[2]), fabsf(k0[3])));
    float vm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    float k1[4], v1[4];
    if constexpr (HeadDim == 256) {
        pdl_load_bf16x4(k_src + 128 + 4 * lane, k1);
        pdl_load_bf16x4(v_src + 128 + 4 * lane, v1);
        km = fmaxf(km, fmaxf(fmaxf(fabsf(k1[0]), fabsf(k1[1])), fmaxf(fabsf(k1[2]), fabsf(k1[3]))));
        vm = fmaxf(vm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
    }
    const float ksc = gqa_fp8_scale_f32(km);
    const float vsc = gqa_fp8_scale_f32(vm);
    const float ik = gqa_fp8_inv_scale(ksc);
    const float iv = gqa_fp8_inv_scale(vsc);

    const uint32_t pk0 = fp8x::f32x4_to_e4m3x4(k0[0] * ik, k0[1] * ik, k0[2] * ik, k0[3] * ik);
    const uint32_t pv0 = fp8x::f32x4_to_e4m3x4(v0[0] * iv, v0[1] * iv, v0[2] * iv, v0[3] * iv);
    *reinterpret_cast<uint32_t*>(k_dst + 4 * lane) = pk0;
    *reinterpret_cast<uint32_t*>(v_dst + 4 * lane) = pv0;
    uint32_t pk1 = 0u;
    uint32_t pv1 = 0u;
    if constexpr (HeadDim == 256) {
        pk1 = fp8x::f32x4_to_e4m3x4(k1[0] * ik, k1[1] * ik, k1[2] * ik, k1[3] * ik);
        pv1 = fp8x::f32x4_to_e4m3x4(v1[0] * iv, v1[1] * iv, v1[2] * iv, v1[3] * iv);
        *reinterpret_cast<uint32_t*>(k_dst + 128 + 4 * lane) = pk1;
        *reinterpret_cast<uint32_t*>(v_dst + 128 + 4 * lane) = pv1;
    }
    const float2 sc2 = make_float2(ksc, vsc);
    if (lane == 0) *aux_dst = sc2;
    if constexpr (DualWrite) {
        if (k_dst2 != nullptr) {
            *reinterpret_cast<uint32_t*>(k_dst2 + 4 * lane) = pk0;
            *reinterpret_cast<uint32_t*>(v_dst2 + 4 * lane) = pv0;
            if constexpr (HeadDim == 256) {
                *reinterpret_cast<uint32_t*>(k_dst2 + 128 + 4 * lane) = pk1;
                *reinterpret_cast<uint32_t*>(v_dst2 + 128 + 4 * lane) = pv1;
            }
            if (lane == 0) *aux_dst2 = sc2;
        }
    } else {
        (void)k_dst2;
        (void)v_dst2;
        (void)aux_dst2;
    }
}

__device__ __forceinline__ uint32_t gqa_fp8x2_to_f16x2_scaled(uint32_t pair, __half2 sc2) {
    const uint32_t h = fp8x::e4m3x2_to_f16x2(pair);
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h), sc2);
    return *reinterpret_cast<const uint32_t*>(&prod);
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_store_fp8x16_f16(uint16_t* dst, int row, int c,
                                                        const uint4& raw, float scale_f) {
    constexpr int k_dch = HeadDim / 8;
    const __half2 sc2 = __float2half2_rn(fminf(scale_f, 146.0f));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c)) =
        make_uint4(gqa_fp8x2_to_f16x2_scaled(raw.x & 0xFFFFu, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.x >> 16, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.y & 0xFFFFu, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.y >> 16, sc2));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c + 1)) =
        make_uint4(gqa_fp8x2_to_f16x2_scaled(raw.z & 0xFFFFu, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.z >> 16, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.w & 0xFFFFu, sc2),
                   gqa_fp8x2_to_f16x2_scaled(raw.w >> 16, sc2));
}

template <class Tag, bool IsV, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_load_seal_row(
    uint16_t* dst, int row, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tok,
    int boundary, const uint16_t* s_lut, int lane, int& cached_bi, float (&mu0)[4],
    float (&mu1)[4], const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_halves = HeadDim / 128;
    if (tok < 0) {
        gqa_tc_store_zero_row<HeadDim>(dst, row, lane);
        return;
    }
    if (tok < k_seal_sink || tok >= boundary) {
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        const bool is_sink = tok < k_seal_sink;
        const std::size_t base =
            is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * HeadDim
                    : (static_cast<std::size_t>(g) * k_seal_ring +
                       ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                          HeadDim;
        const auto* const src = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
        const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, c0) + h0) =
            make_uint2(bf16x2_to_f16x2_clamped(r0.x), bf16x2_to_f16x2_clamped(r0.y));
        if constexpr (HeadDim == 256) {
            const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(src + 128 + 4 * lane));
            *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, 16 + c0) + h0) =
                make_uint2(bf16x2_to_f16x2_clamped(r1.x), bf16x2_to_f16x2_clamped(r1.y));
        }
        return;
    }
    constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
    constexpr int k_kv_slot = IsV ? 1 : 0;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
    const int bi = tok >> 4;
    const int phys_bi = gqa_map_block(block_table, max_pages, bi);
    const int slot = tok & 15;
    const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_halves;
    const auto* const cptr = static_cast<const char*>(cache);
    const auto* const aptr = static_cast<const char*>(aux_cache);
    if (bi != cached_bi) {
        decode_seal_half_aux(aptr + hb0 * k_seal_aux_bytes, k_kv_slot, lane, mu0);
        if constexpr (HeadDim == 256) {
            decode_seal_half_aux(aptr + (hb0 + 1) * k_seal_aux_bytes, k_kv_slot, lane, mu1);
        }
        cached_bi = bi;
    }
    float x0[4];
    float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    decode_seal_half_lut<k_bits, false>(cptr + hb0 * k_blk_bytes, slot, s_lut, lane, mu0, x0);
    if constexpr (HeadDim == 256) {
        decode_seal_half_lut<k_bits, false>(cptr + (hb0 + 1) * k_blk_bytes, slot, s_lut, lane, mu1,
                                            x1);
    }
    gqa_tc_store_f32x8_f16<HeadDim>(dst, row, x0, x1, lane);
}

template <class Tag, int HeadDim = k_gqa_head_dim, bool HasResTable = false>
__device__ __forceinline__ void load_gqa_kv_token(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int kv_heads, int g, int tok, int boundary,
    const uint16_t* s_lut, int lane, float* __restrict__ dst_k, float* __restrict__ dst_v,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0,
    const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    float k0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float k1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const bool from_overlay =
            ((tok & k_gqa_ring_overlay_bit) != 0) && k_win != nullptr && v_win != nullptr;
        const int ptok =
            from_overlay
                ? (tok & ~k_gqa_ring_overlay_bit)
                : gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table, res_table_pages,
                                               tok);
        if (!HasResTable || ptok >= 0) {
            const std::size_t base = (static_cast<std::size_t>(ptok) * kv_heads + g) * HeadDim;
            const auto* const kc =
                static_cast<const uint16_t*>(from_overlay ? k_win : k_cache) + base;
            const auto* const vc =
                static_cast<const uint16_t*>(from_overlay ? v_win : v_cache) + base;
            load_bf16x4(kc + 4 * lane, k0);
            load_bf16x4(vc + 4 * lane, v0);
            if constexpr (HeadDim == 256) {
                load_bf16x4(kc + 128 + 4 * lane, k1);
                load_bf16x4(vc + 128 + 4 * lane, v1);
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const int ptok =
            gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table, res_table_pages, tok);
        if (!HasResTable || ptok >= 0) {
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
            const std::size_t base = tok_h * HeadDim;
            const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
            const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
            const float2 sc = __ldg(static_cast<const float2*>(aux_cache) + tok_h);
            fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
            fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
            if constexpr (HeadDim == 256) {
                fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
                fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                k0[e] *= sc.x;
                v0[e] *= sc.y;
                if constexpr (HeadDim == 256) {
                    k1[e] *= sc.x;
                    v1[e] *= sc.y;
                }
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        const int ptok =
            gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table, res_table_pages, tok);
        if (!HasResTable || ptok >= 0) {
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
            const std::size_t base = tok_h * HeadDim;
            const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
            const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
            const auto* const ac =
                static_cast<const uint16_t*>(aux_cache) + tok_h * (2 * k_i8_grps);
            const int grp_lo = lane >> 3;
            const float sk0 = __half2float(__ushort_as_half(__ldg(ac + grp_lo)));
            const float sv0 = __half2float(__ushort_as_half(__ldg(ac + k_i8_grps + grp_lo)));
            gqa_i8_unpack4_f32(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), sk0, k0);
            gqa_i8_unpack4_f32(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), sv0, v0);
            if constexpr (HeadDim == 256) {
                const int grp_hi = grp_lo + 4;
                const float sk1 = __half2float(__ushort_as_half(__ldg(ac + grp_hi)));
                const float sv1 = __half2float(__ushort_as_half(__ldg(ac + k_i8_grps + grp_hi)));
                gqa_i8_unpack4_f32(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), sk1,
                                   k1);
                gqa_i8_unpack4_f32(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), sv1,
                                   v1);
            }
        }
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_sink + tok) * HeadDim;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(vs + 4 * lane, v0);
            if constexpr (HeadDim == 256) {
                load_bf16x4(ks + 128 + 4 * lane, k1);
                load_bf16x4(vs + 128 + 4 * lane, v1);
            }
        } else if (tok >= boundary) {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_ring + rslot) * HeadDim;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(vw + 4 * lane, v0);
            if constexpr (HeadDim == 256) {
                load_bf16x4(kw + 128 + 4 * lane, k1);
                load_bf16x4(vw + 128 + 4 * lane, v1);
            }
        } else {
            constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
            constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
            const int phys_bi = gqa_map_block(block_table, max_pages, tok >> 4);
            const int slot = tok & 15;
            const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_halves;
            const auto* const kc = static_cast<const char*>(k_cache);
            const auto* const vc = static_cast<const char*>(v_cache);
            const auto* const ac = static_cast<const char*>(aux_cache);
            decode_seal_half_token<Tag::k_bk>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0, slot,
                                              s_lut, lane, k0);
            decode_seal_half_token<Tag::k_bv>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1, slot,
                                              s_lut, lane, v0);
            if constexpr (HeadDim == 256) {
                const std::size_t hb1 = hb0 + 1;
                decode_seal_half_token<Tag::k_bk>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0,
                                                  slot, s_lut, lane, k1);
                decode_seal_half_token<Tag::k_bv>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1,
                                                  slot, s_lut, lane, v1);
            }
        }
    }

    *reinterpret_cast<float4*>(dst_k + 4 * lane) = make_float4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<float4*>(dst_v + 4 * lane) = make_float4(v0[0], v0[1], v0[2], v0[3]);
    if constexpr (HeadDim == 256) {
        *reinterpret_cast<float4*>(dst_k + 128 + 4 * lane) = make_float4(k1[0], k1[1], k1[2], k1[3]);
        *reinterpret_cast<float4*>(dst_v + 128 + 4 * lane) = make_float4(v1[0], v1[1], v1[2], v1[3]);
    }
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_attend_tile(const float (&q0)[4], const float (&q1)[4],
                                                const float* __restrict__ s_k,
                                                const float* __restrict__ s_v,
                                                float* __restrict__ s_row_scores, int n_tile,
                                                float scale_log2e, int lane, float& m, float& l,
                                                float (&acc0)[4], float (&acc1)[4]) {
    float tile_max = m;
    for (int j = 0; j < n_tile; ++j) {
        const float4 k0 = *reinterpret_cast<const float4*>(s_k + j * HeadDim + 4 * lane);
        float d = fmaf(q0[0], k0.x, fmaf(q0[1], k0.y, fmaf(q0[2], k0.z, q0[3] * k0.w)));
        if constexpr (HeadDim == 256) {
            const float4 k1 = *reinterpret_cast<const float4*>(s_k + j * HeadDim + 128 + 4 * lane);
            d = fmaf(q1[0], k1.x, fmaf(q1[1], k1.y, fmaf(q1[2], k1.z, fmaf(q1[3], k1.w, d))));
        } else {
            (void)q1;
        }
        const float s = warp_reduce_sum(d) * scale_log2e;
        if (lane == 0) s_row_scores[j] = s;
        tile_max = fmaxf(tile_max, s);
    }
    __syncwarp();

    if (tile_max > m) {
        const float alpha = ex2_approx_ftz(m - tile_max);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] *= alpha;
            if constexpr (HeadDim == 256) acc1[e] *= alpha;
        }
        l *= alpha;
        m = tile_max;
    }

    for (int j = 0; j < n_tile; ++j) {
        const float p = ex2_approx_ftz(s_row_scores[j] - m);
        l += p;
        const float4 v0 = *reinterpret_cast<const float4*>(s_v + j * HeadDim + 4 * lane);
        acc0[0] = fmaf(p, v0.x, acc0[0]);
        acc0[1] = fmaf(p, v0.y, acc0[1]);
        acc0[2] = fmaf(p, v0.z, acc0[2]);
        acc0[3] = fmaf(p, v0.w, acc0[3]);
        if constexpr (HeadDim == 256) {
            const float4 v1 = *reinterpret_cast<const float4*>(s_v + j * HeadDim + 128 + 4 * lane);
            acc1[0] = fmaf(p, v1.x, acc1[0]);
            acc1[1] = fmaf(p, v1.y, acc1[1]);
            acc1[2] = fmaf(p, v1.z, acc1[2]);
            acc1[3] = fmaf(p, v1.w, acc1[3]);
        } else {
            (void)acc1;
        }
    }
}

template <bool IsSeal, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_store_out(float (&o0)[4], float (&o1)[4], float inv_l,
                                              const uint16_t* __restrict__ gate_ptr,
                                              uint16_t* __restrict__ out_ptr, int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        o0[e] *= inv_l;
        if constexpr (HeadDim == 256) o1[e] *= inv_l;
    }
    if constexpr (IsSeal) {
        unrotate_seal(o0, lane);
        if constexpr (HeadDim == 256) unrotate_seal(o1, lane);
    }
    if (gate_ptr != nullptr) {
        float g0[4];
        pdl_load_bf16x4(gate_ptr + 4 * lane, g0);
#pragma unroll
        for (int e = 0; e < 4; ++e) o0[e] *= sigmoid_fast(g0[e]);
        if constexpr (HeadDim == 256) {
            float g1[4];
            pdl_load_bf16x4(gate_ptr + 128 + 4 * lane, g1);
#pragma unroll
            for (int e = 0; e < 4; ++e) o1[e] *= sigmoid_fast(g1[e]);
        }
    }
    store_bf16x4(out_ptr + 4 * lane, o0);
    if constexpr (HeadDim == 256) {
        store_bf16x4(out_ptr + 128 + 4 * lane, o1);
    } else {
        (void)o1;
    }
}

template <class Fn>
inline void dispatch_gqa_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::bf16:   fn(GqaFmtTag<GqaKvKind::bf16>{}); return;
        case kv::Format::fp8:    fn(GqaFmtTag<GqaKvKind::fp8>{}); return;
        case kv::Format::int8:   fn(GqaFmtTag<GqaKvKind::int8>{}); return;
        case kv::Format::seal4:  fn(GqaFmtTag<GqaKvKind::seal, 4, 4>{}); return;
        case kv::Format::seal42: fn(GqaFmtTag<GqaKvKind::seal, 4, 2>{}); return;
        case kv::Format::seal3:  fn(GqaFmtTag<GqaKvKind::seal, 3, 3>{}); return;
        case kv::Format::seal2:  fn(GqaFmtTag<GqaKvKind::seal, 2, 2>{}); return;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            SEPPIA_CHECK(false, "gqa: unsupported KV format");
    }
    SEPPIA_CHECK(false, "gqa: unsupported KV format");
}

inline void validate_gqa_shape(const GqaShape& shape, const char* tag) {
    SEPPIA_CHECK(gqa_valid_head_dim(shape.head_dim), tag);
    SEPPIA_CHECK(shape.kv_heads > 0 && shape.q_heads > 0 && (shape.q_heads % shape.kv_heads) == 0,
                 tag);
}

}  // namespace seppia::kernels::attn::detail
