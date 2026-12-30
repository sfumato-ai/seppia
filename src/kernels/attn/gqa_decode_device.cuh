#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_tc_nw = 4;
inline constexpr int k_tc_nt = k_tc_nw * 32;
inline constexpr int k_tc_tile = 16;

inline constexpr int k_dm_nw = 8;
inline constexpr int k_dm_nt = k_dm_nw * 32;
inline constexpr int k_dm_tile = 16;

inline constexpr int k_gqa_det_splits = 32;
inline constexpr int k_gqa_fixed_chunk_tokens = 64;
inline constexpr int k_gqa_fixed_chunk_tiles = k_gqa_fixed_chunk_tokens / k_tc_tile;
inline constexpr int k_direct_short_cutoff = k_gqa_fixed_chunk_tokens;

static_assert(k_gqa_det_splits >= 1 && k_gqa_det_splits <= k_gqa_max_splits);
static_assert(k_tc_tile == k_dm_tile && (k_gqa_fixed_chunk_tokens % k_tc_tile) == 0 &&
              k_gqa_fixed_chunk_tiles > 0);

struct GqaSplitPlan {
    int chunk;
    int eff_splits;
};

__host__ __device__ constexpr GqaSplitPlan plan_gqa_token_splits(int splits, int base_span,
                                                                 int full_span) noexcept {
    if (splits <= 1) return {k_gqa_fixed_chunk_tokens, 1};
    const int chunk = (base_span <= splits * k_gqa_fixed_chunk_tokens)
                          ? k_gqa_fixed_chunk_tokens
                          : ((((base_span + splits - 1) / splits) + (k_tc_tile - 1)) &
                             ~(k_tc_tile - 1));
    const int raw_splits = (full_span + chunk - 1) / chunk;
    const int eff_splits =
        (full_span <= chunk) ? 1 : (raw_splits < splits ? raw_splits : splits);
    return {chunk, eff_splits};
}

__host__ __device__ constexpr GqaSplitPlan plan_gqa_tile_splits(int splits, int n_tiles) noexcept {
    if (splits <= 1) return {k_gqa_fixed_chunk_tiles, 1};
    const int chunk_tiles = (n_tiles <= splits * k_gqa_fixed_chunk_tiles)
                                ? k_gqa_fixed_chunk_tiles
                                : ((n_tiles + splits - 1) / splits);
    const int raw_splits = (n_tiles + chunk_tiles - 1) / chunk_tiles;
    const int eff_splits =
        (n_tiles <= chunk_tiles) ? 1 : (raw_splits < splits ? raw_splits : splits);
    return {chunk_tiles, eff_splits};
}

constexpr bool gqa_split_token_tile_parity(int splits, int span) noexcept {
    const GqaSplitPlan tok = plan_gqa_token_splits(splits, span, span);
    const GqaSplitPlan tile = plan_gqa_tile_splits(splits, (span + k_tc_tile - 1) / k_tc_tile);
    return tok.chunk == tile.chunk * k_tc_tile && tok.eff_splits == tile.eff_splits;
}

static_assert(plan_gqa_token_splits(k_gqa_det_splits, 2048, 2048).chunk == 64);
static_assert(plan_gqa_token_splits(k_gqa_det_splits, 2048, 2048).eff_splits == 32);
static_assert(plan_gqa_token_splits(k_gqa_det_splits, 2048, 2048 + 31).chunk == 64);
static_assert(plan_gqa_token_splits(k_gqa_det_splits, 2553, 2553).chunk == 80);
static_assert(plan_gqa_token_splits(k_gqa_det_splits, 2553, 2560).chunk == 80);
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 1));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 47));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 64));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 65));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 96));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 366));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 1006));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 2048));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 2049));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 2553));
static_assert(gqa_split_token_tile_parity(k_gqa_det_splits, 16384));

constexpr std::size_t gqa_decode_partials_bytes(int max_rows, const GqaShape& shape,
                                                int splits) noexcept {
    if (max_rows <= 0 || shape.q_heads <= 0) return 0;
    if (splits <= 1) return 256;
    const int hd = shape.head_dim > 0 ? shape.head_dim : k_gqa_head_dim;
    const std::size_t items = static_cast<std::size_t>(max_rows) *
                              static_cast<std::size_t>(shape.q_heads) *
                              static_cast<std::size_t>(splits);
    const std::size_t acc_bytes = items * static_cast<std::size_t>(hd) * sizeof(float);
    const std::size_t ml_bytes = items * sizeof(float2);
    return math::align_up(acc_bytes + ml_bytes, std::size_t{256});
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ float2* gqa_partial_ml_ptr(float* partials, int m, int q_heads,
                                                      int splits) {
    return reinterpret_cast<float2*>(partials +
                                     static_cast<std::size_t>(m) * q_heads * splits * HeadDim);
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ const float2* gqa_partial_ml_ptr(const float* partials, int m,
                                                            int q_heads, int splits) {
    return reinterpret_cast<const float2*>(
        partials + static_cast<std::size_t>(m) * q_heads * splits * HeadDim);
}

__device__ __forceinline__ int gqa_tree_ctx_len(int64_t p0, int mi, int m,
                                                const uint64_t* __restrict__ tree_attn_mask) {
    return (tree_attn_mask != nullptr)
               ? (static_cast<int>(p0) +
                  __popcll(tree_attn_mask[mi] & prefix_bitmask_u64(m)))
               : static_cast<int>(p0 + mi + 1);
}

template <bool IsSeal, int HeadDim = k_gqa_head_dim>
struct GqaTcCoopSmem {
    uint16_t s_q[8 * HeadDim];
    uint16_t s_k[k_tc_tile * HeadDim];
    uint16_t s_v[k_tc_tile * HeadDim];
    float s_s_part[k_tc_nw][k_tc_tile][9];
    uint16_t s_p[IsSeal ? (HeadDim / 128) : 1][8][k_tc_tile];
    float s_alpha[8];
    float s_m[8];
    float s_l[8];
    float s_l_tile[IsSeal ? 8 : 1];
    float s_dot_k[IsSeal ? (HeadDim / 128) : 1][8];
    int s_tok[k_tc_tile];
    int s_anc_len;
    int8_t s_anc[k_max_tree_nodes];
    uint16_t s_lut[IsSeal ? k_seal_lut_entries : 1];
};

static_assert(sizeof(GqaTcCoopSmem<false, 256>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<true, 256>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<false, 128>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<true, 128>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<false, 256>::s_k) == k_tc_nw * 8 * 64 * sizeof(float));
static_assert(sizeof(GqaTcCoopSmem<false, 128>::s_k) == k_tc_nw * 8 * 32 * sizeof(float));

template <bool IsSeal, int HeadDim = k_gqa_head_dim>
struct GqaTcDenseMSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_dm_nw * 8 * HeadDim * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = k_dm_tile * HeadDim * 2;
    static constexpr int k_v_off = IsSeal ? k_k_off : (k_k_off + k_k_bytes);
    static constexpr int k_v_bytes = IsSeal ? 0 : (k_dm_tile * HeadDim * 2);
    static constexpr int k_lut_off = k_k_off + k_k_bytes + k_v_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

static_assert(GqaTcDenseMSmem<false, 256>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<true, 256>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<false, 128>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<true, 128>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<false, 256>::k_q_bytes >= k_dm_nw * 2 * 256 * 4);
static_assert(GqaTcDenseMSmem<false, 128>::k_q_bytes >= k_dm_nw * 2 * 128 * 4);

template <bool IsSeal, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_emit_out_or_partial(
    int splits, int sp, int mi, int hq, int q_heads, int m, const uint16_t* __restrict__ gate,
    int gate_head_stride, int gate_row_stride, float* __restrict__ partials,
    uint16_t* __restrict__ out, float (&o0)[4], float (&o1)[4], float m_val, float l_val,
    int lane) {
    if (splits == 1) {
        const float inv_l = safe_inv_l(l_val);
        const uint16_t* const gate_ptr =
            gate != nullptr ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                               static_cast<std::size_t>(hq) * gate_head_stride)
                            : nullptr;
        uint16_t* const out_ptr = out + (static_cast<std::size_t>(mi) * q_heads + hq) * HeadDim;
        gqa_store_out<IsSeal, HeadDim>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    } else {
        const std::size_t slot = static_cast<std::size_t>(mi * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * HeadDim;
        *reinterpret_cast<float4*>(p_row + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        if constexpr (HeadDim == 256) {
            *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
                make_float4(o1[0], o1[1], o1[2], o1[3]);
        } else {
            (void)o1;
        }
        if (lane == 0) {
            gqa_partial_ml_ptr<HeadDim>(partials, m, q_heads, splits)[slot] =
                make_float2((l_val > 0.0f) ? m_val : k_neg_init, l_val);
        }
    }
}

template <class Tag, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_stage_q_row(uint16_t* s_q, int r, int q_local, int gqa,
                                                   int g, int mi, int q_heads,
                                                   const uint16_t* __restrict__ q, int lane) {
    constexpr int k_dch = HeadDim / 8;
    if (q_local < gqa) {
        const int hq = g * gqa + q_local;
        const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq) * HeadDim;
        if constexpr (Tag::k_is_seal) {
            gqa_tc_stage_seal_q_row<HeadDim>(s_q, r, q + q_off, lane);
        } else if constexpr (Tag::k_kind == GqaKvKind::fp8 || Tag::k_kind == GqaKvKind::int8) {
            gqa_tc_stage_bf16_q_row_as_f16<HeadDim>(s_q, r, q + q_off, lane);
        } else if constexpr (HeadDim == 256) {
            cp_async16(s_q + swizzle_chunk<k_dch>(r, lane), q + q_off + lane * 8);
        } else {
            if (lane < k_dch) {
                cp_async16(s_q + swizzle_chunk<k_dch>(r, lane), q + q_off + lane * 8);
            }
        }
    } else {
        gqa_tc_store_zero_row<HeadDim>(s_q, r, lane);
    }
}

template <class Tag, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_qk_quarter(const uint16_t* s_k, const uint16_t* s_q,
                                                  int lane, int q_idx, float (&acc)[4]) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_ksub = HeadDim / 64;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
#pragma unroll 1
    for (int k_sub = 0; k_sub < k_ksub; ++k_sub) {
        const int kk = q_idx * k_ksub + k_sub;
        uint32_t ka[4];
        ldmatrix_x4(ka, s_k + swizzle_chunk<k_dch>(lane & 15, kk * 2 + (lane >> 4)));
        uint32_t qb[2];
        ldmatrix_x2(qb, s_q + swizzle_chunk<k_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            mma_m16n8k16_bf16(acc, ka, qb[0], qb[1]);
        } else {
            mma_m16n8k16_f16(acc, ka, qb[0], qb[1]);
        }
    }
}

template <class Tag, int HeadDim = k_gqa_head_dim, bool TreeOrder = false>
__device__ __forceinline__ void gqa_tc_qk_score(const uint16_t* s_k, const uint16_t* s_q,
                                                int lane, float (&s)[4]) {
    if constexpr (!TreeOrder) {
        constexpr int k_dch = HeadDim / 8;
        s[0] = s[1] = s[2] = s[3] = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t ka[4];
            ldmatrix_x4(ka, s_k + swizzle_chunk<k_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, s_q + swizzle_chunk<k_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
            } else {
                mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
            }
        }
    } else {
        s[0] = s[1] = s[2] = s[3] = 0.0f;
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            float p0[4];
            float p1[4];
            gqa_tc_qk_quarter<Tag, HeadDim>(s_k, s_q, lane, half * 2 + 0, p0);
            gqa_tc_qk_quarter<Tag, HeadDim>(s_k, s_q, lane, half * 2 + 1, p1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float h = p0[i] + p1[i];
                s[i] = (half == 0) ? h : (s[i] + h);
            }
        }
    }
}

template <int HeadDim = k_gqa_head_dim, bool ReduceLPerTile = false>
__device__ __forceinline__ void gqa_tc_softmax_step(float (&s)[4], bool v0, bool v1,
                                                    float scale_log2e, float& m0, float& m1,
                                                    float& l0, float& l1,
                                                    float (&o)[HeadDim / 16][4], uint32_t& pb0,
                                                    uint32_t& pb1) {
    s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
    s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
    s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
    s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

    float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
    float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

    const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
    const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
    const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
    const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
    m0 = rm0;
    m1 = rm1;
    if constexpr (!ReduceLPerTile) {
        l0 *= a0;
        l1 *= a1;
    }
    if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
        for (int dt = 0; dt < HeadDim / 16; ++dt) {
            o[dt][0] *= a0;
            o[dt][2] *= a0;
            o[dt][1] *= a1;
            o[dt][3] *= a1;
        }
    }

    const float p0_v = ex2_approx_ftz(s[0] - mref0);
    const float p1_v = ex2_approx_ftz(s[1] - mref1);
    const float p2_v = ex2_approx_ftz(s[2] - mref0);
    const float p3_v = ex2_approx_ftz(s[3] - mref1);
    pb0 = movmatrix_x1(pack_f16x2(p0_v, p1_v));
    pb1 = movmatrix_x1(pack_f16x2(p2_v, p3_v));
    if constexpr (ReduceLPerTile) {
        float l_add0 = p0_v + p2_v;
        float l_add1 = p1_v + p3_v;
        l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 16);
        l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 8);
        l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 4);
        l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 16);
        l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 8);
        l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 4);
        l0 = fmaf(l0, a0, l_add0);
        l1 = fmaf(l1, a1, l_add1);
    } else {
        l0 += p0_v + p2_v;
        l1 += p1_v + p3_v;
    }
}

template <int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void gqa_tc_accum_v(const uint16_t* s_v, uint32_t pb0, uint32_t pb1,
                                               int lane, float (&o)[HeadDim / 16][4]) {
    constexpr int k_dch = HeadDim / 8;
#pragma unroll
    for (int dt = 0; dt < HeadDim / 16; ++dt) {
        uint32_t va[4];
        ldmatrix_x4_trans(
            va, s_v + swizzle_chunk<k_dch>((lane & 7) + ((lane >> 4) << 3),
                                           dt * 2 + ((lane >> 3) & 1)));
        mma_m16n8k16_f16(o[dt], va, pb0, pb1);
    }
}

template <int HeadDim>
__device__ __forceinline__ void convert_tc_dense_v_bf16_to_f16_smem(uint16_t* dst, int tid) {
    constexpr int k_dch = HeadDim / 8;
    // Matches issue_tc_dense_kv_{,paged_}async tid mapping so each thread converts its own cp.async tile before CTA sync.
#pragma unroll
    for (int u = 0; u < (k_dm_tile * k_dch) / k_dm_nt; ++u) {
        const int id = tid + u * k_dm_nt;
        const int row = id / k_dch;
        const int c = id % k_dch;
        auto* const p = reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, c));
        const uint4 r = *p;
        *p = make_uint4(bf16x2_to_f16x2_clamped(r.x), bf16x2_to_f16x2_clamped(r.y),
                        bf16x2_to_f16x2_clamped(r.z), bf16x2_to_f16x2_clamped(r.w));
    }
}

template <int HeadDim = k_gqa_head_dim, bool Pdl = true>
__device__ __forceinline__ void stage_tc_coop_seal2_quad_kv(
    uint16_t* s_dst, const char* __restrict__ blk0, const char* __restrict__ blk1,
    const char* __restrict__ aux0, const char* __restrict__ aux1, int kv_slot, int slot0,
    int row_base, uint32_t w0, uint32_t w1, const uint16_t* s_lut, int lane) {
    const auto* const sc0_ptr = reinterpret_cast<const uint16_t*>(blk0 + 512) + slot0;
    const auto* const sc1_ptr =
        (HeadDim == 256) ? (reinterpret_cast<const uint16_t*>(blk1 + 512) + slot0) : nullptr;
    const uint16_t sc0_lane = (lane < 4) ? gqa_pdl_ldg<Pdl>(sc0_ptr + lane) : 0u;
    uint16_t sc1_lane = 0u;
    if constexpr (HeadDim == 256) {
        sc1_lane = (lane < 4) ? gqa_pdl_ldg<Pdl>(sc1_ptr + lane) : 0u;
    }
    float mu0[4];
    float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    decode_seal_half_aux(aux0, kv_slot, lane, mu0);
    if constexpr (HeadDim == 256) {
        decode_seal_half_aux(aux1, kv_slot, lane, mu1);
    } else {
        (void)blk1;
        (void)aux1;
        (void)w1;
    }
    const int wi0 = lane >> 2;
    const int wi1 = (wi0 + 1) & 7;
    const int rel0 = (lane & 3) * 8;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int base_lane = r * 8;
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + wi0);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + wi1);
        const float sc0 =
            bf16_bits_to_f32(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, sc0_lane, r)));
        float x0[4];
        float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t b0 = 0u, b1 = 0u;
        float sc1 = 0.0f;
        if constexpr (HeadDim == 256) {
            b0 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + wi0);
            b1 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + wi1);
            sc1 = bf16_bits_to_f32(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, sc1_lane, r)));
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t w10_0 = extract_w10<2>(a0, a1, 0u, rel0 + 2 * e);
            x0[e] = fmaf(sc0, __half2float(__ushort_as_half(read_seal_lut(s_lut, w10_0))), mu0[e]);
            if constexpr (HeadDim == 256) {
                const uint32_t w10_1 = extract_w10<2>(b0, b1, 0u, rel0 + 2 * e);
                x1[e] = fmaf(sc1, __half2float(__ushort_as_half(read_seal_lut(s_lut, w10_1))),
                             mu1[e]);
            }
        }
        gqa_tc_store_f32x8_f16<HeadDim>(s_dst, row_base + r, x0, x1, lane);
    }
}

template <class Tag, int HeadDim = k_gqa_head_dim, bool HasResTable = false>
__device__ __forceinline__ void stage_tc_coop_kv_cta(
    uint16_t* s_k, uint16_t* s_v, const int* __restrict__ s_tok, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
    const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win, int kv_heads, int g,
    int boundary, const uint16_t* s_lut, int tid, int warp, int lane,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0,
    const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const k_ptr = static_cast<const uint8_t*>(k_cache);
        const auto* const v_ptr = static_cast<const uint8_t*>(v_cache);
        const auto* const a_ptr = static_cast<const float2*>(aux_cache);
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * k_d16; idx += k_tc_nt) {
            const int row = idx / k_d16;
            const int c = idx % k_d16;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            float2 sc = make_float2(0.0f, 0.0f);
            if (tok >= 0) {
                const int ptok = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                              res_table_pages, tok);
                if (!HasResTable || ptok >= 0) {
                    const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                    const std::size_t off = tok_h * HeadDim + c * 16;
                    rk = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                    rv = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
                    sc = __ldg(a_ptr + tok_h);
                }
            }
            gqa_tc_store_fp8x16_f16<HeadDim>(s_k, row, c, rk, sc.x);
            gqa_tc_store_fp8x16_f16<HeadDim>(s_v, row, c, rv, sc.y);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const k_ptr = static_cast<const uint8_t*>(k_cache);
        const auto* const v_ptr = static_cast<const uint8_t*>(v_cache);
        const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * k_d16; idx += k_tc_nt) {
            const int row = idx / k_d16;
            const int c = idx % k_d16;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sk = 0u;
            uint16_t sv = 0u;
            if (tok >= 0) {
                const int ptok = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                              res_table_pages, tok);
                if (!HasResTable || ptok >= 0) {
                    const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                    const std::size_t off = tok_h * HeadDim + c * 16;
                    const std::size_t a_off = tok_h * (2 * k_i8_grps) + (c >> 1);
                    rk = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                    rv = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
                    sk = __ldg(a_ptr + a_off);
                    sv = __ldg(a_ptr + a_off + k_i8_grps);
                }
            }
            gqa_tc_store_i8x16_f16<HeadDim>(s_k, row, c, rk, sk);
            gqa_tc_store_i8x16_f16<HeadDim>(s_v, row, c, rv, sv);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)k_sink;
        (void)v_sink;
        (void)boundary;
        (void)s_lut;
        (void)tid;
        const auto* const k_ptr = static_cast<const uint16_t*>(k_cache);
        const auto* const v_ptr = static_cast<const uint16_t*>(v_cache);
        const auto* const k_ov = static_cast<const uint16_t*>(k_win);
        const auto* const v_ov = static_cast<const uint16_t*>(v_win);
        const int row_base = warp * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if constexpr (HeadDim == 256) {
                uint4 rk = make_uint4(0u, 0u, 0u, 0u);
                uint4 rv = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) {
                    const bool from_ov =
                        ((tok & k_gqa_ring_overlay_bit) != 0) && k_ov != nullptr && v_ov != nullptr;
                    const int ptok =
                        from_ov ? (tok & ~k_gqa_ring_overlay_bit)
                                : gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                               res_table_pages, tok);
                    if (!HasResTable || ptok >= 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(ptok) * kv_heads + g) * HeadDim + lane * 8;
                        rk = __ldg(reinterpret_cast<const uint4*>((from_ov ? k_ov : k_ptr) + off));
                        rv = __ldg(reinterpret_cast<const uint4*>((from_ov ? v_ov : v_ptr) + off));
                    }
                }
                *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_dch>(row, lane)) = rk;
                gqa_tc_store_bf16x8_as_f16<256>(s_v, row, lane, rv);
            } else {
                uint2 rk = make_uint2(0u, 0u);
                uint2 rv = make_uint2(0u, 0u);
                if (tok >= 0) {
                    const bool from_ov =
                        ((tok & k_gqa_ring_overlay_bit) != 0) && k_ov != nullptr && v_ov != nullptr;
                    const int ptok =
                        from_ov ? (tok & ~k_gqa_ring_overlay_bit)
                                : gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                               res_table_pages, tok);
                    if (!HasResTable || ptok >= 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(ptok) * kv_heads + g) * HeadDim + lane * 4;
                        rk = __ldg(reinterpret_cast<const uint2*>((from_ov ? k_ov : k_ptr) + off));
                        rv = __ldg(reinterpret_cast<const uint2*>((from_ov ? v_ov : v_ptr) + off));
                    }
                }
                const int c0 = lane >> 1;
                const int h0 = (lane & 1) << 2;
                *reinterpret_cast<uint2*>(s_k + swizzle_chunk<k_dch>(row, c0) + h0) = rk;
                *reinterpret_cast<uint2*>(s_v + swizzle_chunk<k_dch>(row, c0) + h0) =
                    make_uint2(bf16x2_to_f16x2_clamped(rv.x), bf16x2_to_f16x2_clamped(rv.y));
            }
        }
    } else {
        (void)tid;
        const int row_base = warp * 4;
        if constexpr (Tag::k_bk == 2 && Tag::k_bv == 2) {
            const int t0 = s_tok[row_base + 0];
            const int t1 = s_tok[row_base + 1];
            const int t2 = s_tok[row_base + 2];
            const int t3 = s_tok[row_base + 3];
            if (t0 >= k_seal_sink && t0 < boundary && t1 == t0 + 1 && t2 == t0 + 2 &&
                t3 == t0 + 3 && (t0 & 15) <= 12) {
                constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(2 * 256 + 32);
                const int phys_bi = gqa_map_block(block_table, max_pages, t0 >> 4);
                const int slot0 = t0 & 15;
                const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_halves;
                const char* const k0 = static_cast<const char*>(k_cache) + hb0 * k_blk_bytes;
                const char* const k1 = (HeadDim == 256) ? (k0 + k_blk_bytes) : nullptr;
                const char* const v0 = static_cast<const char*>(v_cache) + hb0 * k_blk_bytes;
                const char* const v1 = (HeadDim == 256) ? (v0 + k_blk_bytes) : nullptr;
                const char* const a0 = static_cast<const char*>(aux_cache) + hb0 * k_seal_aux_bytes;
                const char* const a1 = (HeadDim == 256) ? (a0 + k_seal_aux_bytes) : nullptr;
                const uint32_t wk0 =
                    __ldg(reinterpret_cast<const uint32_t*>(k0 + slot0 * 32) + lane);
                const uint32_t wk1 =
                    (HeadDim == 256)
                        ? __ldg(reinterpret_cast<const uint32_t*>(k1 + slot0 * 32) + lane)
                        : 0u;
                stage_tc_coop_seal2_quad_kv<HeadDim, false>(s_k, k0, k1, a0, a1, 0, slot0, row_base,
                                                            wk0, wk1, s_lut, lane);
                const uint32_t wv0 =
                    __ldg(reinterpret_cast<const uint32_t*>(v0 + slot0 * 32) + lane);
                const uint32_t wv1 =
                    (HeadDim == 256)
                        ? __ldg(reinterpret_cast<const uint32_t*>(v1 + slot0 * 32) + lane)
                        : 0u;
                stage_tc_coop_seal2_quad_kv<HeadDim, false>(s_v, v0, v1, a0, a1, 1, slot0, row_base,
                                                            wv0, wv1, s_lut, lane);
                return;
            }
        }
        constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
        constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
        const auto* const kc = static_cast<const char*>(k_cache);
        const auto* const vc = static_cast<const char*>(v_cache);
        const auto* const ac = static_cast<const char*>(aux_cache);
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if (tok < 0) {
                gqa_tc_store_zero_row<HeadDim>(s_k, row, lane);
                gqa_tc_store_zero_row<HeadDim>(s_v, row, lane);
            } else if (tok < k_seal_sink || tok >= boundary) {
                const bool is_sink = tok < k_seal_sink;
                const std::size_t base =
                    is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * HeadDim
                            : (static_cast<std::size_t>(g) * k_seal_ring +
                               ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                                  HeadDim;
                const auto* const ks = static_cast<const uint16_t*>(is_sink ? k_sink : k_win) + base;
                const auto* const vs = static_cast<const uint16_t*>(is_sink ? v_sink : v_win) + base;
                if constexpr (HeadDim == 256) {
                    const uint4 rk = __ldg(reinterpret_cast<const uint4*>(ks + 8 * lane));
                    const uint4 rv = __ldg(reinterpret_cast<const uint4*>(vs + 8 * lane));
                    gqa_tc_store_bf16x8_as_f16<256>(s_k, row, lane, rk);
                    gqa_tc_store_bf16x8_as_f16<256>(s_v, row, lane, rv);
                } else {
                    const uint2 rk = __ldg(reinterpret_cast<const uint2*>(ks + 4 * lane));
                    const uint2 rv = __ldg(reinterpret_cast<const uint2*>(vs + 4 * lane));
                    const int c0 = lane >> 1;
                    const int h0 = (lane & 1) << 2;
                    *reinterpret_cast<uint2*>(s_k + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rk.x), bf16x2_to_f16x2_clamped(rk.y));
                    *reinterpret_cast<uint2*>(s_v + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rv.x), bf16x2_to_f16x2_clamped(rv.y));
                }
            } else {
                const int phys_bi = gqa_map_block(block_table, max_pages, tok >> 4);
                const int slot = tok & 15;
                const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_halves;
                float x0[4];
                float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                decode_seal_half_token<Tag::k_bk, false>(
                    kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0, slot, s_lut, lane, x0);
                if constexpr (HeadDim == 256) {
                    decode_seal_half_token<Tag::k_bk, false>(kc + (hb0 + 1) * k_kb,
                                                             ac + (hb0 + 1) * k_seal_aux_bytes, 0,
                                                             slot, s_lut, lane, x1);
                }
                gqa_tc_store_f32x8_f16<HeadDim>(s_k, row, x0, x1, lane);
                decode_seal_half_token<Tag::k_bv, false>(
                    vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1, slot, s_lut, lane, x0);
                if constexpr (HeadDim == 256) {
                    decode_seal_half_token<Tag::k_bv, false>(vc + (hb0 + 1) * k_vb,
                                                             ac + (hb0 + 1) * k_seal_aux_bytes, 1,
                                                             slot, s_lut, lane, x1);
                }
                gqa_tc_store_f32x8_f16<HeadDim>(s_v, row, x0, x1, lane);
            }
        }
    }
}

template <class Tag, bool IsV, int HeadDim = k_gqa_head_dim, bool HasResTable = false>
__device__ __forceinline__ void issue_tc_dense_kv_async(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ win, int kv_heads,
    int g, int t0, int s_hi, int tid, const int32_t* __restrict__ block_table = nullptr,
    int max_pages = 0, bool ring_mode = false, int64_t p0 = 0, int window = 0,
    const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const auto* const ptr = static_cast<const uint16_t*>(cache);
        const auto* const ov_ptr =
            (ring_mode && win != nullptr) ? static_cast<const uint16_t*>(win) : nullptr;
        const int p0_i = static_cast<int>(p0);
#pragma unroll
        for (int u = 0; u < (k_dm_tile * k_dch) / k_dm_nt; ++u) {
            const int id = tid + u * k_dm_nt;
            const int row = id / k_dch;
            const int c = id % k_dch;
            const int tok = t0 + row;
            bool valid = (tok >= 0 && tok < s_hi);
            const bool from_ov = valid && (ov_ptr != nullptr && tok >= p0_i);
            int ptok = 0;
            if (valid) {
                ptok = from_ov ? (tok - p0_i)
                               : (ring_mode ? (tok % window)
                                            : gqa_map_tok_res<HasResTable>(block_table, max_pages,
                                                                           res_table,
                                                                           res_table_pages, tok));
                if (HasResTable && !from_ov && !ring_mode && ptok < 0) valid = false;
            }
            const uint16_t* const src =
                valid ? ((from_ov ? ov_ptr : ptr) +
                         (static_cast<std::size_t>(ptok) * kv_heads + g) * HeadDim + c * 8)
                      : ptr;
            cp_async16(dst + swizzle_chunk<k_dch>(row, c), src, valid ? 16 : 0);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8 || Tag::k_kind == GqaKvKind::int8) {
        (void)win;
        (void)ring_mode;
        (void)p0;
        (void)window;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        if (tid < k_dm_tile * k_d16) {
            const int row = tid / k_d16;
            const int c = tid % k_d16;
            const int tok = t0 + row;
            bool valid = (tok >= 0 && tok < s_hi);
            const uint8_t* src = ptr;
            if (valid) {
                const int ptok = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                              res_table_pages, tok);
                if (!HasResTable || ptok >= 0) {
                    const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                    src = ptr + tok_h * HeadDim + c * 16;
                } else {
                    valid = false;
                }
            }
            cp_async16(reinterpret_cast<uint8_t*>(dst) + tid * 16, src, valid ? 16 : 0);
        }
    }
}

template <class Tag, bool IsV, int HeadDim = k_gqa_head_dim, bool HasResTable = false>
__device__ __forceinline__ void unpack_tc_dense_kv_smem(
    uint16_t* dst, const void* __restrict__ aux_cache, int kv_heads, int g, int t0, int s_hi,
    int tid, const int32_t* __restrict__ block_table = nullptr, int max_pages = 0,
    const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const auto* const a_ptr = static_cast<const float2*>(aux_cache);
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        float sc = 0.0f;
        const bool active = (tid < k_dm_tile * k_d16);
        const int row = tid / k_d16;
        const int c = tid % k_d16;
        if (active) {
            raw = *(reinterpret_cast<const uint4*>(dst) + tid);
            const int tok = t0 + row;
            if (tok >= 0 && tok < s_hi) {
                const int ptok = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                              res_table_pages, tok);
                if (!HasResTable || ptok >= 0) {
                    const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                    const float2 s2 = __ldg(a_ptr + tok_h);
                    sc = IsV ? s2.y : s2.x;
                }
            }
        }
        __syncthreads();
        if (active) gqa_tc_store_fp8x16_f16<HeadDim>(dst, row, c, raw, sc);
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sc = 0u;
        const bool active = (tid < k_dm_tile * k_d16);
        const int row = tid / k_d16;
        const int c = tid % k_d16;
        if (active) {
            raw = *(reinterpret_cast<const uint4*>(dst) + tid);
            const int tok = t0 + row;
            if (tok >= 0 && tok < s_hi) {
                const int ptok = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table,
                                                              res_table_pages, tok);
                if (!HasResTable || ptok >= 0) {
                    const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                    sc = __ldg(a_ptr + tok_h * (2 * k_i8_grps) + (IsV ? k_i8_grps : 0) + (c >> 1));
                }
            }
        }
        __syncthreads();
        if (active) gqa_tc_store_i8x16_f16<HeadDim>(dst, row, c, raw, sc);
    } else {
        if constexpr (Tag::k_kind == GqaKvKind::bf16 && IsV) {
            convert_tc_dense_v_bf16_to_f16_smem<HeadDim>(dst, tid);
        } else {
            (void)dst;
            (void)tid;
        }
        (void)aux_cache;
        (void)kv_heads;
        (void)g;
        (void)t0;
        (void)s_hi;
        (void)block_table;
        (void)max_pages;
        (void)res_table;
        (void)res_table_pages;
    }
}

template <class Tag, bool IsV, int HeadDim = k_gqa_head_dim>
__device__ __forceinline__ void stage_tc_dense_seal_kv_cta(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int t0,
    int s_hi, int boundary, const uint16_t* s_lut, int warp, int lane,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    int cached_bi = -1;
    float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int step = 0; step < k_dm_tile / k_dm_nw; ++step) {
        const int row = step * k_dm_nw + warp;
        const int tok = (t0 + row < s_hi) ? (t0 + row) : -1;
        gqa_tc_load_seal_row<Tag, IsV, HeadDim>(dst, row, cache, aux_cache, sink, win, kv_heads, g,
                                                tok, boundary, s_lut, lane, cached_bi, mu0, mu1,
                                                block_table, max_pages);
    }
}

void launch_gqa_decode_tc_dense_m(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                                  float scale_log2e, cudaStream_t stream);
void launch_gqa_decode_tc_coop(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                               float scale_log2e, cudaStream_t stream);

}  // namespace seppia::kernels::attn::detail
