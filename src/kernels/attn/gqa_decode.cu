#include "kernels/attn/gqa_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pack_nw = 4;
constexpr int k_pack_nt = k_pack_nw * 32;
constexpr int k_seal_batch_layers = 16;
constexpr int k_part_stride = k_gqa_d + 4;

constexpr int k_tc_nw = 4;
constexpr int k_tc_nt = k_tc_nw * 32;
constexpr int k_tc_tile = 16;

constexpr int k_dm_nw = 8;
constexpr int k_dm_nt = k_dm_nw * 32;
constexpr int k_dm_tile = 16;
constexpr int k_direct_short_cutoff = 256;

__device__ __forceinline__ bool tree_tok_visible(int tok, int64_t p0, int mi,
                                                 const uint8_t* __restrict__ tree_attn_mask) {
    if (tok < static_cast<int>(p0)) return true;
    const int j = tok - static_cast<int>(p0);
    if (tree_attn_mask == nullptr) return j <= mi;
    return (j >= 0 && j < k_max_tree_nodes) && (((tree_attn_mask[mi] >> j) & 1u) != 0u);
}

template <class ElemT>
__global__ void __launch_bounds__(256)
gqa_compact_kv_kernel(GqaCompactKv args, const TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (layer >= args.layers || g >= args.shape.kv_heads || d >= k_gqa_d) return;

    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    const int kv_heads = args.shape.kv_heads;
    auto* const kc = static_cast<ElemT*>(args.k_cache[layer]);
    auto* const vc = static_cast<ElemT*>(args.v_cache[layer]);
    for (int i = 1; i < n; ++i) {
        const int src_tok = static_cast<int>(commit_dev->path[i]);
        if (src_tok == i) continue;
        const std::size_t src_off =
            (static_cast<std::size_t>(p0 + src_tok) * kv_heads + g) * k_gqa_d + d;
        const std::size_t dst_off =
            (static_cast<std::size_t>(p0 + i) * kv_heads + g) * k_gqa_d + d;
        kc[dst_off] = kc[src_off];
        vc[dst_off] = vc[src_off];
    }
}

template <class Tag>
__device__ __forceinline__ void load_gqa_kv_reg_short(const void* __restrict__ k_cache,
                                                      const void* __restrict__ v_cache,
                                                      const void* __restrict__ k_sink,
                                                      const void* __restrict__ v_sink,
                                                      const void* __restrict__ k_win,
                                                      const void* __restrict__ v_win, int kv_heads,
                                                      int g, int tok, int lane, float (&k0)[4],
                                                      float (&k1)[4], float (&v0)[4],
                                                      float (&v1)[4]) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const std::size_t base = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint16_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint16_t*>(v_cache) + base;
        load_bf16x4(kc + 4 * lane, k0);
        load_bf16x4(kc + 128 + 4 * lane, k1);
        load_bf16x4(vc + 4 * lane, v0);
        load_bf16x4(vc + 128 + 4 * lane, v1);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const std::size_t base = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base = (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base = (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(kw + 128 + 4 * lane, k1);
            load_bf16x4(vw + 4 * lane, v0);
            load_bf16x4(vw + 128 + 4 * lane, v1);
        }
    }
}

__device__ __forceinline__ void online_softmax_step(const float (&q0)[4], const float (&q1)[4],
                                                    const float (&k0)[4], const float (&k1)[4],
                                                    const float (&v0)[4], const float (&v1)[4],
                                                    float scale_log2e, float& m, float& l,
                                                    float (&a0)[4], float (&a1)[4]) {
    float d = fmaf(q0[0], k0[0], fmaf(q0[1], k0[1], fmaf(q0[2], k0[2], q0[3] * k0[3])));
    d = fmaf(q1[0], k1[0], fmaf(q1[1], k1[1], fmaf(q1[2], k1[2], fmaf(q1[3], k1[3], d))));
    const float s = warp_reduce_sum(d) * scale_log2e;
    const float m_new = fmaxf(m, s);
    const float alpha = (m == k_neg_init) ? 0.0f : ex2_approx_ftz(m - m_new);
    const float p = ex2_approx_ftz(s - m_new);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        a0[e] = fmaf(alpha, a0[e], p * v0[e]);
        a1[e] = fmaf(alpha, a1[e], p * v1[e]);
    }
    l = fmaf(alpha, l, p);
    m = m_new;
}

template <int Nw, bool IsSeal>
__device__ __forceinline__ void merge_warps_and_store(const float* __restrict__ s_o,
                                                      const float* __restrict__ s_m,
                                                      const float* __restrict__ s_l,
                                                      const uint16_t* __restrict__ gate,
                                                      int gate_head_stride, int gate_row_stride,
                                                      int mi, int hq, int q_heads,
                                                      uint16_t* __restrict__ out, int lane) {
    float m_all = k_neg_init;
#pragma unroll
    for (int w = 0; w < Nw; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < Nw; ++w) {
        const float lw = s_l[w];
        if (lw <= 0.0f) continue;
        const float aw = ex2_approx_ftz(s_m[w] - m_all);
        l_all += lw * aw;
        const float* const pw = s_o + w * k_gqa_d;
        const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
        const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
        o0[0] = fmaf(aw, f0.x, o0[0]);
        o0[1] = fmaf(aw, f0.y, o0[1]);
        o0[2] = fmaf(aw, f0.z, o0[2]);
        o0[3] = fmaf(aw, f0.w, o0[3]);
        o1[0] = fmaf(aw, f1.x, o1[0]);
        o1[1] = fmaf(aw, f1.y, o1[1]);
        o1[2] = fmaf(aw, f1.z, o1[2]);
        o1[3] = fmaf(aw, f1.w, o1[3]);
    }
    const float inv_l = l_all > 0.0f ? __fdividef(1.0f, l_all) : 0.0f;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr = out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
    gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
}

__device__ __forceinline__ void pairwise_mean_16_strided(const uint16_t* rows_16, int row_stride,
                                                         int lane, float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * row_stride + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * row_stride + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * row_stride + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * row_stride + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct GqaPackBlockSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * 128 * 2;
    static constexpr int k_vit_off = k_mu_off + 128 * 4;
    static constexpr int k_bytes = k_vit_off + k_pack_nw * ViterbiWarpSmem<B>::k_bytes;
};

template <bool IsSeal>
struct GqaTcSplitSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = 8 * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_tc_nw * k_tc_tile * k_gqa_d * 2;
    static constexpr int k_tok_off = k_kv_off + k_kv_bytes;
    static constexpr int k_tok_bytes = k_tc_nw * k_tc_tile * 4;
    static constexpr int k_lut_off = k_tok_off + k_tok_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<0>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaTcSplitSmem<true>::k_bytes <= 49152);
static_assert(GqaTcSplitSmem<false>::k_kv_bytes == k_tc_nw * 8 * k_gqa_d * 4);

template <bool IsSeal>
struct GqaTcDenseMSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_gqa_max_m * 8 * k_gqa_d * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = k_dm_tile * k_gqa_d * 2;
    static constexpr int k_v_off = IsSeal ? k_k_off : (k_k_off + k_k_bytes);
    static constexpr int k_v_bytes = IsSeal ? 0 : (k_dm_tile * k_gqa_d * 2);
    static constexpr int k_lut_off = k_k_off + k_k_bytes + k_v_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<0>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaTcDenseMSmem<false>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<true>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<false>::k_q_bytes >= k_dm_nw * 2 * k_gqa_d * 4);

__global__ void __launch_bounds__(256)
pack_gqa_bf16_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                     int tokens, int kv_heads, int64_t pos0_val,
                     const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_dst,
                     uint16_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
    *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
}

template <int WarpsPerCta>
__global__ void __launch_bounds__(WarpsPerCta * 32)
pack_gqa_fp8_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                    int tokens, int kv_heads, int64_t pos0_val,
                    const int64_t* __restrict__ pos_dev, uint8_t* __restrict__ k_dst,
                    uint8_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    float k0[4], k1[4], v0[4], v1[4];
    load_bf16x4(k_src + src_off + 4 * lane, k0);
    load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
    load_bf16x4(v_src + src_off + 4 * lane, v0);
    load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);

    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
}

template <int B>
__global__ void __launch_bounds__(k_pack_nt, B == 2 ? 4 : 2)
pack_gqa_seal_blocks_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ k_win,
                            const uint16_t* __restrict__ v_src, const uint16_t* __restrict__ v_win,
                            int kv_heads, int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                            char* __restrict__ k_cache, char* __restrict__ v_cache,
                            char* __restrict__ aux_cache) {
    using S = GqaPackBlockSmem<B>;
    constexpr int k_b2_smem_rows = 80;
    constexpr int k_b2_warp_bytes = seal_viterbi_b2_smem_bytes<k_b2_smem_rows>();
    static_assert(B != 2 || k_pack_nw * k_b2_warp_bytes >= k_seal_blk * 128 * 2 + 128 * 4);
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);

    extern __shared__ __align__(16) char smc[];
    const int total_items = n_blocks * kv_heads * k_gqa_halves;
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= total_items) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;

    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int64_t bi = b_start + (tmp / kv_heads);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    auto* const s_mu = reinterpret_cast<float*>(smc + S::k_mu_off);

    auto load_slot = [&](int slot) -> uint2 {
        const int64_t t = bi * k_seal_blk + slot;
        uint2 u;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            u = *reinterpret_cast<const uint2*>(
                win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d +
                            h * 128 + 4 * lane,
                        x);
            rotate_seal(x, lane);
            u = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        }
        *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
        return u;
    };

    uint2 r0{}, r1{}, r2{}, r3{};
    if constexpr (B == 2) {
        // Keep each warp's 4 rows in scalar registers (0 stack frame) so s_rows aliases vit_smem.
        r0 = load_slot(warp + 0);
        r1 = load_slot(warp + 4);
        r2 = load_slot(warp + 8);
        r3 = load_slot(warp + 12);
    } else {
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) (void)load_slot(slot);
    }
    __syncthreads();

    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16_strided(s_rows, 128, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        write_bms_aux(aux_cache + hb * k_seal_aux_bytes, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const blk = cache + hb * k_blk_bytes;
    if constexpr (B == 2) {
        __syncthreads();
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        char* const vit_smem = smc + warp * k_b2_warp_bytes;
#pragma unroll 1
        for (int si = 0; si < 4; ++si) {
            const uint2 ru = (si == 0) ? r0 : ((si == 1) ? r1 : ((si == 2) ? r2 : r3));
            const int slot = warp + si * 4;
            const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
            float x[4] = {fa.x, fa.y, fb.x, fb.y};
            float z[4];
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * 32);
            seal_viterbi_warp_b2<k_b2_smem_rows>(z, cb_f, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + 512)[slot] = a_bf16;
        }
    } else {
        char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
            seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
        }
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_seal_tail_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          int tokens, int kv_heads, int64_t pos0_val,
                          const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_sink,
                          uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                          uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;

    const int64_t pos0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);

    const int total_items = (sink_n + ring_n) * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok_idx = tmp / kv_heads;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));

    const std::size_t src_off =
        (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (is_sink) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_gqa_d +
            h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

struct GqaSealStepParams {
    const int64_t* pos;
    int m;
    int kv_base;
    int count;
    int kv_heads;
    void* cache[2][k_seal_batch_layers];
    void* aux[k_seal_batch_layers];
    const void* win[2][k_seal_batch_layers];
};

template <int B>
__global__ void __launch_bounds__(k_pack_nt, B == 2 ? 2 : 1) gqa_seal_step_kernel(const GqaSealStepParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int64_t p0 = *p.pos;
    if (p0 - k_seal_delta + p.m - 1 < k_seal_sink) return;

    const int kv_idx = static_cast<int>(blockIdx.y);
    const int kv = p.kv_base + kv_idx;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * k_pack_nw + warp;
    const int gh_count = p.kv_heads * k_gqa_halves;
    const int total = p.m * p.count * gh_count;
    if (item >= total) return;

    const int gh = item % gh_count;
    const int h = gh % k_gqa_halves;
    const int g = gh / k_gqa_halves;
    const int tmp = item / gh_count;
    const int li = tmp % p.count;
    const int k = tmp / p.count;

    const int64_t t = p0 - k_seal_delta + k;
    if (t < k_seal_sink) return;

    const int64_t bi = t >> 4;
    const int slot = static_cast<int>(t & 15);
    const int rbase = static_cast<int>((bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1));
    const auto* const win_blk =
        static_cast<const uint16_t*>(p.win[kv_idx][li]) +
        (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_gqa_d + h * 128;

    float mu[4], mu_hat[4];
    pairwise_mean_16_strided(win_blk, k_gqa_d, lane, mu);
    uint16_t m_bf16 = 0u;
    uint16_t u_pack = 0u;
    quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);

    const std::size_t hb = (static_cast<std::size_t>(bi) * p.kv_heads + g) * k_gqa_halves + h;
    if (slot == 0) {
        write_bms_aux(static_cast<char*>(p.aux[li]) + hb * k_seal_aux_bytes, kv, u_pack, m_bf16,
                      lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_gqa_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[kv_idx][li]) + hb * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    char* const vit_smem = smc + warp * ViterbiWarpSmem<B>::k_bytes;
    seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

template <bool IsSeal>
__device__ __forceinline__ void gqa_emit_out_or_partial(
    int splits, int sp, int mi, int hq, int q_heads, const uint16_t* __restrict__ gate,
    int gate_head_stride, int gate_row_stride, float* __restrict__ partials,
    uint16_t* __restrict__ out, float (&o0)[4], float (&o1)[4], float m_val, float l_val,
    int lane) {
    if (splits == 1) {
        const float inv_l = l_val > 0.0f ? __fdividef(1.0f, l_val) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                               static_cast<std::size_t>(hq) * gate_head_stride)
                            : nullptr;
        uint16_t* const out_ptr = out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    } else {
        float* const p_row =
            partials + (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
        *reinterpret_cast<float4*>(p_row + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(o1[0], o1[1], o1[2], o1[3]);
        if (lane == 0) {
            p_row[k_gqa_d] = (l_val > 0.0f) ? m_val : k_neg_init;
            p_row[k_gqa_d + 1] = l_val;
        }
    }
}

template <class Tag>
__device__ __forceinline__ void gqa_tc_stage_q_row(uint16_t* s_q, int r, int q_local, int gqa,
                                                   int g, int mi, int q_heads,
                                                   const uint16_t* __restrict__ q, int lane) {
    if (q_local < gqa) {
        const int hq = g * gqa + q_local;
        const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        if constexpr (Tag::k_is_seal) {
            gqa_tc_stage_seal_q_row(s_q, r, q + q_off, lane);
        } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
            gqa_tc_stage_bf16_q_row_as_f16(s_q, r, q + q_off, lane);
        } else {
            cp_async16(s_q + swizzle_chunk<k_gqa_tc_dch>(r, lane), q + q_off + lane * 8);
        }
    } else {
        gqa_tc_store_zero_row(s_q, r, lane);
    }
}

template <class Tag>
__device__ __forceinline__ void gqa_tc_qk_score(const uint16_t* s_k, const uint16_t* s_q,
                                                int lane, float (&s)[4]) {
    s[0] = s[1] = s[2] = s[3] = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < k_gqa_tc_dch / 2; ++kk) {
        uint32_t ka[4];
        ldmatrix_x4(ka, s_k + swizzle_chunk<k_gqa_tc_dch>(lane & 15, kk * 2 + (lane >> 4)));
        uint32_t qb[2];
        ldmatrix_x2(qb, s_q + swizzle_chunk<k_gqa_tc_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
        } else {
            mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
        }
    }
}

__device__ __forceinline__ void gqa_tc_softmax_step(float (&s)[4], bool v0, bool v1,
                                                    float scale_log2e, float& m0, float& m1,
                                                    float& l0, float& l1,
                                                    float (&o)[k_gqa_d / 16][4], uint32_t& pb0,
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
    l0 *= a0;
    l1 *= a1;
    if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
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
    l0 += p0_v + p2_v;
    l1 += p1_v + p3_v;
    pb0 = movmatrix_x1(pack_f16x2(p0_v, p1_v));
    pb1 = movmatrix_x1(pack_f16x2(p2_v, p3_v));
}

template <bool ConvertBf16>
__device__ __forceinline__ void gqa_tc_accum_v(const uint16_t* s_v, uint32_t pb0, uint32_t pb1,
                                               int lane, float (&o)[k_gqa_d / 16][4]) {
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        uint32_t va[4];
        ldmatrix_x4_trans(
            va, s_v + swizzle_chunk<k_gqa_tc_dch>((lane & 7) + ((lane >> 4) << 3),
                                                  dt * 2 + ((lane >> 3) & 1)));
        if constexpr (ConvertBf16) {
            va[0] = bf16x2_to_f16x2_clamped(va[0]);
            va[1] = bf16x2_to_f16x2_clamped(va[1]);
            va[2] = bf16x2_to_f16x2_clamped(va[2]);
            va[3] = bf16x2_to_f16x2_clamped(va[3]);
        }
        mma_m16n8k16_f16(o[dt], va, pb0, pb1);
    }
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_tc_split_kv_warp(
    uint16_t* dst, const int* __restrict__ s_tok_w, const void* __restrict__ cache,
    const void* __restrict__ aux_cache, const void* __restrict__ sink,
    const void* __restrict__ win, int kv_heads, int g, int boundary,
    const uint16_t* __restrict__ lut, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int row = 0; row < k_tc_tile; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = tok >= 0 ? tok : 0;
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_gqa_tc_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const int c = lane & 15;
        const int half = lane >> 4;
#pragma unroll
        for (int row_base = 0; row_base < k_tc_tile; row_base += 2) {
            const int row = row_base + half;
            const int tok = s_tok_w[row];
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16));
            }
            gqa_tc_store_fp8x16_f16(dst, row, c, raw);
        }
    } else {
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int row = 0; row < k_tc_tile; ++row) {
            gqa_tc_load_seal_row<Tag, IsV, 0>(dst, row, cache, aux_cache, sink, win, kv_heads, g,
                                              s_tok_w[row], boundary, lut, lane, cached_bi, mu0,
                                              mu1);
        }
    }
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_tc_dense_kv_cta(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int t0,
    int s_hi, int boundary, const uint16_t* __restrict__ lut, int tid, int warp, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
        if constexpr (IsV) {
#pragma unroll
            for (int u = 0; u < (k_dm_tile * k_gqa_tc_dch) / k_dm_nt; ++u) {
                const int id = tid + u * k_dm_nt;
                const int row = id >> 5;
                const int c = id & 31;
                const int tok = t0 + row;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (tok < s_hi) {
                    raw = __ldg(reinterpret_cast<const uint4*>(
                        ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 8));
                }
                gqa_tc_store_bf16x8_as_f16(dst, row, c, raw);
            }
        } else {
#pragma unroll
            for (int u = 0; u < (k_dm_tile * k_gqa_tc_dch) / k_dm_nt; ++u) {
                const int id = tid + u * k_dm_nt;
                const int row = id >> 5;
                const int c = id & 31;
                const int tok = t0 + row;
                const int bytes = tok < s_hi ? 16 : 0;
                const int t_safe = tok < s_hi ? tok : (s_hi - 1);
                const uint16_t* const src =
                    ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + c * 8;
                cp_async16(dst + swizzle_chunk<k_gqa_tc_dch>(row, c), src, bytes);
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const int row = tid >> 4;
        const int c = tid & 15;
        const int tok = t0 + row;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (tok < s_hi) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16));
        }
        gqa_tc_store_fp8x16_f16(dst, row, c, raw);
    } else {
        (void)tid;
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int step = 0; step < k_dm_tile / k_dm_nw; ++step) {
            const int row = step * k_dm_nw + warp;
            const int tok = (t0 + row < s_hi) ? (t0 + row) : -1;
            gqa_tc_load_seal_row<Tag, IsV, 0>(dst, row, cache, aux_cache, sink, win, kv_heads, g,
                                              tok, boundary, lut, lane, cached_bi, mu0, mu1);
        }
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_tc_nt, 2)
gqa_decode_tc_split_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                           int gate_head_stride, int gate_row_stride,
                           const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                           const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                           const void* __restrict__ v_sink, const void* __restrict__ k_win,
                           const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                           int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                           const int32_t* __restrict__ selected_blocks, int top_blocks,
                           int compress_ratio, int budget_tokens, float scale_log2e,
                           const uint8_t* __restrict__ tree_attn_mask,
                           float* __restrict__ partials, uint16_t* __restrict__ out) {
    using S = GqaTcSplitSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int mi = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int cache_len = static_cast<int>(p0 + m);
    if (splits >= 8 && cache_len <= k_direct_short_cutoff &&
        (selected_blocks == nullptr || top_blocks <= 0 || cache_len <= budget_tokens)) {
        const int q_local = q_group * 8 + sp;
        if (sp >= 8 || q_local >= gqa) return;
        const int hq = g * gqa + q_local;
        float q0[4], q1[4];
        const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mw = k_neg_init;
        float lw = 0.0f;
        for (int tok = warp; tok < ctx_len; tok += k_tc_nw) {
            if (!tree_tok_visible(tok, p0, mi, tree_attn_mask)) continue;
            float k0[4], k1[4], v0[4], v1[4];
            load_gqa_kv_reg_short<Tag>(k_cache, v_cache, k_sink, v_sink, k_win, v_win, kv_heads, g,
                                       tok, lane, k0, k1, v0, v1);
            online_softmax_step(q0, q1, k0, k1, v0, v1, scale_log2e, mw, lw, a0, a1);
        }
        auto* const s_o = reinterpret_cast<float*>(smc);
        auto* const s_m = s_o + k_tc_nw * k_gqa_d;
        auto* const s_l = s_m + k_tc_nw;
        *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 4 * lane) =
            make_float4(a0[0], a0[1], a0[2], a0[3]);
        *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 128 + 4 * lane) =
            make_float4(a1[0], a1[1], a1[2], a1[3]);
        if (lane == 0) {
            s_m[warp] = mw;
            s_l[warp] = lw;
        }
        __syncthreads();
        if (warp == 0) {
            merge_warps_and_store<k_tc_nw, Tag::k_is_seal>(s_o, s_m, s_l, gate, gate_head_stride,
                                                           gate_row_stride, mi, hq, q_heads, out,
                                                           lane);
        }
        return;
    }

    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_len > budget_tokens);
    const int n_pool_blocks =
        (tree_attn_mask != nullptr ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16) ? 1 : min(splits, (total_slots + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (tid < 8) {
            const int q_local = q_group * 8 + tid;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                float* const p_row =
                    partials +
                    (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
                p_row[k_gqa_d] = k_neg_init;
                p_row[k_gqa_d + 1] = 0.0f;
            }
        }
        return;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_tok = reinterpret_cast<int*>(smc + S::k_tok_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<0>(s_lut, tid, k_tc_nt);
        }
    }

    constexpr int k_scalar_cutoff = Tag::k_is_seal ? 256 : 128;
    if (total_slots <= k_scalar_cutoff) {
        if constexpr (Tag::k_is_seal) {
            if (boundary > k_seal_sink) __syncthreads();
        }
        auto* const s_kf = reinterpret_cast<float*>(smc);
        auto* const s_vf = s_kf + k_tc_nw * k_gqa_d;
        auto* const s_sc = s_vf + k_tc_nw * k_gqa_d;
        auto* const s_tk = reinterpret_cast<int32_t*>(s_sc + 8 * k_tc_nw);

        const int ql0 = q_group * 8 + warp * 2;
        const int ql1 = ql0 + 1;
        const bool act0 = (ql0 < gqa);
        const bool act1 = (ql1 < gqa);
        const int hq0 = g * gqa + ql0;
        const int hq1 = g * gqa + ql1;

        float q00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (act0) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq0) * k_gqa_d;
            load_bf16x4(q + q_off + 4 * lane, q00);
            load_bf16x4(q + q_off + 128 + 4 * lane, q01);
            if constexpr (Tag::k_is_seal) {
                rotate_seal(q00, lane);
                rotate_seal(q01, lane);
            }
        }
        if (act1) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq1) * k_gqa_d;
            load_bf16x4(q + q_off + 4 * lane, q10);
            load_bf16x4(q + q_off + 128 + 4 * lane, q11);
            if constexpr (Tag::k_is_seal) {
                rotate_seal(q10, lane);
                rotate_seal(q11, lane);
            }
        }

        const int sc_chunk = (total_slots + eff_splits - 1) / eff_splits;
        const int sc_lo = sp * sc_chunk;
        const int sc_hi = (sc_lo + sc_chunk < total_slots) ? (sc_lo + sc_chunk) : total_slots;
        const int32_t* const sel_row =
            is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

        float a00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mm0 = k_neg_init;
        float ll0 = 0.0f;
        float mm1 = k_neg_init;
        float ll1 = 0.0f;

        for (int base = sc_lo; base < sc_hi; base += k_tc_nw) {
            const int n_raw = (sc_hi - base < k_tc_nw) ? (sc_hi - base) : k_tc_nw;
            int n_tile = n_raw;
            if (is_sparse || tree_attn_mask != nullptr) {
                if (tid == 0) {
                    int cnt = 0;
                    for (int j = 0; j < n_raw; ++j) {
                        const int u = base + j;
                        int tok = -1;
                        if (is_sparse) {
                            if (u < sel_tokens) {
                                const int blk_id = sel_row[u / compress_ratio];
                                if (blk_id >= 0 && blk_id < n_pool_blocks) {
                                    tok = blk_id * compress_ratio + (u % compress_ratio);
                                }
                            } else {
                                tok = tail_start + (u - sel_tokens);
                            }
                        } else {
                            tok = u;
                        }
                        if (tok >= 0 && tok < ctx_len &&
                            tree_tok_visible(tok, p0, mi, tree_attn_mask)) {
                            s_tk[cnt++] = tok;
                        }
                    }
                    while (cnt < k_tc_nw) s_tk[cnt++] = -1;
                }
                __syncthreads();
                n_tile = 0;
                while (n_tile < n_raw && s_tk[n_tile] >= 0) ++n_tile;
            } else {
                if (tid < n_raw) s_tk[tid] = base + tid;
                __syncthreads();
            }

            if (n_tile > 0) {
                if (warp < n_tile) {
                    load_gqa_kv_token<Tag, 0>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win,
                                              v_win, kv_heads, g, s_tk[warp], boundary, s_lut, lane,
                                              s_kf + warp * k_gqa_d, s_vf + warp * k_gqa_d);
                }
                __syncthreads();
                if (act0) {
                    gqa_attend_tile(q00, q01, s_kf, s_vf, s_sc + (warp * 2 + 0) * k_tc_nw, n_tile,
                                    scale_log2e, lane, mm0, ll0, a00, a01);
                }
                if (act1) {
                    gqa_attend_tile(q10, q11, s_kf, s_vf, s_sc + (warp * 2 + 1) * k_tc_nw, n_tile,
                                    scale_log2e, lane, mm1, ll1, a10, a11);
                }
            }
            __syncthreads();
        }

        if (act0) {
            gqa_emit_out_or_partial<Tag::k_is_seal>(splits, sp, mi, hq0, q_heads, gate,
                                                    gate_head_stride, gate_row_stride, partials,
                                                    out, a00, a01, mm0, ll0, lane);
        }
        if (act1) {
            gqa_emit_out_or_partial<Tag::k_is_seal>(splits, sp, mi, hq1, q_heads, gate,
                                                    gate_head_stride, gate_row_stride, partials,
                                                    out, a10, a11, mm1, ll1, lane);
        }
        return;
    }

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_tc_nw + warp;
        gqa_tc_stage_q_row<Tag>(s_q, r, q_group * 8 + r, gqa, g, mi, q_heads, q, lane);
    }
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int chunk = (((total_slots + eff_splits - 1) / eff_splits) + 15) & ~15;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    uint16_t* const s_kv_w = s_kv + warp * k_tc_tile * k_gqa_d;
    int* const s_tok_w = s_tok + warp * k_tc_tile;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int slot_base = s_lo + warp * k_tc_tile; slot_base < s_hi;
         slot_base += k_tc_nw * k_tc_tile) {
        if (lane < k_tc_tile) {
            const int u = slot_base + lane;
            int tok = -1;
            if (u < s_hi) {
                if (is_sparse) {
                    if (u < sel_tokens) {
                        const int b_ord = u / compress_ratio;
                        const int b_rem = u - b_ord * compress_ratio;
                        const int blk = sel_row[b_ord];
                        if (blk >= 0 && blk < n_pool_blocks) {
                            tok = blk * compress_ratio + b_rem;
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= ctx_len) tok = -1;
                } else {
                    tok = u;
                }
                if (tok >= 0 && !tree_tok_visible(tok, p0, mi, tree_attn_mask)) tok = -1;
            }
            s_tok_w[lane] = tok;
        }
        __syncwarp();

        stage_tc_split_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                           kv_heads, g, boundary, s_lut, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncwarp();

        float s[4];
        gqa_tc_qk_score<Tag>(s_kv_w, s_q, lane, s);
        __syncwarp();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_tc_split_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                              kv_heads, g, boundary, s_lut, lane);
        }

        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        gqa_tc_softmax_step(s, s_tok_w[gid] >= 0, s_tok_w[gid + 8] >= 0, scale_log2e, m0, m1, l0,
                            l1, o, pb0, pb1);

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_tc_split_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                              kv_heads, g, boundary, s_lut, lane);
        }
        __syncwarp();

        gqa_tc_accum_v<Tag::k_kind == GqaKvKind::bf16>(s_kv_w, pb0, pb1, lane, o);
        __syncwarp();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(s_q);
    auto* const s_l = s_m + k_tc_nw * 8;
    auto* const s_o = reinterpret_cast<float*>(s_kv);
    if (gid == 0) {
        s_m[warp * 8 + t4 * 2 + 0] = m0;
        s_m[warp * 8 + t4 * 2 + 1] = m1;
        s_l[warp * 8 + t4 * 2 + 0] = l0;
        s_l[warp * 8 + t4 * 2 + 1] = l1;
    }
    float* const s_o_w = s_o + warp * 8 * k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid] = o[dt][0];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid] = o[dt][1];
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid + 8] = o[dt][2];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int r = warp * 2 + sub;
        const int q_local = q_group * 8 + r;
        if (q_local >= gqa) continue;

        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < k_tc_nw; ++w) m_all = fmaxf(m_all, s_m[w * 8 + r]);

        float l_all = 0.0f;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < k_tc_nw; ++w) {
            const float mw = s_m[w * 8 + r];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            l_all += s_l[w * 8 + r] * aw;
            const float* const pw = s_o + (w * 8 + r) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            o0[0] = fmaf(aw, f0.x, o0[0]);
            o0[1] = fmaf(aw, f0.y, o0[1]);
            o0[2] = fmaf(aw, f0.z, o0[2]);
            o0[3] = fmaf(aw, f0.w, o0[3]);
            o1[0] = fmaf(aw, f1.x, o1[0]);
            o1[1] = fmaf(aw, f1.y, o1[1]);
            o1[2] = fmaf(aw, f1.z, o1[2]);
            o1[3] = fmaf(aw, f1.w, o1[3]);
        }

        gqa_emit_out_or_partial<Tag::k_is_seal>(splits, sp, mi, g * gqa + q_local, q_heads, gate,
                                                gate_head_stride, gate_row_stride, partials, out,
                                                o0, o1, m_all, l_all, lane);
    }
}

struct GqaTcCoopFp8Smem {
    uint16_t s_q[8 * k_gqa_d];
    uint16_t s_k[k_tc_tile * k_gqa_d];
    uint16_t s_v[k_tc_tile * k_gqa_d];
    float s_s_part[k_tc_nw][k_tc_tile][9];
    uint16_t s_p[8][k_tc_tile];
    float s_alpha[8];
    float s_m[8];
    float s_l[8];
    int s_tok[k_tc_tile];
};

static_assert(sizeof(GqaTcCoopFp8Smem) <= 32768);

__global__ void __launch_bounds__(k_tc_nt, 4)
gqa_decode_tc_split_fp8_coop_kernel(const uint16_t* __restrict__ q, const void* __restrict__ k_cache,
                                    const void* __restrict__ v_cache, int q_heads, int kv_heads,
                                    int m, int splits, int64_t pos0_val,
                                    const int64_t* __restrict__ pos_dev,
                                    const int32_t* __restrict__ selected_blocks, int top_blocks,
                                    int compress_ratio, int budget_tokens, float scale_log2e,
                                    const uint8_t* __restrict__ tree_attn_mask,
                                    float* __restrict__ partials) {
    using Tag = GqaFmtTag<GqaKvKind::fp8>;
    __shared__ __align__(128) GqaTcCoopFp8Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int item = static_cast<int>(blockIdx.x);
    const int mi = item / q_groups;
    const int q_group = item % q_groups;
    const int g = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_len > budget_tokens);
    const int n_pool_blocks =
        (tree_attn_mask != nullptr ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16) ? 1 : min(splits, (total_slots + 15) / 16);
    if (sp >= eff_splits) {
        if (tid < 8) {
            const int q_local = q_group * 8 + tid;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                float* const p_row =
                    partials +
                    (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
                p_row[k_gqa_d] = k_neg_init;
                p_row[k_gqa_d + 1] = 0.0f;
            }
        }
        return;
    }

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_tc_nw + warp;
        gqa_tc_stage_q_row<Tag>(sm.s_q, r, q_group * 8 + r, gqa, g, mi, q_heads, q, lane);
    }
    if (tid < 8) {
        sm.s_m[tid] = -INFINITY;
        sm.s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int chunk = (((total_slots + eff_splits - 1) / eff_splits) + 15) & ~15;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;
    const auto* const k_ptr = static_cast<const uint8_t*>(k_cache);
    const auto* const v_ptr = static_cast<const uint8_t*>(v_cache);

    float o[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll 1
    for (int slot_base = s_lo; slot_base < s_hi; slot_base += k_tc_tile) {
        if (tid < k_tc_tile) {
            const int u = slot_base + tid;
            int tok = -1;
            if (u < s_hi) {
                if (is_sparse) {
                    if (u < sel_tokens) {
                        const int b_ord = u / compress_ratio;
                        const int b_rem = u - b_ord * compress_ratio;
                        const int blk = sel_row[b_ord];
                        if (blk >= 0 && blk < n_pool_blocks) {
                            tok = blk * compress_ratio + b_rem;
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= ctx_len) tok = -1;
                } else {
                    tok = u;
                }
                if (tok >= 0 && !tree_tok_visible(tok, p0, mi, tree_attn_mask)) tok = -1;
            }
            sm.s_tok[tid] = tok;
        }
        __syncthreads();

#pragma unroll
        for (int idx = tid; idx < k_tc_tile * 16; idx += k_tc_nt) {
            const int row = idx >> 4;
            const int c = idx & 15;
            const int tok = sm.s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                const std::size_t off =
                    (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16;
                rk = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                rv = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
            }
            gqa_tc_store_fp8x16_f16(sm.s_k, row, c, rk);
            gqa_tc_store_fp8x16_f16(sm.s_v, row, c, rv);
        }
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int kk = warp * 4 + k_sub;
            uint32_t ka[4];
            ldmatrix_x4(ka, sm.s_k + swizzle_chunk<k_gqa_tc_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, sm.s_q + swizzle_chunk<k_gqa_tc_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
        }
        sm.s_s_part[warp][gid][2 * t4 + 0] = s[0];
        sm.s_s_part[warp][gid][2 * t4 + 1] = s[1];
        sm.s_s_part[warp][gid + 8][2 * t4 + 0] = s[2];
        sm.s_s_part[warp][gid + 8][2 * t4 + 1] = s[3];
        __syncthreads();

        {
            const int qh = tid >> 4;
            const int k = tid & 15;
            const bool valid = (sm.s_tok[k] >= 0);
            const float sc = valid ? (((sm.s_s_part[0][k][qh] + sm.s_s_part[1][k][qh]) +
                                       (sm.s_s_part[2][k][qh] + sm.s_s_part[3][k][qh])) *
                                      scale_log2e)
                                   : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            const float m_old = sm.s_m[qh];
            const float m_new = fmaxf(m_old, mx);
            const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
            const float alpha = (m_old == -INFINITY) ? 0.0f : ex2_approx_ftz(m_old - m_ref);
            const float p = valid ? ex2_approx_ftz(sc - m_ref) : 0.0f;
            float l_add = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            }
            sm.s_p[qh][k] = __half_as_ushort(__float2half_rn(p));
            if (k == 0) {
                sm.s_alpha[qh] = alpha;
                sm.s_m[qh] = m_new;
                sm.s_l[qh] = fmaf(sm.s_l[qh], alpha, l_add);
            }
        }
        __syncthreads();

        const float a0 = sm.s_alpha[2 * t4 + 0];
        const float a1 = sm.s_alpha[2 * t4 + 1];
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[gid][t4 * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm.s_p[gid][t4 * 2 + 8]);
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            o[im][0] *= a0;
            o[im][2] *= a0;
            o[im][1] *= a1;
            o[im][3] *= a1;
            const int dt = warp * 4 + im;
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, sm.s_v + swizzle_chunk<k_gqa_tc_dch>((lane & 7) + ((lane >> 4) << 3),
                                                         dt * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_f16(o[im], va, pb0, pb1);
        }
        if (slot_base + k_tc_tile < s_hi) __syncthreads();
    }

    __syncthreads();
    auto* const s_out = reinterpret_cast<float*>(sm.s_k);
    float* const s_out_w = s_out + warp * 8 * 64;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        s_out_w[(2 * t4 + 0) * 64 + im * 16 + gid] = o[im][0];
        s_out_w[(2 * t4 + 1) * 64 + im * 16 + gid] = o[im][1];
        s_out_w[(2 * t4 + 0) * 64 + im * 16 + gid + 8] = o[im][2];
        s_out_w[(2 * t4 + 1) * 64 + im * 16 + gid + 8] = o[im][3];
    }
    __syncwarp();

    for (int r = 0; r < 8; ++r) {
        const int q_local = q_group * 8 + r;
        if (q_local >= gqa) continue;
        const int hq = g * gqa + q_local;
        float* const p_row =
            partials + (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
        if (lane < 16) {
            *reinterpret_cast<float4*>(p_row + warp * 64 + lane * 4) =
                *reinterpret_cast<const float4*>(s_out_w + r * 64 + lane * 4);
        }
        if (warp == 0 && lane == 0) {
            const float lv = sm.s_l[r];
            p_row[k_gqa_d] = (lv > 0.0f) ? sm.s_m[r] : k_neg_init;
            p_row[k_gqa_d + 1] = lv;
        }
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_dm_nt, 2)
gqa_decode_tc_dense_m_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                             int gate_head_stride, int gate_row_stride,
                             const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                             const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                             const void* __restrict__ v_sink, const void* __restrict__ k_win,
                             const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                             int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                             float scale_log2e, const uint8_t* __restrict__ tree_attn_mask,
                             float* __restrict__ partials, uint16_t* __restrict__ out) {
    using S = GqaTcDenseMSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q_group = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int max_ctx = static_cast<int>(p0 + m);
    if constexpr (!Tag::k_is_seal) {
        if (splits >= 4 * m && max_ctx <= k_direct_short_cutoff) {
            const int mi = sp >> 2;
            const int q_pair = sp & 3;
            if (mi >= m) return;
            const int ql0 = q_group * 8 + q_pair * 2;
            const int ql1 = ql0 + 1;
            const bool act0 = (ql0 < gqa);
            const bool act1 = (ql1 < gqa);
            if (!act0 && !act1) return;
            const int hq0 = g * gqa + ql0;
            const int hq1 = g * gqa + ql1;
            float q00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (act0) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq0) * k_gqa_d;
                load_bf16x4(q + q_off + 4 * lane, q00);
                load_bf16x4(q + q_off + 128 + 4 * lane, q01);
            }
            if (act1) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq1) * k_gqa_d;
                load_bf16x4(q + q_off + 4 * lane, q10);
                load_bf16x4(q + q_off + 128 + 4 * lane, q11);
            }
            float a00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mw0 = k_neg_init, lw0 = 0.0f;
            float mw1 = k_neg_init, lw1 = 0.0f;
            const int my_ctx = static_cast<int>(p0 + mi + 1);
            for (int tok = warp; tok < my_ctx; tok += k_dm_nw) {
                if (!tree_tok_visible(tok, p0, mi, tree_attn_mask)) continue;
                float k0[4], k1[4], v0[4], v1[4];
                load_gqa_kv_reg_short<Tag>(k_cache, v_cache, k_sink, v_sink, k_win, v_win, kv_heads,
                                           g, tok, lane, k0, k1, v0, v1);
                if (act0) online_softmax_step(q00, q01, k0, k1, v0, v1, scale_log2e, mw0, lw0, a00, a01);
                if (act1) online_softmax_step(q10, q11, k0, k1, v0, v1, scale_log2e, mw1, lw1, a10, a11);
            }
            auto* const s_o0 = reinterpret_cast<float*>(smc);
            auto* const s_o1 = s_o0 + k_dm_nw * k_gqa_d;
            auto* const s_m0 = s_o1 + k_dm_nw * k_gqa_d;
            auto* const s_l0 = s_m0 + k_dm_nw;
            auto* const s_m1 = s_l0 + k_dm_nw;
            auto* const s_l1 = s_m1 + k_dm_nw;
            if (act0) {
                *reinterpret_cast<float4*>(s_o0 + warp * k_gqa_d + 4 * lane) =
                    make_float4(a00[0], a00[1], a00[2], a00[3]);
                *reinterpret_cast<float4*>(s_o0 + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(a01[0], a01[1], a01[2], a01[3]);
                if (lane == 0) {
                    s_m0[warp] = mw0;
                    s_l0[warp] = lw0;
                }
            }
            if (act1) {
                *reinterpret_cast<float4*>(s_o1 + warp * k_gqa_d + 4 * lane) =
                    make_float4(a10[0], a10[1], a10[2], a10[3]);
                *reinterpret_cast<float4*>(s_o1 + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(a11[0], a11[1], a11[2], a11[3]);
                if (lane == 0) {
                    s_m1[warp] = mw1;
                    s_l1[warp] = lw1;
                }
            }
            __syncthreads();
            if (warp == 0 && act0) {
                merge_warps_and_store<k_dm_nw, false>(s_o0, s_m0, s_l0, gate, gate_head_stride,
                                                      gate_row_stride, mi, hq0, q_heads, out, lane);
            } else if (warp == 1 && act1) {
                merge_warps_and_store<k_dm_nw, false>(s_o1, s_m1, s_l1, gate, gate_head_stride,
                                                      gate_row_stride, mi, hq1, q_heads, out, lane);
            }
            return;
        }
    }

    const int boundary = Tag::k_is_seal ? seal_boundary_dev(max_ctx) : 0;

    const int eff_splits =
        (splits == 1 || max_ctx <= 16) ? 1 : min(splits, (max_ctx + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (warp < m && lane < 8) {
            const int q_local = q_group * 8 + lane;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                float* const p_row =
                    partials +
                    (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
                p_row[k_gqa_d] = k_neg_init;
                p_row[k_gqa_d + 1] = 0.0f;
            }
        }
        return;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<0>(s_lut, tid, k_dm_nt);
        }
    }

    if (warp < m) {
        uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;
        for (int r = 0; r < 8; ++r) {
            gqa_tc_stage_q_row<Tag>(s_q_w, r, q_group * 8 + r, gqa, g, warp, q_heads, q, lane);
        }
    }
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int chunk = (((max_ctx + eff_splits - 1) / eff_splits) + 15) & ~15;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < max_ctx) ? (s_lo + chunk) : max_ctx;
    const int my_ctx = static_cast<int>(p0 + warp + 1);
    const int my_lim = s_hi < my_ctx ? s_hi : my_ctx;
    const uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int t0 = s_lo; t0 < s_hi; t0 += k_dm_tile) {
        stage_tc_dense_kv_cta<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win, kv_heads, g, t0,
                                          s_hi, boundary, s_lut, tid, warp, lane);
        if constexpr (!Tag::k_is_seal) {
            stage_tc_dense_kv_cta<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                             t0, s_hi, boundary, s_lut, tid, warp, lane);
            if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                cp_async_commit();
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        const bool active_tile = (warp < m && t0 < my_lim);
        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        if (active_tile) {
            float s[4];
            gqa_tc_qk_score<Tag>(s_k, s_q_w, lane, s);
            const bool v0 =
                (t0 + gid) < my_lim && tree_tok_visible(t0 + gid, p0, warp, tree_attn_mask);
            const bool v1 =
                (t0 + gid + 8) < my_lim && tree_tok_visible(t0 + gid + 8, p0, warp, tree_attn_mask);
            gqa_tc_softmax_step(s, v0, v1, scale_log2e, m0, m1, l0, l1, o, pb0, pb1);
        }

        if constexpr (Tag::k_is_seal) {
            __syncthreads();
            stage_tc_dense_kv_cta<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                             t0, s_hi, boundary, s_lut, tid, warp, lane);
            __syncthreads();
        }

        if (active_tile) gqa_tc_accum_v<false>(s_v, pb0, pb1, lane, o);
        if (t0 + k_dm_tile < s_hi) __syncthreads();
    }

    if (warp < m) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);
    }
    __syncthreads();
    if (warp >= m) return;

    float* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                s_out_w[dt * 16 + gid] = o[dt][0];
                s_out_w[dt * 16 + gid + 8] = o[dt][2];
                s_out_w[k_gqa_d + dt * 16 + gid] = o[dt][1];
                s_out_w[k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
            }
        }
        __syncwarp();

        const float m_pair[2] = {__shfl_sync(0xFFFFFFFFu, m0, pair),
                                 __shfl_sync(0xFFFFFFFFu, m1, pair)};
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = q_group * 8 + r;
            if (q_local >= gqa) continue;
            const float* const row_o = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(row_o + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(row_o + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            gqa_emit_out_or_partial<Tag::k_is_seal>(splits, sp, warp, g * gqa + q_local, q_heads,
                                                    gate, gate_head_stride, gate_row_stride,
                                                    partials, out, o0, o1, m_pair[sub],
                                                    l_pair[sub], lane);
        }
        __syncwarp();
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, Tag::k_is_seal ? 1 : 2)
gqa_decode_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                  int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
                  const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                  const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                  const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads,
                  int kv_heads, int m, int splits, int64_t pos0_val,
                  const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ selected_blocks,
                  int top_blocks, int compress_ratio, int budget_tokens, float scale_log2e,
                  const uint8_t* __restrict__ tree_attn_mask, float* __restrict__ partials,
                  uint16_t* __restrict__ out) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int mi = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_len > budget_tokens);
    const int n_pool_blocks =
        (tree_attn_mask != nullptr ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16)
            ? 1
            : min(splits, (total_slots + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (active_q && lane == 0) {
            float* const p_row =
                partials +
                (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<1>(s_lut, tid, k_gqa_nt);
            __syncthreads();
        }
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const std::size_t q_off =
            (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int chunk = (total_slots + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_gqa_tile) {
        const int n_raw = (s_hi - base < k_gqa_tile) ? (s_hi - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse || tree_attn_mask != nullptr) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (is_sparse) {
                        if (u < sel_tokens) {
                            const int blk_id = sel_row[u / compress_ratio];
                            if (blk_id >= 0 && blk_id < n_pool_blocks) {
                                tok = blk_id * compress_ratio + (u % compress_ratio);
                            }
                        } else {
                            tok = tail_start + (u - sel_tokens);
                        }
                    } else {
                        tok = u;
                    }
                    if (tok >= 0 && tok < ctx_len &&
                        tree_tok_visible(tok, p0, mi, tree_attn_mask)) {
                        s_toks[cnt++] = tok;
                    }
                }
                while (cnt < k_gqa_tile) s_toks[cnt++] = -1;
            }
            __syncthreads();
            n_tile = 0;
            while (n_tile < n_raw && s_toks[n_tile] >= 0) ++n_tile;
        } else {
            if (tid < n_raw) s_toks[tid] = base + tid;
            __syncthreads();
        }

        if (n_tile > 0) {
            if (warp < n_tile) {
                load_gqa_kv_token<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                       kv_heads, g, s_toks[warp], boundary, s_lut, lane,
                                       s_k + warp * k_gqa_d, s_v + warp * k_gqa_d);
            }
            __syncthreads();

            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    if (splits == 1) {
        const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane);
    } else {
        float* const p_row =
            partials +
            (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
        *reinterpret_cast<float4*>(p_row + 4 * lane) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        if (lane == 0) {
            p_row[k_gqa_d] = m_max;
            p_row[k_gqa_d + 1] = l_sum;
        }
    }
}

template <bool IsSeal>
__global__ void __launch_bounds__(32)
gqa_reduce_splits_kernel(const float* __restrict__ partials, const uint16_t* __restrict__ gate,
                         int gate_head_stride, int gate_row_stride, int q_heads, int splits,
                         int m, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         int budget_tokens, bool has_sparse, bool direct_enabled,
                         uint16_t* __restrict__ out) {
    if (direct_enabled) {
        const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
        const int cache_len = static_cast<int>(p0 + m);
        if (cache_len <= k_direct_short_cutoff && (!has_sparse || cache_len <= budget_tokens)) {
            return;
        }
    }
    const int item = static_cast<int>(blockIdx.x);
    const int mi = item / q_heads;
    const int hq = item % q_heads;
    const int lane = static_cast<int>(threadIdx.x);

    const float* const base =
        partials + static_cast<std::size_t>(item) * splits * k_part_stride;

    float m_max = k_neg_init;
    for (int sp = 0; sp < splits; ++sp) {
        const float* const row = base + static_cast<std::size_t>(sp) * k_part_stride;
        if (row[k_gqa_d + 1] > 0.0f) m_max = fmaxf(m_max, row[k_gqa_d]);
    }

    float l_tot = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const float* const row = base + static_cast<std::size_t>(sp) * k_part_stride;
        const float ls = row[k_gqa_d + 1];
        if (ls <= 0.0f) continue;
        const float w = ex2_approx_ftz(row[k_gqa_d] - m_max);
        l_tot += ls * w;
        const float4 a0 = *reinterpret_cast<const float4*>(row + 4 * lane);
        const float4 a1 = *reinterpret_cast<const float4*>(row + 128 + 4 * lane);
        o0[0] = fmaf(w, a0.x, o0[0]);
        o0[1] = fmaf(w, a0.y, o0[1]);
        o0[2] = fmaf(w, a0.z, o0[2]);
        o0[3] = fmaf(w, a0.w, o0[3]);
        o1[0] = fmaf(w, a1.x, o1[0]);
        o1[1] = fmaf(w, a1.y, o1[1]);
        o1[2] = fmaf(w, a1.z, o1[2]);
        o1[3] = fmaf(w, a1.w, o1[3]);
    }

    const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr =
        out + static_cast<std::size_t>(item) * k_gqa_d;
    gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
}

template <int B>
void launch_pack_gqa_seal_blocks(const uint16_t* k_src, const uint16_t* k_win,
                                 const uint16_t* v_src, const uint16_t* v_win, int kv_heads,
                                 int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                                 int kv_count, char* k_cache, char* v_cache, char* aux_cache,
                                 cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_blocks * kv_heads * k_gqa_halves),
                    static_cast<unsigned>(kv_count));
    constexpr std::size_t k_smem =
        (B == 2) ? static_cast<std::size_t>(k_pack_nw * seal_viterbi_b2_smem_bytes<80>())
                 : static_cast<std::size_t>(GqaPackBlockSmem<B>::k_bytes);
    set_dynamic_smem_once(pack_gqa_seal_blocks_kernel<B>, k_smem, true);
    pack_gqa_seal_blocks_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(
        k_src, k_win, v_src, v_win, kv_heads, pos0, b_start, n_blocks, kv_base, k_cache, v_cache,
        aux_cache);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_pack_gqa_seal(const GqaPackKv& args, cudaStream_t stream) {
    const int kv_heads = args.shape.kv_heads;
    if (args.pos_dev == nullptr) {
        const int64_t n_end = args.pos0 + args.tokens;
        const int64_t earliest = std::max<int64_t>(k_seal_sink, args.pos0 - k_seal_delta);
        const int64_t b_start = earliest / k_seal_blk;
        const int64_t seal_hi =
            std::max<int64_t>(k_seal_sink, n_end - k_seal_delta + k_seal_blk - 1);
        const int64_t b_end = seal_hi / k_seal_blk;
        if (b_end > b_start) {
            SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                             args.aux_cache != nullptr,
                         "gqa_pack_kv: null seal cache");
            const int n_blocks = static_cast<int>(b_end - b_start);
            const auto* const ks = static_cast<const uint16_t*>(args.k);
            const auto* const kw = static_cast<const uint16_t*>(args.k_win);
            const auto* const vs = static_cast<const uint16_t*>(args.v);
            const auto* const vw = static_cast<const uint16_t*>(args.v_win);
            auto* const kc = static_cast<char*>(args.k_cache);
            auto* const vc = static_cast<char*>(args.v_cache);
            auto* const ac = static_cast<char*>(args.aux_cache);
            if constexpr (B_K == B_V) {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 2, kc, vc, ac, stream);
            } else {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 1, kc, vc, ac, stream);
                launch_pack_gqa_seal_blocks<B_V>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 1, 1, kc, vc, ac, stream);
            }
        }
    }

    const int max_tail_toks = args.pos_dev != nullptr ? args.tokens : std::min(args.tokens, k_seal_sink + k_seal_ring);
    if (max_tail_toks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_tail_toks * kv_heads * k_gqa_halves + 7) / 8);
        pack_gqa_seal_tail_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_sink),
            static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
            static_cast<uint16_t*>(args.v_win));
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B>
void launch_gqa_seal_step(const GqaSealStepParams& p, int kv_count, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(k_pack_nw * ViterbiWarpSmem<B>::k_bytes);
    set_dynamic_smem_once(gqa_seal_step_kernel<B>, k_smem, true);
    const int total_warps = p.m * p.count * p.kv_heads * k_gqa_halves;
    const dim3 grid(static_cast<unsigned>((total_warps + k_pack_nw - 1) / k_pack_nw),
                    static_cast<unsigned>(kv_count));
    gqa_seal_step_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_gqa_seal_step(const GqaSealStep& args, cudaStream_t stream) {
    for (int base = 0; base < args.layers; base += k_seal_batch_layers) {
        const int n = std::min(k_seal_batch_layers, args.layers - base);
        if constexpr (B_K == B_V) {
            GqaSealStepParams p{};
            p.pos = args.pos;
            p.m = args.m;
            p.kv_base = 0;
            p.count = n;
            p.kv_heads = args.shape.kv_heads;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                p.cache[0][i] = args.k_cache[src];
                p.cache[1][i] = args.v_cache[src];
                p.aux[i] = args.aux_cache[src];
                p.win[0][i] = args.k_win[src];
                p.win[1][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(p, 2, stream);
        } else {
            GqaSealStepParams pk{};
            pk.pos = args.pos;
            pk.m = args.m;
            pk.kv_base = 0;
            pk.count = n;
            pk.kv_heads = args.shape.kv_heads;
            GqaSealStepParams pv = pk;
            pv.kv_base = 1;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                pk.cache[0][i] = args.k_cache[src];
                pk.aux[i] = args.aux_cache[src];
                pk.win[0][i] = args.k_win[src];
                pv.cache[0][i] = args.v_cache[src];
                pv.aux[i] = args.aux_cache[src];
                pv.win[0][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(pk, 1, stream);
            launch_gqa_seal_step<B_V>(pv, 1, stream);
        }
    }
}

template <class Tag>
void run_gqa_decode(const GqaDecode& args, int splits, bool use_tc_dense_m, bool use_tc_split,
                    int gate_hs, int gate_rs, float scale_log2e, cudaStream_t stream) {
    const int gqa = args.shape.gqa();
    const int q_groups = (gqa + 7) / 8;

    bool used_fp8_coop = false;
    if (use_tc_dense_m) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaTcDenseMSmem<Tag::k_is_seal>::k_bytes);
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(q_groups));
        gqa_decode_tc_dense_m_kernel<Tag><<<grid, k_dm_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, scale_log2e, args.tree_attn_mask,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    } else if (use_tc_split) {
        const bool can_fp8_coop = (Tag::k_kind == GqaKvKind::fp8 && splits > 1 &&
                                   args.selected_blocks != nullptr && args.top_blocks > 0);
        if constexpr (Tag::k_kind == GqaKvKind::fp8) {
            if (can_fp8_coop) {
                set_smem_carveout_once(gqa_decode_tc_split_fp8_coop_kernel);
                const dim3 grid(static_cast<unsigned>(args.m * q_groups),
                                static_cast<unsigned>(args.shape.kv_heads),
                                static_cast<unsigned>(splits));
                gqa_decode_tc_split_fp8_coop_kernel<<<grid, k_tc_nt, 0, stream>>>(
                    static_cast<const uint16_t*>(args.q), args.k_cache, args.v_cache,
                    args.shape.q_heads, args.shape.kv_heads, args.m, splits, args.pos0,
                    args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio,
                    args.budget_tokens, scale_log2e, args.tree_attn_mask,
                    static_cast<float*>(args.scratch));
                CUDA_CHECK(cudaGetLastError());
                used_fp8_coop = true;
            }
        }
        if (!used_fp8_coop) {
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaTcSplitSmem<Tag::k_is_seal>::k_bytes);
            set_dynamic_smem_once(gqa_decode_tc_split_kernel<Tag>, k_smem, true);
            const dim3 grid(static_cast<unsigned>(splits),
                            static_cast<unsigned>(args.shape.kv_heads),
                            static_cast<unsigned>(args.m * q_groups));
            gqa_decode_tc_split_kernel<Tag><<<grid, k_tc_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                args.m, splits, args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks,
                args.compress_ratio, args.budget_tokens, scale_log2e, args.tree_attn_mask,
                static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out));
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        if constexpr (Tag::k_is_seal) {
            set_dynamic_smem_once(gqa_decode_kernel<Tag>, k_smem, true);
        }
        const int scalar_q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(args.m * scalar_q_groups));
        gqa_decode_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio,
            args.budget_tokens, scale_log2e, args.tree_attn_mask,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    }

    if (splits > 1) {
        const unsigned rgrid = static_cast<unsigned>(args.m * args.shape.q_heads);
        const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
        const bool direct_enabled =
            !used_fp8_coop && ((!Tag::k_is_seal && use_tc_dense_m && splits >= 4 * args.m) ||
                               (use_tc_split && splits >= 8));
        gqa_reduce_splits_kernel<Tag::k_is_seal><<<rgrid, 32, 0, stream>>>(
            static_cast<const float*>(args.scratch), static_cast<const uint16_t*>(args.gate),
            gate_hs, gate_rs, args.shape.q_heads, splits, args.m, args.pos0, args.pos_dev,
            args.budget_tokens, has_sparse, direct_enabled, static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void gqa_pack_kv(const GqaPackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_pack_kv: invalid shape");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr, "gqa_pack_kv: null k/v");
    auto s = static_cast<cudaStream_t>(stream);

    if (args.format == kv::Format::bf16) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null bf16 cache");
        const unsigned grid =
            static_cast<unsigned>((args.tokens * args.shape.kv_heads + 7) / 8);
        pack_gqa_bf16_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_cache),
            static_cast<uint16_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::fp8) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null fp8 cache");
        const int items = args.tokens * args.shape.kv_heads;
        if (items <= 64) {
            pack_gqa_fp8_kernel<1><<<static_cast<unsigned>(items), 32, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev,
                static_cast<uint8_t*>(args.k_cache), static_cast<uint8_t*>(args.v_cache));
        } else {
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            pack_gqa_fp8_kernel<8><<<grid, 256, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev,
                static_cast<uint8_t*>(args.k_cache), static_cast<uint8_t*>(args.v_cache));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format), "gqa_pack_kv: unsupported format");
    SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                     args.v_win != nullptr,
                 "gqa_pack_kv: null seal sink/win");
    dispatch_seal_format(args.format, [&](auto tag) {
        run_pack_gqa_seal<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_seal_step(const GqaSealStep& args, Stream stream) {
    if (args.m <= 0 || args.layers <= 0) return;
    validate_gqa_shape(args.shape, "gqa_seal_step: invalid shape");
    SEPPIA_CHECK(args.pos != nullptr && args.m <= k_gqa_max_m &&
                     args.layers <= kv::k_max_full_visits,
                 "gqa_seal_step: invalid args");
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_gqa_seal_step<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape) noexcept {
    if (max_m <= 0 || shape.q_heads <= 0) return 0;
    return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(shape.q_heads) *
           k_gqa_max_splits * k_part_stride * sizeof(float);
}

void gqa_decode(const GqaDecode& args, Stream stream) {
    validate_gqa_shape(args.shape, "gqa_decode: invalid shape");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_gqa_max_m, "gqa_decode: invalid m");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_decode: null q/out");
    SEPPIA_CHECK(args.compress_ratio >= 1, "gqa_decode: invalid compress_ratio");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_decode: null seal sink/win");
        const int64_t ctx_bound =
            args.pos_dev != nullptr
                ? (args.max_ctx_tokens > 0 ? static_cast<int64_t>(args.max_ctx_tokens)
                                           : static_cast<int64_t>(k_seal_sink + k_seal_ring + 1))
                : (args.pos0 + args.m);
        if (ctx_bound > k_seal_sink + k_seal_ring) {
            SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                             args.aux_cache != nullptr,
                         "gqa_decode: null seal cache");
        }
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_decode: null kv cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs = args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    const std::size_t need_scratch = gqa_decode_scratch_bytes(args.m, args.shape);
    const bool has_scratch = (args.scratch != nullptr && args.scratch_bytes >= need_scratch);

    const bool guaranteed_dense = (args.selected_blocks == nullptr || args.top_blocks <= 0);
    int eff_keys = 0;
    if (args.pos_dev != nullptr) {
        eff_keys = !guaranteed_dense
                       ? std::max(args.budget_tokens, args.top_blocks * args.compress_ratio)
                       : (args.max_ctx_tokens > 0 ? args.max_ctx_tokens : 2048);
    } else {
        const int ctx_hi = static_cast<int>(args.pos0 + args.m);
        const bool sparse_now = (!guaranteed_dense && ctx_hi > args.budget_tokens);
        eff_keys = sparse_now ? (args.top_blocks * args.compress_ratio + args.compress_ratio)
                              : ctx_hi;
    }

    const int scalar_cutoff = kv::is_sealed(args.format) ? 256 : 128;
    const bool use_tc_dense_m =
        (guaranteed_dense && args.m >= 2 && (args.pos_dev != nullptr || eff_keys > scalar_cutoff));
    const bool use_tc_split =
        (!use_tc_dense_m && (args.pos_dev != nullptr || eff_keys > scalar_cutoff));

    const int q_groups = (args.shape.gqa() + 7) / 8;
    const bool host_direct_short =
        (args.pos_dev == nullptr && eff_keys <= k_direct_short_cutoff &&
         (guaranteed_dense || static_cast<int>(args.pos0 + args.m) <= args.budget_tokens));
    int splits = 1;
    if (has_scratch && eff_keys > 16 && !host_direct_short) {
        const int eff_q_groups =
            (use_tc_dense_m || use_tc_split) ? q_groups : (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
        const int base_ctas =
            std::max(1, (use_tc_dense_m ? 1 : args.m) * args.shape.kv_heads * eff_q_groups);
        const int max_sp = std::clamp((use_tc_split ? 256 : 128) / base_ctas, 1, k_gqa_max_splits);
        splits = std::min(max_sp, (eff_keys + 15) / 16);
    }

    auto s = static_cast<cudaStream_t>(stream);
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_decode<decltype(tag)>(args, splits, use_tc_dense_m, use_tc_split, gate_hs, gate_rs,
                                      scale_log2e, s);
    });
}

void gqa_compact_kv(const GqaCompactKv& args, const TreeCommit* commit_dev, Stream stream) {
    if (args.layers <= 0 || commit_dev == nullptr) return;
    validate_gqa_shape(args.shape, "gqa_compact_kv: invalid shape");
    SEPPIA_CHECK(args.layers <= kv::k_max_full_visits, "gqa_compact_kv: too many layers");
    SEPPIA_CHECK(!kv::is_sealed(args.format), "gqa_compact_kv: sealed KV not supported");
    const dim3 grid(static_cast<unsigned>(args.layers), static_cast<unsigned>(args.shape.kv_heads));
    auto s = static_cast<cudaStream_t>(stream);
    if (args.format == kv::Format::fp8) {
        gqa_compact_kv_kernel<uint8_t><<<grid, 256, 0, s>>>(args, commit_dev);
    } else {
        gqa_compact_kv_kernel<uint16_t><<<grid, 256, 0, s>>>(args, commit_dev);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn
