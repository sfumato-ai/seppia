#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32)
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) compact_unique_with_slot_map_warp0(idx, nslots, uexp, umask, slot_u, nuniq);
    __syncthreads();

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / D::k_down_groups;
    const int c = 4 * (warp % D::k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

            uint32_t xv[16];
            load_act_chunk_or_zero<true, kI>(act, umask[u], g, m, c, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
        reduce_down_par_tile<D::k_down_groups, D::k_down_warps>(warp, lane, g, t, base, u_count,
                                                                 d, part, ybuf);
    }
    pdl_trigger();
    combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf);
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_loop,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 1)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + kExperts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

        uint32_t xv[16];
        load_act_chunk_or_zero<true, kI>(act, mask, g, m, c, xv);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_down_split_tile<D::k_split_warps>(warp, lane, g, t, tile, slot, m, d, part, down_y);
    });

    finish_down_split<Tree, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state,
                                          out, conv_hist, down_y, arrived, first, sbuf, last,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                         bool use_split, bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (!use_split) {
        CUDA_CHECK(pdl_launch(
            moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>, dim3(D::k_down_tiles),
            dim3(D::k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w, expert.w2_scale,
            expert.w2_factor, m, conv_w, conv_state, out, conv_hist, tree_mask));
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    dispatch_bool(gy < m * k_topk, [&](auto loop_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_split_generic_kernel<kH, kI, kExperts, k_fmt, std::decay_t<decltype(loop_c)>::value, Tree>,
            dim3(D::k_down_tiles, gy), dim3(D::k_split_warps * 32), 0, stream, false, act, idx,
            wts, w, expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out, conv_hist,
            static_cast<uint16_t*>(ws.scratch), ws.counters, tree_mask));
    });
}


__device__ __forceinline__ uint32_t read_smem_u32_even(const uint8_t* base, int off) {
    const auto* u32p = reinterpret_cast<const uint32_t*>(base + (off & ~3));
    return (off & 2) ? __byte_perm(u32p[0], u32p[1], 0x5432u) : u32p[0];
}

template <ExpertFormat kF>
inline constexpr int k_s8_sb_u4 = (kF == ExpertFormat::q5_k)     ? 11
                                  : (kF == ExpertFormat::q6_k)   ? 14
                                                                  : 9;

template <int kH, int kI, int kExperts, ExpertFormat kF, bool Tree, bool SplitU, l2::Evict E>
__global__ void __launch_bounds__(128, (kF == ExpertFormat::q6_k) ? 3 : 4)
moe_down_kquant_s8_sb_db_kernel(const uint32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist,
                                const uint8_t* __restrict__ tree_mask = nullptr,
                                float* __restrict__ split_partial = nullptr,
                                uint32_t* __restrict__ split_counters = nullptr) {
    static_assert(kI == 512);
    static_assert(kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k ||
                  kF == ExpertFormat::q6_k || kF == ExpertFormat::iq4_xs);
    constexpr int k_warps = 4;
    constexpr int k_rows = 16;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(kF, kI);
    constexpr int k_u4_sb = k_s8_sb_u4<kF>;
    constexpr int k_sb_u4 = k_rows * k_u4_sb;
    constexpr int k_full_cp = k_sb_u4 / 32;
    constexpr int k_rem_cp = k_sb_u4 - k_full_cp * 32;
    constexpr int k_n_cp = k_full_cp + (k_rem_cp > 0 ? 1 : 0);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ int nuniq;
    __shared__ float wred[k_warps][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];
    alignas(16) __shared__ uint4 s_w[k_warps][2][k_sb_u4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = SplitU ? static_cast<int>(blockIdx.y) : 0;
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        auto* first_lo_slot = reinterpret_cast<uint8_t*>(s_w[0][0]);
        auto* hi_for_lo = reinterpret_cast<uint32_t*>(s_w[0][0]) + (kExperts / 4);
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

    int r_cp[k_n_cp];
    int o_cp[k_n_cp];
#pragma unroll
    for (int i = 0; i < k_n_cp; ++i) {
        const int lin = i * 32 + lane;
        r_cp[i] = lin / k_u4_sb;
        o_cp[i] = lin - r_cp[i] * k_u4_sb;
    }

    auto issue_sb = [&](int u, int sb, int st) {
        const std::size_t row_base = static_cast<std::size_t>(uexp[u]) * kH + tile_row;
        if constexpr (kF == ExpertFormat::q6_k) {
            const std::size_t sb_off = static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
#pragma unroll
            for (int i = 0; i < k_full_cp; ++i) {
                const int lin = i * 32 + lane;
                const std::size_t roff = (row_base + r_cp[i]) * k_rb + sb_off;
                const std::size_t aligned = roff & ~std::size_t{15};
                l2::cp_async16<E>(&s_w[warp][st][lin], w + aligned + o_cp[i] * 16, pol);
            }
        } else {
            const std::size_t sb_off =
                (kF == ExpertFormat::iq4_xs)
                    ? static_cast<std::size_t>(sb) * 128u
                    : static_cast<std::size_t>(sb) * (k_rb / 2u);
            const uint8_t* rp = w + row_base * k_rb + sb_off;
#pragma unroll
            for (int i = 0; i < k_full_cp; ++i) {
                const int lin = i * 32 + lane;
                l2::cp_async16<E>(&s_w[warp][st][lin], rp + r_cp[i] * k_rb + o_cp[i] * 16, pol);
            }
            if constexpr (k_rem_cp > 0) {
                if (lane < k_rem_cp) {
                    const int lin = k_full_cp * 32 + lane;
                    l2::cp_async16<E>(&s_w[warp][st][lin],
                                      rp + r_cp[k_full_cp] * k_rb + o_cp[k_full_cp] * 16, pol);
                }
            }
        }
        cp_async_commit();
    };

    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    float out_r0[2] = {0.0f, 0.0f};
    float out_r1[2] = {0.0f, 0.0f};

    const int u_start = warp + sp * k_warps;
    const int u_step = SplitU ? (2 * k_warps) : k_warps;
    if (u_start < u_count) issue_sb(u_start, 0, 0);

#pragma unroll 1
    for (int u = u_start; u < u_count; u += u_step) {
        issue_sb(u, 1, 1);
        cp_async_wait<1>();
        __syncwarp();

        const uint64_t mask = umask[u];
        const uint32_t m_g = static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu);
        const int sl_g = (g < m && m_g != 0u) ? (g * k_topk + (__ffs(m_g) - 1)) : -1;
        const uint32_t m_c0 = static_cast<uint32_t>((mask >> (8 * col0)) & 0xFFu);
        const int sl_c0 = (col0 < m && m_c0 != 0u) ? (col0 * k_topk + (__ffs(m_c0) - 1)) : -1;
        const uint32_t m_c1 = static_cast<uint32_t>((mask >> (8 * col1)) & 0xFFu);
        const int sl_c1 = (col1 < m && m_c1 != 0u) ? (col1 * k_topk + (__ffs(m_c1) - 1)) : -1;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto run_sb = [&](int sb, int st) {
            const uint4* b0 = &s_w[warp][st][g * k_u4_sb];
            const uint4* b1 = &s_w[warp][st][(g + 8) * k_u4_sb];
            if constexpr (kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k) {
                const uint4 h0 = b0[0];
                const uint4 h1 = b1[0];
                const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
                const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
                const uint32_t* qh0_u32 = reinterpret_cast<const uint32_t*>(b0 + 1);
                const uint32_t* qh1_u32 = reinterpret_cast<const uint32_t*>(b1 + 1);
                const uint32_t* q0_u32 =
                    reinterpret_cast<const uint32_t*>(b0 + ((kF == ExpertFormat::q5_k) ? 3 : 1));
                const uint32_t* q1_u32 =
                    reinterpret_cast<const uint32_t*>(b1 + ((kF == ExpertFormat::q5_k) ? 3 : 1));
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const uint32_t w0_lo = q0_u32[grp * 8 + t];
                    const uint32_t w0_hi = q0_u32[grp * 8 + 4 + t];
                    const uint32_t w1_lo = q1_u32[grp * 8 + t];
                    const uint32_t w1_hi = q1_u32[grp * 8 + 4 + t];
                    auto do_sub = [&](int sidx, int shift) {
                        const int sub_global = sb * 8 + sidx;
                        uint32_t a_op[4] = {
                            (w0_lo >> shift) & 0x0F0F0F0Fu,
                            (w1_lo >> shift) & 0x0F0F0F0Fu,
                            (w0_hi >> shift) & 0x0F0F0F0Fu,
                            (w1_hi >> shift) & 0x0F0F0F0Fu,
                        };
                        if constexpr (kF == ExpertFormat::q5_k) {
                            a_op[0] |= q5k_hi_bit(qh0_u32[t], sidx);
                            a_op[1] |= q5k_hi_bit(qh1_u32[t], sidx);
                            a_op[2] |= q5k_hi_bit(qh0_u32[4 + t], sidx);
                            a_op[3] |= q5k_hi_bit(qh1_u32[4 + t], sidx);
                        }
                        const uint32_t x0 =
                            (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + t) : 0u;
                        const uint32_t x1 =
                            (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t) : 0u;
                        int32_t d_int[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d_int, a_op, x0, x1);
                        float d0, mn0, d1, mn1;
                        decode_q4k_subblock(h0, sidx, dm0, d0, mn0);
                        decode_q4k_subblock(h1, sidx, dm1, d1, mn1);
                        const float2 xd0 = (sl_c0 >= 0) ? __ldg(q8_ds + sl_c0 * 16 + sub_global)
                                                        : make_float2(0, 0);
                        const float2 xd1 = (sl_c1 >= 0) ? __ldg(q8_ds + sl_c1 * 16 + sub_global)
                                                        : make_float2(0, 0);
                        acc[0] =
                            fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(mn0, xd0.y, acc[0]));
                        acc[1] =
                            fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(mn0, xd1.y, acc[1]));
                        acc[2] =
                            fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(mn1, xd0.y, acc[2]));
                        acc[3] =
                            fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(mn1, xd1.y, acc[3]));
                    };
                    do_sub(2 * grp, 0);
                    do_sub(2 * grp + 1, 4);
                }
            } else if constexpr (kF == ExpertFormat::iq4_xs) {
                const int w_off = sb * 2;
                const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(b0) + w_off;
                const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(b1) + w_off;
                const uint32_t hx0 = blk0[0];
                const uint32_t hy0 = blk0[1];
                const uint32_t hx1 = blk1[0];
                const uint32_t hy1 = blk1[1];
                const float d0_sup = quant_f16_to_f32(static_cast<uint16_t>(hx0 & 0xFFFFu));
                const float d1_sup = quant_f16_to_f32(static_cast<uint16_t>(hx1 & 0xFFFFu));
                const uint32_t sh0 = hx0 >> 16;
                const uint32_t sh1 = hx1 >> 16;
#pragma unroll
                for (int sidx = 0; sidx < 8; ++sidx) {
                    const int sub_global = sb * 8 + sidx;
                    const uint32_t w0 = blk0[2 + sidx * 4 + t];
                    const uint32_t w1 = blk1[2 + sidx * 4 + t];
                    const uint32_t a_op[4] = {
                        static_cast<uint32_t>(iq4nl_decode4_nibbles(w0 & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles(w1 & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles((w0 >> 4) & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles((w1 >> 4) & 0x0F0F0F0Fu)),
                    };
                    const uint32_t x0 =
                        (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + t) : 0u;
                    const uint32_t x1 =
                        (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t) : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, x0, x1);
                    const int ls0 = static_cast<int>(((hy0 >> (4 * sidx)) & 0x0Fu) |
                                                     (((sh0 >> (2 * sidx)) & 3u) << 4));
                    const int ls1 = static_cast<int>(((hy1 >> (4 * sidx)) & 0x0Fu) |
                                                     (((sh1 >> (2 * sidx)) & 3u) << 4));
                    const float d0 = d0_sup * static_cast<float>(ls0 - 32);
                    const float d1 = d1_sup * static_cast<float>(ls1 - 32);
                    const float2 xd0 = (sl_c0 >= 0) ? __ldg(q8_ds + sl_c0 * 16 + sub_global)
                                                    : make_float2(0, 0);
                    const float2 xd1 = (sl_c1 >= 0) ? __ldg(q8_ds + sl_c1 * 16 + sub_global)
                                                    : make_float2(0, 0);
                    acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), acc[3]);
                }
            } else {
                const std::size_t row_base = static_cast<std::size_t>(uexp[u]) * kH + tile_row;
                const std::size_t sb_off = static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
                const int lead0 = static_cast<int>(((row_base + g) * k_rb + sb_off) & 15u);
                const int lead1 = static_cast<int>(((row_base + g + 8) * k_rb + sb_off) & 15u);
                const auto* p0_base = reinterpret_cast<const uint8_t*>(b0);
                const auto* p1_base = reinterpret_cast<const uint8_t*>(b1);
                const float d0 = quant_f16_to_f32(
                    *reinterpret_cast<const uint16_t*>(p0_base + lead0 + 208));
                const float d1 = quant_f16_to_f32(
                    *reinterpret_cast<const uint16_t*>(p1_base + lead1 + 208));
                const auto* sc0_p = reinterpret_cast<const int8_t*>(p0_base + lead0 + 192);
                const auto* sc1_p = reinterpret_cast<const int8_t*>(p1_base + lead1 + 192);
#pragma unroll
                for (int sidx = 0; sidx < 8; ++sidx) {
                    const int sub_global = sb * 8 + sidx;
                    const int half = sidx >> 2;
                    const int q_idx = sidx & 3;
                    const int ql_off = half * 64 + ((q_idx & 1) ? 32 : 0);
                    const int qh_off = 128 + half * 32;
                    const int sh = (q_idx >= 2) ? 4 : 0;
                    const uint32_t ql0_lo = read_smem_u32_even(p0_base, lead0 + ql_off + t * 4);
                    const uint32_t ql0_hi =
                        read_smem_u32_even(p0_base, lead0 + ql_off + 16 + t * 4);
                    const uint32_t qh0_lo = read_smem_u32_even(p0_base, lead0 + qh_off + t * 4);
                    const uint32_t qh0_hi =
                        read_smem_u32_even(p0_base, lead0 + qh_off + 16 + t * 4);
                    const uint32_t ql1_lo = read_smem_u32_even(p1_base, lead1 + ql_off + t * 4);
                    const uint32_t ql1_hi =
                        read_smem_u32_even(p1_base, lead1 + ql_off + 16 + t * 4);
                    const uint32_t qh1_lo = read_smem_u32_even(p1_base, lead1 + qh_off + t * 4);
                    const uint32_t qh1_hi =
                        read_smem_u32_even(p1_base, lead1 + qh_off + 16 + t * 4);
                    const uint32_t a0 =
                        q6_sub32_u32(((ql0_lo >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh0_lo, q_idx));
                    const uint32_t a1 =
                        q6_sub32_u32(((ql1_lo >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh1_lo, q_idx));
                    const uint32_t a2 =
                        q6_sub32_u32(((ql0_hi >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh0_hi, q_idx));
                    const uint32_t a3 =
                        q6_sub32_u32(((ql1_hi >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh1_hi, q_idx));
                    const uint32_t x0 =
                        (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + t) : 0u;
                    const uint32_t x1 =
                        (sl_g >= 0) ? __ldg(q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t) : 0u;
                    int32_t s_lo[4] = {0, 0, 0, 0};
                    const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
                    mma_m16n8k32_s8(s_lo, a_lo, x0, 0u);
                    int32_t s_hi[4] = {0, 0, 0, 0};
                    const uint32_t a_hi[4] = {0u, 0u, a2, a3};
                    mma_m16n8k32_s8(s_hi, a_hi, 0u, x1);
                    const float sc0_lo = d0 * static_cast<float>(sc0_p[2 * sidx]);
                    const float sc0_hi = d0 * static_cast<float>(sc0_p[2 * sidx + 1]);
                    const float sc1_lo = d1 * static_cast<float>(sc1_p[2 * sidx]);
                    const float sc1_hi = d1 * static_cast<float>(sc1_p[2 * sidx + 1]);
                    const float2 xd0 = (sl_c0 >= 0) ? __ldg(q8_ds + sl_c0 * 16 + sub_global)
                                                    : make_float2(0, 0);
                    const float2 xd1 = (sl_c1 >= 0) ? __ldg(q8_ds + sl_c1 * 16 + sub_global)
                                                    : make_float2(0, 0);
                    acc[0] = fmaf(xd0.x,
                                  fmaf(sc0_lo, static_cast<float>(s_lo[0]),
                                       sc0_hi * static_cast<float>(s_hi[0])),
                                  acc[0]);
                    acc[1] = fmaf(xd1.x,
                                  fmaf(sc0_lo, static_cast<float>(s_lo[1]),
                                       sc0_hi * static_cast<float>(s_hi[1])),
                                  acc[1]);
                    acc[2] = fmaf(xd0.x,
                                  fmaf(sc1_lo, static_cast<float>(s_lo[2]),
                                       sc1_hi * static_cast<float>(s_hi[2])),
                                  acc[2]);
                    acc[3] = fmaf(xd1.x,
                                  fmaf(sc1_lo, static_cast<float>(s_lo[3]),
                                       sc1_hi * static_cast<float>(s_hi[3])),
                                  acc[3]);
                }
            }
        };

        run_sb(0, 0);
        __syncwarp();
        const int next_u = u + u_step;
        if (next_u < u_count) {
            issue_sb(next_u, 0, 0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        run_sb(1, 1);
        __syncwarp();

        if (sl_c0 >= 0) {
            const float w0 = swts[sl_c0];
            out_r0[0] = __fadd_rn(out_r0[0], __fmul_rn(w0, round_bf16(acc[0])));
            out_r1[0] = __fadd_rn(out_r1[0], __fmul_rn(w0, round_bf16(acc[2])));
        }
        if (sl_c1 >= 0) {
            const float w1 = swts[sl_c1];
            out_r0[1] = __fadd_rn(out_r0[1], __fmul_rn(w1, round_bf16(acc[1])));
            out_r1[1] = __fadd_rn(out_r1[1], __fmul_rn(w1, round_bf16(acc[3])));
        }
    }

    wred[warp][col0][g] = out_r0[0];
    wred[warp][col1][g] = out_r0[1];
    wred[warp][col0][g + 8] = out_r1[0];
    wred[warp][col1][g + 8] = out_r1[1];
    __syncthreads();
    finish_down_16r_tile<kH, k_warps, Tree, SplitU>(tile, sp, tid, m, wred, sbuf, split_partial,
                                                    split_counters, conv_w, conv_state, out,
                                                    conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat kF, l2::Evict kE>
void launch_down_q4_fast(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                         const Expert& expert, const float* conv_w, float* conv_state,
                         float* out_f32, float* conv_hist_f32, const uint8_t* active_tree_mask,
                         const Workspace& ws, const LaunchPolicy& policy, bool use_tree,
                         bool enable_pdl, cudaStream_t stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (m == 1) {
        if constexpr (kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k ||
                      kF == ExpertFormat::q6_k) {
            const bool use_2w = (kH / 2) < (policy.sms * 8);
            dispatch_bool(use_2w, [&](auto w2_c) {
                constexpr int k_wpr = std::decay_t<decltype(w2_c)>::value ? 2 : 1;
                CUDA_CHECK(pdl_launch(moe_down_kquant_m1_direct_kernel<kH, kI, kF, kE, k_wpr>,
                                      dim3(kH / 2), dim3(64 * k_wpr), 0, stream, enable_pdl,
                                      act_bf16, idx, wts, w, conv_w, conv_state, out_f32,
                                      conv_hist_f32));
            });
        } else {
            CUDA_CHECK(pdl_launch(moe_down_q8_m1_fast_kernel<kH, kI, kF, kE>, dim3(kH / 8),
                                  dim3(256), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        }
    } else if (m >= 4 && policy.cc >= 80 && is_kquant_fast_format(kF)) {
        const int nslots = m * k_topk;
        const std::size_t total_blks = static_cast<std::size_t>(nslots) * (kI / 32);
        const std::size_t qs_bytes = math::align_up(total_blks * 8 * sizeof(uint32_t), 256u);
        const std::size_t ds_bytes = total_blks * sizeof(float2);
        const std::size_t q8_total = math::align_up(qs_bytes + ds_bytes, 256u);
        const std::size_t split_u_bytes = decode_split_u_bytes(kH);
        const std::size_t cnt_need = static_cast<std::size_t>(down_tiles(kH)) * sizeof(uint32_t);
        const bool want_split_u = (policy.sms > down_tiles(kH)) && (ws.counters != nullptr) &&
                                  (ws.counter_bytes >= cnt_need);
        const bool use_s8_sb = (ws.scratch != nullptr && ws.scratch_bytes >= qs_bytes + ds_bytes);
        if (use_s8_sb) {
            auto* q8_qs = static_cast<uint32_t*>(ws.scratch);
            auto* q8_ds =
                reinterpret_cast<float2*>(static_cast<uint8_t*>(ws.scratch) + qs_bytes);
            const bool split_u = want_split_u && (ws.scratch_bytes >= q8_total + split_u_bytes);
            auto* split_p = split_u
                                ? reinterpret_cast<float*>(static_cast<uint8_t*>(ws.scratch) +
                                                           q8_total)
                                : nullptr;
            detail::launch_quantize_q8_mma_u4(act_bf16, nslots, kI, q8_qs, q8_ds, enable_pdl,
                                              stream);
            for_bools(
                [&](auto tree_c, auto split_c) {
                    constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                    constexpr auto k_fn =
                        moe_down_kquant_s8_sb_db_kernel<kH, kI, kExperts, kF,
                                                        std::decay_t<decltype(tree_c)>::value,
                                                        k_sp, kE>;
                    set_smem_carveout_once(k_fn, 100);
                    CUDA_CHECK(pdl_launch(k_fn, dim3(kH / 16, k_sp ? 2u : 1u), dim3(128), 0,
                                          stream, enable_pdl, q8_qs, q8_ds, idx, wts, w, m, conv_w,
                                          conv_state, out_f32, conv_hist_f32, active_tree_mask,
                                          split_p, ws.counters));
                },
                use_tree, split_u);
            return;
        }
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                         std::decay_t<decltype(tree_c)>::value, kE>,
                dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m, conv_w,
                conv_state, out_f32, conv_hist_f32, active_tree_mask));
        });
    } else {
        const int nslots = m * k_topk;
        const std::size_t q8_bytes =
            static_cast<std::size_t>(nslots) * (kI / 32) * sizeof(Q8Block);
        if (ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes) {
            auto* q_act = static_cast<Q8Block*>(ws.scratch);
            CUDA_CHECK(pdl_launch(
                quantize_q8_1_global_kernel<kI, k_q8_needs_sum<kF>>, dim3(nslots),
                dim3(64), 0, stream, enable_pdl, act_bf16, nslots, q_act));
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_preq_kernel<kH, kI, kExperts, kF,
                                                  std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 4), dim3(256), 0, stream, enable_pdl, q_act, idx, wts, w, m, conv_w,
                    conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        } else {
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                             std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        }
    }
}

void validate_down_args(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                        const Expert& expert, const float* conv_w, const float* conv_state,
                        const float* out_f32, const float* conv_hist_f32, const Shape& shape) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::down: m must be in 1..8");
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0,
                 "moe::down: invalid MoE shape");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::down: conv_hist_f32 requires conv_w");

    const ExpertFormat fmt = expert.w2_format;
    SEPPIA_CHECK(fmt != ExpertFormat::exl3, "moe::down: exl3 requires exl3_up_down_slots");
    if (fmt == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: fp8_block requires w2_scale");
        SEPPIA_CHECK((shape.hidden % 128) == 0 && (shape.inter % 128) == 0,
                     "moe::down: fp8_block requires hidden and inter divisible by 128");
    }
    SEPPIA_CHECK((shape.inter % 32) == 0 && (shape.inter % expert_block_qk(fmt)) == 0,
                 "moe::down: inter dim must be divisible by 32 and expert w2 block size");
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(supports_moe_s8tc(fmt, shape.hidden, shape.inter),
                     "moe::down: unsupported s8tc_16x256 format or shape");
    }
}

template <int kH, int kI, int kExperts>
void down_impl(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream) {
    const ExpertFormat fmt = expert.w2_format;

    bool use_split = false;
    if (fmt == ExpertFormat::nvfp4) {
        use_split = policy.split_down_nvfp4;
    } else if (fmt == ExpertFormat::mxfp8) {
        use_split = policy.split_down_mxfp8;
    } else if (fmt == ExpertFormat::fp8_block) {
        use_split = false;
    } else if (kH == 2048 && kI == 512 && kExperts == 256 && is_kquant_fast_format(fmt)) {
        use_split = false;
    } else {
        use_split = policy.split_down_nvfp4 && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }
    if (use_split) {
        const Shape s{.hidden = kH, .inter = kI, .experts = kExperts, .top_k = k_topk};
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m, s),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m, s),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = policy.pdl;
    const bool evict_first = policy.l2_evict_first;
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;

#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma && is_fast_expert_format(fmt)) {
        detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                          conv_hist_f32, active_tree_mask, ws, policy, evict_first, enable_pdl,
                          Shape{kH, kI, kExperts, k_topk, false}, stream);
        return;
    }
#endif
    if (is_fast_expert_format(fmt)) {
        dispatch_fast_fmt(fmt, [&](auto fmt_c) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_fast_impl<kH, kI, kExperts, std::decay_t<decltype(fmt_c)>::value,
                                      std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, policy, evict_first, enable_pdl, stream);
            });
        });
        return;
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (is_fast_expert_format(std::decay_t<decltype(fmt_tag)>::value)) {
            SEPPIA_UNREACHABLE();
        } else if constexpr (kH == 2048 && kI == 512 && kExperts == 256 &&
                             is_kquant_fast_format(std::decay_t<decltype(fmt_tag)>::value)) {
            dispatch_evict(evict_first, [&](auto evict_c) {
                launch_down_q4_fast<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(evict_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, policy, use_tree, enable_pdl, stream);
            });
        } else if constexpr (kI % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_generic<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, use_split, enable_pdl, stream);
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

template <ExpertFormat k_fmt, bool Tree, bool k_s8tc = false>
__global__ void __launch_bounds__(256, 1)
moe_down_runtime_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const void* __restrict__ ws, const float* __restrict__ wfactor, int m,
                        int hidden, int inter, int top_k, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, const uint8_t* __restrict__ tree_mask) {
    __shared__ float sbuf[k_max_m][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    const int ch = tile * 8 + warp;

    pdl_wait();
    if (ch < hidden) {
        const std::size_t rb = expert_row_bytes(k_fmt, inter);
        const int n_chunks = inter >> 5;
        for (int mi = 0; mi < m; ++mi) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int sl = mi * top_k + k;
                const int e = pdl_load_dep_i32(idx + sl);
                const float wk = pdl_load_dep_f32(wts + sl);
                const std::size_t row = static_cast<std::size_t>(e) * hidden + ch;
                const uint16_t* a_row = act + static_cast<std::size_t>(sl) * inter;
                float partial = 0.0f;
                for (int chunk = lane; chunk < n_chunks; chunk += 32) {
                    uint32_t wv[16];
                    uint32_t xv[16];
                    if constexpr (k_s8tc) {
                        decode_s8tc_row_chunk32<k_fmt>(w, e, ch, hidden, inter, chunk, wv);
                    } else {
                        decode_row_chunk32<k_fmt>(w + row * rb, ws, wfactor, e, row, inter, chunk,
                                                  wv);
                    }
                    load_x_chunk<true>(a_row + chunk * 32, xv);
                    partial += dot_bf16x2_16(wv, xv);
                }
                const float dot = warp_reduce_sum(partial);
                if (lane == 0) acc = __fadd_rn(acc, __fmul_rn(wk, round_bf16(dot)));
            }
            if (lane == 0) sbuf[mi][warp] = round_bf16(acc);
        }
    }
    __syncthreads();
    pdl_trigger();
    apply_down_epilogue<8, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask,
                                    hidden);
}

void down_runtime(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint8_t* tree_mask, const LaunchPolicy& policy,
                  const Shape& shape, cudaStream_t stream) {
    const ExpertFormat fmt = expert.w2_format;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.hidden, 8)));
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        for_bools(
            [&](auto iq4_c, auto tree_c) {
                constexpr ExpertFormat k_f =
                    std::decay_t<decltype(iq4_c)>::value ? ExpertFormat::iq4_xs : ExpertFormat::q4_k;
                CUDA_CHECK(pdl_launch(
                    moe_down_runtime_kernel<k_f, std::decay_t<decltype(tree_c)>::value, true>, grid,
                    dim3(256), 0, stream, policy.pdl, act_bf16, idx, wts, w, nullptr, nullptr, m,
                    shape.hidden, shape.inter, shape.top_k, conv_w, conv_state, out_f32,
                    conv_hist_f32, active_tree_mask));
            },
            fmt == ExpertFormat::iq4_xs, use_tree);
        return;
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_runtime_kernel<std::decay_t<decltype(fmt_tag)>::value,
                                        std::decay_t<decltype(tree_c)>::value, false>,
                grid, dim3(256), 0, stream, policy.pdl, act_bf16, idx, wts, w, expert.w2_scale,
                expert.w2_factor, m, shape.hidden, shape.inter, shape.top_k, conv_w, conv_state,
                out_f32, conv_hist_f32, active_tree_mask));
        });
    });
}

void down_dispatch(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                   const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                   float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
                   const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                   const char* err) {
    validate_down_args(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                       shape);
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        if (m * shape.top_k <= 64) {
            detail::down_s8tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                              conv_hist_f32, tree_mask, ws, policy, stream, shape);
        } else {
            down_runtime(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                         tree_mask, policy, shape, stream);
        }
        return;
    }
    if (shape.has_fast_tile()) {
        dispatch_tile_spec(shape, err, [&](auto dims) {
            using D = decltype(dims);
            down_impl<D::k_h, D::k_i, D::k_experts>(act_bf16, m, idx, wts, expert, conv_w,
                                                    conv_state, out_f32, conv_hist_f32, tree_mask,
                                                    ws, policy, stream);
        });
        return;
    }
    down_runtime(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                 tree_mask, policy, shape, stream);
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const LaunchPolicy& policy,
          cudaStream_t stream, const Shape& shape) {
    down_dispatch(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                  nullptr, ws, policy, stream, shape, "moe::down: unsupported MoE shape");
}

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    down_dispatch(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                  tree_mask, ws, policy, stream, shape, "moe::down_tree: unsupported MoE shape");
}

}  // namespace seppia::kernels::moe
