#include "cuda/check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/exl3_device.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using detail::GatedAct;
using detail::exl3_swiglu;
using exl3::k_had_scale;
using exl3::smem_decode_mcg;
using exl3::tile_words;

enum class GuMode : uint8_t {
    token_xh = 0,
    pair_xh = 1,
    split_pair_xh = 2,
};

// 2-bit XOR swizzle across 4x16B chunks per BK=32 FP16 row avoids ldmatrix.x4 bank conflicts.
__device__ __forceinline__ int swz32_f16(int row, int col8) {
    return (col8 ^ ((row >> 1) & 3)) << 3;
}

__global__ void __launch_bounds__(128)
exl3_moe_prefill_rot_x_kernel(const __nv_bfloat16* __restrict__ x,
                              const __half* __restrict__ w13_suh,
                              __half* __restrict__ xh, int hidden) {
    const int blk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk * 128 >= hidden) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load_bf16x4(x + static_cast<std::size_t>(row) * hidden + k, v);
    load_f16x4(w13_suh + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= k_had_scale;
    store_f16x4(xh + static_cast<std::size_t>(row) * hidden + k, v);
}

template <bool SplitGu>
__global__ void __launch_bounds__(128)
exl3_moe_prefill_rot_pairs_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __half* __restrict__ w13_suh, RouteWork work,
                                  __half* __restrict__ xh_g_pairs,
                                  __half* __restrict__ xh_u_pairs, int hidden) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *work.tiles_n) return;
    const TileArgs td = work.tiles[tile_idx];
    if (td.pairs <= 0) return;

    const int blk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (blk * 128 >= hidden) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k = blk * 128 + 4 * lane;
    const int e = td.expert;

    const std::size_t suh_off =
        (SplitGu ? (static_cast<std::size_t>(e) * 2u) : static_cast<std::size_t>(e)) * hidden + k;
    float sg[4];
    load_f16x4(w13_suh + suh_off, sg);
    float su[4];
    if constexpr (SplitGu) {
        load_f16x4(w13_suh + suh_off + hidden, su);
    }

    for (int r = 0; r < td.pairs; ++r) {
        const int pidx = td.pair_begin + r;
        const int tok = work.pair_token[pidx];
        const std::size_t dst_off = static_cast<std::size_t>(pidx) * hidden + k;
        if (tok >= 0) {
            float xraw[4];
            load_bf16x4(x + static_cast<std::size_t>(tok) * hidden + k, xraw);
            float vg[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) vg[j] = xraw[j] * sg[j];
            fwht128(vg, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) vg[j] *= k_had_scale;
            store_f16x4(xh_g_pairs + dst_off, vg);
            if constexpr (SplitGu) {
                float vu[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) vu[j] = xraw[j] * su[j];
                fwht128(vu, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) vu[j] *= k_had_scale;
                store_f16x4(xh_u_pairs + dst_off, vu);
            }
        } else {
            const float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            store_f16x4(xh_g_pairs + dst_off, z4);
            if constexpr (SplitGu) {
                store_f16x4(xh_u_pairs + dst_off, z4);
            }
        }
    }
}

template <int K, bool Nongated, GatedAct Act, GuMode Mode>
__global__ void __launch_bounds__(256, 2)
exl3_moe_prefill_gu_v2_kernel(const uint32_t* __restrict__ w13,
                              const __half* __restrict__ xh_g,
                              const __half* __restrict__ xh_u,
                              const __half* __restrict__ w13_svh,
                              const __half* __restrict__ w2_suh,
                              RouteWork work, __half* __restrict__ act_xh,
                              __nv_bfloat16* __restrict__ opt_act_bf16,
                              int hidden, int inter, float act_clamp) {
    static_assert(K == 2 || K == 3 || K == 4);
    static_assert(!(Nongated && Act != GatedAct::swiglu));
    static_assert(!(Nongated && Mode == GuMode::split_pair_xh));

    constexpr int k_bm = 64;
    constexpr int k_mt = k_bm >> 4;
    constexpr int k_tw = tile_words<K>();
    constexpr int k_half_u32 = 2 * 8 * k_tw;
    constexpr int k_half_u4 = k_half_u32 / 4;
    constexpr int k_ring_u32 = Nongated ? k_half_u32 : (2 * k_half_u32);
    constexpr int k_red_halves = Nongated ? 1 : 2;

    const int nb = static_cast<int>(blockIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *work.tiles_n) return;
    const TileArgs td = work.tiles[tile_idx];
    if (td.pairs <= 0) return;

    const int e = td.expert;
    const int tid = static_cast<int>(threadIdx.x);
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    struct PipeSingle {
        __half sA[3][k_bm][32];
        uint32_t sW[3][k_ring_u32];
    };
    struct PipeSplit {
        __half sA[3][2][k_bm][32];
        uint32_t sW[3][k_ring_u32];
    };
    using Pipe = std::conditional_t<Mode == GuMode::split_pair_xh, PipeSplit, PipeSingle>;
    static constexpr int k_red_stride = 136;
    static_assert((k_red_stride & 3) == 0 && (k_red_stride & 31) == 8);
    union Smem {
        Pipe p;
        float red[2][k_red_halves][8][k_red_stride];
    };
    static_assert(sizeof(Smem) == sizeof(Pipe));
    __shared__ __align__(16) Smem sm;
    __shared__ int tok_sh[k_bm];

    const int k_steps = hidden >> 5;
    const int n_nb = inter >> 7;
    const std::size_t nb_stride = static_cast<std::size_t>(hidden >> 4) * (8u * k_tw);
    const std::size_t mat_words = static_cast<std::size_t>(n_nb) * nb_stride;
    const std::size_t e_off = static_cast<std::size_t>(e) * (Nongated ? 1u : 2u) * mat_words +
                              static_cast<std::size_t>(nb) * nb_stride;
    const bool load_up = !Nongated && (tid >= 128);
    const int load_lane = tid & 127;
    const bool do_load_w = Nongated ? (tid < k_half_u4) : (load_lane < k_half_u4);
    const int w_dst_u32 = (load_up ? k_half_u32 : 0) + load_lane * 4;
    const uint32_t* w_base = w13 + e_off + (load_up ? mat_words : std::size_t{0}) + load_lane * 4;

    const int a_row0 = tid >> 2;
    const int a_c8 = tid & 3;
    const int a_dst_col = swz32_f16(a_row0, a_c8);
    const int lm_r = lane & 15;
    const int lm_col0 = swz32_f16(lm_r, lane >> 4);

    for (int m0 = 0; m0 < td.pairs; m0 += k_bm) {
        const int cnt = (td.pairs - m0) < k_bm ? (td.pairs - m0) : k_bm;
        if constexpr (Mode == GuMode::token_xh) {
            if (tid < k_bm) {
                tok_sh[tid] = (tid < cnt) ? work.pair_token[td.pair_begin + m0 + tid] : -1;
            }
            __syncthreads();
        }

        int a_src_bytes = 0;
        const __half* a_g_ptr = xh_g;
        const __half* a_u_ptr = xh_u;
        if constexpr (Mode == GuMode::token_xh) {
            const int idx = tok_sh[a_row0];
            const bool ok = (idx >= 0);
            a_src_bytes = ok ? 16 : 0;
            a_g_ptr = ok ? (xh_g + static_cast<std::size_t>(idx) * hidden + a_c8 * 8) : xh_g;
        } else {
            const bool ok = (a_row0 < cnt);
            const std::size_t off =
                static_cast<std::size_t>(td.pair_begin + m0 + a_row0) * hidden + a_c8 * 8;
            a_src_bytes = ok ? 16 : 0;
            a_g_ptr = ok ? (xh_g + off) : xh_g;
            if constexpr (Mode == GuMode::split_pair_xh) {
                a_u_ptr = ok ? (xh_u + off) : xh_u;
            }
        }

        float acc_g[k_mt][2][4];
        float acc_u[k_mt][2][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc_g[mt][h][0] = 0.0f;
                acc_g[mt][h][1] = 0.0f;
                acc_g[mt][h][2] = 0.0f;
                acc_g[mt][h][3] = 0.0f;
                acc_u[mt][h][0] = 0.0f;
                acc_u[mt][h][1] = 0.0f;
                acc_u[mt][h][2] = 0.0f;
                acc_u[mt][h][3] = 0.0f;
            }
        }

#pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st < k_steps) {
                const int off = a_src_bytes ? st * 32 : 0;
                if constexpr (Mode == GuMode::split_pair_xh) {
                    cp_async16(&sm.p.sA[st][0][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                    cp_async16(&sm.p.sA[st][1][a_row0][a_dst_col], a_u_ptr + off, a_src_bytes);
                } else {
                    cp_async16(&sm.p.sA[st][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                }
                if (do_load_w) {
                    cp_async16(sm.p.sW[st] + w_dst_u32,
                               w_base + static_cast<std::size_t>(st) * k_half_u32, 16);
                }
            }
            cp_async_commit();
        }

#pragma unroll 1
        for (int i = 0; i < k_steps; ++i) {
            cp_async_wait<1>();
            __syncthreads();
            const int nxt = i + 2;
            if (nxt < k_steps) {
                const int ns = nxt % 3;
                const int off = a_src_bytes ? nxt * 32 : 0;
                if constexpr (Mode == GuMode::split_pair_xh) {
                    cp_async16(&sm.p.sA[ns][0][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                    cp_async16(&sm.p.sA[ns][1][a_row0][a_dst_col], a_u_ptr + off, a_src_bytes);
                } else {
                    cp_async16(&sm.p.sA[ns][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                }
                if (do_load_w) {
                    cp_async16(sm.p.sW[ns] + w_dst_u32,
                               w_base + static_cast<std::size_t>(nxt) * k_half_u32, 16);
                }
            }
            cp_async_commit();  // Unconditional commit keeps cp.async wait_group depth balanced on tail steps.

            const int cs = i % 3;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t bg0[2], bg1[2], bu0[2], bu1[2];
                const int toff = (kk * 8 + wn) * k_tw;
                smem_decode_mcg<K>(sm.p.sW[cs] + toff, lane, bg0, bg1);
                if constexpr (!Nongated) {
                    smem_decode_mcg<K>(sm.p.sW[cs] + k_half_u32 + toff, lane, bu0, bu1);
                }
                const int coff = lm_col0 ^ (kk ? 16 : 0);
                if constexpr (Mode == GuMode::split_pair_xh) {
#pragma unroll
                    for (int mt = 0; mt < k_mt; ++mt) {
                        if (mt * 16 < cnt) {
                            uint32_t xv[4];
                            ldmatrix_x4(xv, &sm.p.sA[cs][0][mt * 16 + lm_r][coff]);
                            mma_m16n8k16_f16(acc_g[mt][0], xv, bg0);
                            mma_m16n8k16_f16(acc_g[mt][1], xv, bg1);
                            ldmatrix_x4(xv, &sm.p.sA[cs][1][mt * 16 + lm_r][coff]);
                            mma_m16n8k16_f16(acc_u[mt][0], xv, bu0);
                            mma_m16n8k16_f16(acc_u[mt][1], xv, bu1);
                        }
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < k_mt; ++mt) {
                        if (mt * 16 < cnt) {
                            uint32_t xv[4];
                            ldmatrix_x4(xv, &sm.p.sA[cs][mt * 16 + lm_r][coff]);
                            mma_m16n8k16_f16(acc_g[mt][0], xv, bg0);
                            mma_m16n8k16_f16(acc_g[mt][1], xv, bg1);
                            if constexpr (!Nongated) {
                                mma_m16n8k16_f16(acc_u[mt][0], xv, bu0);
                                mma_m16n8k16_f16(acc_u[mt][1], xv, bu1);
                            }
                        }
                    }
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();  // Drain cp.async pipeline before aliasing sm.p as sm.red.

        const int col = nb * 128 + 4 * lane;
        const std::size_t svh_off =
            (Nongated ? static_cast<std::size_t>(e) : static_cast<std::size_t>(e) * 2u) * inter +
            col;
        const uint2 sg_pk = *reinterpret_cast<const uint2*>(w13_svh + svh_off);
        uint2 su_pk{};
        if constexpr (!Nongated) {
            su_pk = *reinterpret_cast<const uint2*>(w13_svh + svh_off + inter);
        }
        const uint2 s2_pk =
            *reinterpret_cast<const uint2*>(w2_suh + static_cast<std::size_t>(e) * inter + col);
        const auto unpack_h4 = [](uint2 pk, float (&out)[4]) {
            const float2 a = unpack_f16x2(pk.x);
            const float2 b = unpack_f16x2(pk.y);
            out[0] = a.x;
            out[1] = a.y;
            out[2] = b.x;
            out[3] = b.y;
        };

#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt * 16 >= cnt) break;
            for (int rlo = 0; rlo < 16; rlo += 8) {
                const int buf = rlo >> 3;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sc = wn * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&sm.red[buf][0][g][sc]) =
                        rlo ? make_float2(acc_g[mt][h][2], acc_g[mt][h][3])
                            : make_float2(acc_g[mt][h][0], acc_g[mt][h][1]);
                    if constexpr (!Nongated) {
                        *reinterpret_cast<float2*>(&sm.red[buf][1][g][sc]) =
                            rlo ? make_float2(acc_u[mt][h][2], acc_u[mt][h][3])
                                : make_float2(acc_u[mt][h][0], acc_u[mt][h][1]);
                    }
                }
                __syncthreads();

                const int r = mt * 16 + rlo + wn;
                if (r < cnt) {
                    const float4 fg =
                        *reinterpret_cast<const float4*>(&sm.red[buf][0][wn][4 * lane]);
                    float gv[4] = {fg.x, fg.y, fg.z, fg.w};
                    fwht128(gv, lane);
                    float sg[4];
                    unpack_h4(sg_pk, sg);
                    float act[4];
                    if constexpr (Nongated) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            act[j] = detail::squared_relu_tanh_act(
                                gv[j] * (sg[j] * k_had_scale), act_clamp);
                        }
                    } else {
                        const float4 fu =
                            *reinterpret_cast<const float4*>(&sm.red[buf][1][wn][4 * lane]);
                        float uv[4] = {fu.x, fu.y, fu.z, fu.w};
                        fwht128(uv, lane);
                        float su[4];
                        unpack_h4(su_pk, su);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            act[j] = exl3_swiglu<Act>(gv[j] * (sg[j] * k_had_scale),
                                                      uv[j] * (su[j] * k_had_scale));
                        }
                    }
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(act[0], act[1]);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(act[2], act[3]);
                    const int pidx = td.pair_begin + m0 + r;
                    if (opt_act_bf16 != nullptr) {
                        uint2 bu;
                        bu.x = *reinterpret_cast<const uint32_t*>(&b01);
                        bu.y = *reinterpret_cast<const uint32_t*>(&b23);
                        *reinterpret_cast<uint2*>(
                            opt_act_bf16 + static_cast<std::size_t>(pidx) * inter + col) = bu;
                    }
                    float s2[4];
                    unpack_h4(s2_pk, s2);
                    const float2 f01 = __bfloat1622float2(b01);
                    const float2 f23 = __bfloat1622float2(b23);
                    float r2[4] = {f01.x * s2[0], f01.y * s2[1], f23.x * s2[2], f23.y * s2[3]};
                    fwht128(r2, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) r2[j] *= k_had_scale;
                    store_f16x4(act_xh + static_cast<std::size_t>(pidx) * inter + col, r2);
                }
            }
        }
        if (m0 + k_bm < td.pairs) __syncthreads();
    }
}

template <int K, int k_bm>
__global__ void __launch_bounds__(256, (k_bm == 128) ? 2 : 3)
exl3_moe_prefill_down_v2_kernel(const uint32_t* __restrict__ w2,
                                const __half* __restrict__ act_xh,
                                const __half* __restrict__ w2_svh,
                                RouteWork work, __nv_bfloat16* __restrict__ down_bf16,
                                int hidden, int inter) {
    static_assert(K == 2 || K == 3 || K == 4);
    static_assert(k_bm == 64 || k_bm == 128);
    constexpr int k_mt = k_bm >> 4;
    constexpr int k_a_iters = k_bm >> 6;
    constexpr int k_tw = tile_words<K>();
    constexpr int k_stage_u32 = 2 * 8 * k_tw;
    constexpr int k_stage_u4 = k_stage_u32 / 4;

    const int nb = static_cast<int>(blockIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *work.tiles_n) return;
    const TileArgs td = work.tiles[tile_idx];
    if (td.pairs <= 0) return;

    const int e = td.expert;
    const int tid = static_cast<int>(threadIdx.x);
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    struct Pipe {
        __half sA[3][k_bm][32];
        uint32_t sW[3][k_stage_u32];
    };
    static constexpr int k_red_stride = 136;
    static_assert((k_red_stride & 3) == 0 && (k_red_stride & 31) == 8);
    union Smem {
        Pipe p;
        float red[2][8][k_red_stride];
    };
    static_assert(sizeof(Smem) == sizeof(Pipe));
    __shared__ __align__(16) Smem sm;

    const int k_steps = inter >> 5;
    const int n_nb = hidden >> 7;
    const std::size_t nb_stride = static_cast<std::size_t>(inter >> 4) * (8u * k_tw);
    const std::size_t mat_words = static_cast<std::size_t>(n_nb) * nb_stride;
    const uint32_t* w_base =
        w2 + static_cast<std::size_t>(e) * mat_words + static_cast<std::size_t>(nb) * nb_stride;

    const int a_r0 = tid >> 2;
    const int a_c8 = tid & 3;
    const int col0 = swz32_f16(a_r0, a_c8);
    const bool load_w = (tid < k_stage_u4);
    const int w_u32 = tid * 4;
    const int lm_r = lane & 15;
    const int lm_col0 = swz32_f16(lm_r, lane >> 4);

    for (int m0 = 0; m0 < td.pairs; m0 += k_bm) {
        const int cnt = (td.pairs - m0) < k_bm ? (td.pairs - m0) : k_bm;

        int sb[k_a_iters];
        const __half* ptr[k_a_iters];
#pragma unroll
        for (int ai = 0; ai < k_a_iters; ++ai) {
            const int r = a_r0 + ai * 64;
            const bool ok = (r < cnt);
            sb[ai] = ok ? 16 : 0;
            ptr[ai] = ok ? (act_xh + static_cast<std::size_t>(td.pair_begin + m0 + r) * inter +
                            a_c8 * 8)
                         : act_xh;
        }

        float acc[k_mt][2][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[mt][h][0] = 0.0f;
                acc[mt][h][1] = 0.0f;
                acc[mt][h][2] = 0.0f;
                acc[mt][h][3] = 0.0f;
            }
        }

#pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st < k_steps) {
#pragma unroll
                for (int ai = 0; ai < k_a_iters; ++ai) {
                    cp_async16(&sm.p.sA[st][a_r0 + ai * 64][col0],
                               ptr[ai] + (sb[ai] ? st * 32 : 0), sb[ai]);
                }
                if (load_w) {
                    cp_async16(sm.p.sW[st] + w_u32,
                               w_base + static_cast<std::size_t>(st) * k_stage_u32 + w_u32, 16);
                }
            }
            cp_async_commit();
        }

#pragma unroll 1
        for (int i = 0; i < k_steps; ++i) {
            cp_async_wait<1>();
            __syncthreads();
            const int nxt = i + 2;
            if (nxt < k_steps) {
                const int ns = nxt % 3;
#pragma unroll
                for (int ai = 0; ai < k_a_iters; ++ai) {
                    cp_async16(&sm.p.sA[ns][a_r0 + ai * 64][col0],
                               ptr[ai] + (sb[ai] ? nxt * 32 : 0), sb[ai]);
                }
                if (load_w) {
                    cp_async16(sm.p.sW[ns] + w_u32,
                               w_base + static_cast<std::size_t>(nxt) * k_stage_u32 + w_u32, 16);
                }
            }
            cp_async_commit();

            const int cs = i % 3;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t b0[2], b1[2];
                smem_decode_mcg<K>(sm.p.sW[cs] + (kk * 8 + wn) * k_tw, lane, b0, b1);
                const int coff = lm_col0 ^ (kk ? 16 : 0);
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    if (mt * 16 < cnt) {
                        uint32_t xv[4];
                        ldmatrix_x4(xv, &sm.p.sA[cs][mt * 16 + lm_r][coff]);
                        mma_m16n8k16_f16(acc[mt][0], xv, b0);
                        mma_m16n8k16_f16(acc[mt][1], xv, b1);
                    }
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();  // Drain cp.async pipeline before aliasing sm.p as sm.red.

        // Load sv after K-loop so register pressure stays strictly zero-spill.
        float sv[4];
        load_f16x4(w2_svh + static_cast<std::size_t>(e) * hidden + nb * 128 + 4 * lane, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] *= k_had_scale;

#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt * 16 >= cnt) break;
            for (int rlo = 0; rlo < 16; rlo += 8) {
                const int buf = rlo >> 3;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sc = wn * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&sm.red[buf][g][sc]) =
                        rlo ? make_float2(acc[mt][h][2], acc[mt][h][3])
                            : make_float2(acc[mt][h][0], acc[mt][h][1]);
                }
                __syncthreads();

                const int r = mt * 16 + rlo + wn;
                if (r < cnt) {
                    const float4 f = *reinterpret_cast<const float4*>(&sm.red[buf][wn][4 * lane]);
                    float v[4] = {f.x, f.y, f.z, f.w};
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] *= sv[j];
                    const int dst = work.pair_dst[td.pair_begin + m0 + r];
                    store_bf16x4(
                        down_bf16 + static_cast<std::size_t>(dst) * hidden + nb * 128 + 4 * lane,
                        v);
                }
            }
        }
        if (m0 + k_bm < td.pairs) __syncthreads();
    }
}

bool ranges_overlap(std::uintptr_t a, std::size_t a_bytes, std::uintptr_t b,
                    std::size_t b_bytes) noexcept {
    return a < b + b_bytes && b < a + a_bytes;
}

unsigned compute_row_tiles(const char* op, int tokens, const RouteWork& work) {
    const Shape& s = work.shape;
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr > 0 && s.top_k > 0 && s.experts > 0,
                 std::string(op) + ": invalid route tile args");
    const std::int64_t pairs =
        static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
    const std::int64_t row_tiles =
        (pairs + static_cast<std::int64_t>(tr) - 1) / static_cast<std::int64_t>(tr) +
        static_cast<std::int64_t>(s.experts);
    SEPPIA_CHECK(row_tiles > 0 && row_tiles <= 65535,
                 std::string(op) + ": row_tiles exceeds gridDim.y limit");
    return static_cast<unsigned>(row_tiles);
}

template <int K, GuMode Mode>
void launch_exl3_prefill_gu_mode(bool nongated, GatedAct act, dim3 grid, const uint32_t* w13,
                                 const __half* xh_g, const __half* xh_u, const __half* svh,
                                 const __half* w2_suh, const RouteWork& work, __half* out_xh,
                                 __nv_bfloat16* out_bf, int hidden, int inter, float act_clamp,
                                 cudaStream_t stream) {
    if constexpr (Mode != GuMode::split_pair_xh) {
        if (nongated) {
            exl3_moe_prefill_gu_v2_kernel<K, true, GatedAct::swiglu, Mode>
                <<<grid, 256, 0, stream>>>(w13, xh_g, xh_u, svh, w2_suh, work, out_xh, out_bf,
                                           hidden, inter, act_clamp);
            return;
        }
    }
    detail::dispatch_gated_act(act, [&](auto act_c) {
        exl3_moe_prefill_gu_v2_kernel<K, false, std::decay_t<decltype(act_c)>::value, Mode>
            <<<grid, 256, 0, stream>>>(w13, xh_g, xh_u, svh, w2_suh, work, out_xh, out_bf, hidden,
                                       inter, act_clamp);
    });
}

void launch_exl3_gu_v2(const char* op, GuMode mode, const Expert& expert, const uint16_t* xh_g,
                       const uint16_t* xh_u, int tokens, const RouteWork& work,
                       uint16_t* act_xh_f16, cudaStream_t stream, uint16_t* opt_act_bf16) {
    SEPPIA_CHECK(tokens >= 0, std::string(op) + ": negative tokens");
    if (tokens == 0) return;
    const Shape& s = work.shape;
    SEPPIA_CHECK(exl3_prefill_v2_supported(expert, s),
                 std::string(op) + ": expert/shape unsupported");
    SEPPIA_CHECK(expert.w13 != nullptr && expert.w13_scale != nullptr && expert.w13_svh != nullptr &&
                     expert.w2_scale != nullptr,
                 std::string(op) + ": null weight pointer");
    SEPPIA_CHECK(xh_g != nullptr && act_xh_f16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr && work.pair_token != nullptr &&
                     work.pair_dst != nullptr,
                 std::string(op) + ": null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w13) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(xh_g) & 15u) == 0u,
                 std::string(op) + ": cp.async inputs must be 16-byte aligned");
    if (mode == GuMode::split_pair_xh) {
        SEPPIA_CHECK(xh_u != nullptr && (reinterpret_cast<std::uintptr_t>(xh_u) & 15u) == 0u,
                     std::string(op) + ": split_gu_suh requires 16-byte aligned xh_u_pairs");
    }
    const unsigned row_tiles = compute_row_tiles(op, tokens, work);
    const dim3 grid(static_cast<unsigned>(s.inter >> 7), row_tiles);
    auto* w13 = static_cast<const uint32_t*>(expert.w13);
    auto* xh_g_ptr = reinterpret_cast<const __half*>(xh_g);
    auto* xh_u_ptr = reinterpret_cast<const __half*>(xh_u);
    auto* svh = static_cast<const __half*>(expert.w13_svh);
    auto* w2_suh = static_cast<const __half*>(expert.w2_scale);
    auto* out_xh = reinterpret_cast<__half*>(act_xh_f16);
    auto* out_bf = reinterpret_cast<__nv_bfloat16*>(opt_act_bf16);
    const bool nongated = (expert.gate_up == GateUpLayout::nongated);
    const GatedAct act = detail::resolve_gated_act(s);
    detail::dispatch_exl3_moe_bits(expert.exl3_w13_bits, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        switch (mode) {
            case GuMode::token_xh:
                launch_exl3_prefill_gu_mode<K, GuMode::token_xh>(
                    nongated, act, grid, w13, xh_g_ptr, nullptr, svh, w2_suh, work, out_xh, out_bf,
                    s.hidden, s.inter, s.act_clamp, stream);
                break;
            case GuMode::pair_xh:
                launch_exl3_prefill_gu_mode<K, GuMode::pair_xh>(
                    nongated, act, grid, w13, xh_g_ptr, nullptr, svh, w2_suh, work, out_xh, out_bf,
                    s.hidden, s.inter, s.act_clamp, stream);
                break;
            case GuMode::split_pair_xh:
                launch_exl3_prefill_gu_mode<K, GuMode::split_pair_xh>(
                    false, act, grid, w13, xh_g_ptr, xh_u_ptr, svh, w2_suh, work, out_xh, out_bf,
                    s.hidden, s.inter, s.act_clamp, stream);
                break;
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool exl3_prefill_v2_supported(const Expert& expert, const Shape& shape) noexcept {
    if (shape.swiglu_limit > 0.0f) return false;
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (expert.w13_format != QuantFormat::exl3 ||
        expert.w2_format != QuantFormat::exl3) {
        return false;
    }
    if (!exl3::is_supported_moe_bits(expert.exl3_w13_bits) ||
        !exl3::is_supported_moe_bits(expert.exl3_w2_bits)) {
        return false;
    }
    if (expert.exl3_codebook != static_cast<uint8_t>(Exl3Codebook::mcg)) return false;
    constexpr uint8_t k_req = k_exl3_flag_moe_strips;
    if ((expert.exl3_flags & k_req) != k_req) return false;
    if ((expert.exl3_flags & k_exl3_flag_shared_w13_suh) != 0u &&
        (expert.exl3_flags & k_exl3_flag_shared_gu_suh) != 0u) {
        return false;
    }
    return shape.hidden > 0 && shape.inter > 0 && (shape.hidden % 128) == 0 &&
           (shape.inter % 128) == 0;
}

void exl3_prefill_rot_x(const uint16_t* x_bf16, int tokens, const void* w13_suh_f16,
                        uint16_t* xh_f16, int hidden, cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_prefill_rot_x: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && w13_suh_f16 != nullptr && xh_f16 != nullptr &&
                     hidden > 0 && (hidden % 128) == 0,
                 "moe::exl3_prefill_rot_x: invalid args");
    const unsigned gx = static_cast<unsigned>(((hidden >> 7) + 3) / 4);
    exl3_moe_prefill_rot_x_kernel<<<dim3(gx, static_cast<unsigned>(tokens)), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __half*>(w13_suh_f16),
        reinterpret_cast<__half*>(xh_f16), hidden);
    CUDA_CHECK(cudaGetLastError());
}

void exl3_prefill_rot_pairs(const Expert& expert, const uint16_t* x_bf16, int tokens,
                            const RouteWork& work, uint16_t* xh_g_pairs_f16,
                            uint16_t* xh_u_pairs_f16, cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_prefill_rot_pairs: negative tokens");
    if (tokens == 0) return;
    const Shape& s = work.shape;
    SEPPIA_CHECK((expert.exl3_flags & k_exl3_flag_shared_w13_suh) == 0u,
                 "moe::exl3_prefill_rot_pairs: shared_w13_suh must use exl3_prefill_rot_x");
    const bool split_gu = exl3_prefill_split_gu_suh(expert);
    SEPPIA_CHECK(x_bf16 != nullptr && expert.w13_scale != nullptr && xh_g_pairs_f16 != nullptr &&
                     (!split_gu || xh_u_pairs_f16 != nullptr) && work.tiles_n != nullptr &&
                     work.tiles != nullptr && work.pair_token != nullptr,
                 "moe::exl3_prefill_rot_pairs: null pointer");
    SEPPIA_CHECK(s.hidden > 0 && (s.hidden % 128) == 0 && s.top_k > 0 && s.experts > 0,
                 "moe::exl3_prefill_rot_pairs: invalid shape");
    const std::uintptr_t x_addr = reinterpret_cast<std::uintptr_t>(x_bf16);
    const std::uintptr_t g_addr = reinterpret_cast<std::uintptr_t>(xh_g_pairs_f16);
    const std::uintptr_t u_addr = reinterpret_cast<std::uintptr_t>(xh_u_pairs_f16);
    SEPPIA_CHECK((g_addr & 15u) == 0u && (!split_gu || (u_addr & 15u) == 0u),
                 "moe::exl3_prefill_rot_pairs: output buffers must be 16-byte aligned");
    const std::size_t x_bytes =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(uint16_t);
    const std::size_t plane_bytes = exl3_prefill_rot_pair_plane_bytes(tokens, s);
    SEPPIA_CHECK(plane_bytes > 0, "moe::exl3_prefill_rot_pairs: pair buffer byte overflow");
    SEPPIA_CHECK(!ranges_overlap(x_addr, x_bytes, g_addr, plane_bytes),
                 "moe::exl3_prefill_rot_pairs: xh_g_pairs_f16 must not alias x_bf16");
    if (split_gu) {
        SEPPIA_CHECK(!ranges_overlap(x_addr, x_bytes, u_addr, plane_bytes) &&
                         !ranges_overlap(g_addr, plane_bytes, u_addr, plane_bytes),
                     "moe::exl3_prefill_rot_pairs: xh_u_pairs_f16 must not alias x_bf16 or xh_g_pairs_f16");
    }
    const unsigned row_tiles = compute_row_tiles("moe::exl3_prefill_rot_pairs", tokens, work);
    const unsigned gx = static_cast<unsigned>(((s.hidden >> 7) + 3) / 4);
    const dim3 grid(gx, row_tiles);
    auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* suh_ptr = static_cast<const __half*>(expert.w13_scale);
    auto* g_ptr = reinterpret_cast<__half*>(xh_g_pairs_f16);
    auto* u_ptr = reinterpret_cast<__half*>(xh_u_pairs_f16);
    if (split_gu) {
        exl3_moe_prefill_rot_pairs_kernel<true><<<grid, 128, 0, stream>>>(
            x_ptr, suh_ptr, work, g_ptr, u_ptr, s.hidden);
    } else {
        exl3_moe_prefill_rot_pairs_kernel<false><<<grid, 128, 0, stream>>>(
            x_ptr, suh_ptr, work, g_ptr, nullptr, s.hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

void exl3_wgemm_gate_up_v2(const Expert& expert, const uint16_t* xh_f16, int tokens,
                           const RouteWork& work, uint16_t* act_xh_f16, cudaStream_t stream,
                           uint16_t* opt_act_bf16) {
    SEPPIA_CHECK((expert.exl3_flags & k_exl3_flag_shared_w13_suh) != 0u,
                 "moe::exl3_wgemm_gate_up_v2: per-expert w13_suh must use exl3_wgemm_gate_up_v2_pairs");
    launch_exl3_gu_v2("moe::exl3_wgemm_gate_up_v2", GuMode::token_xh, expert, xh_f16, nullptr,
                      tokens, work, act_xh_f16, stream, opt_act_bf16);
}

void exl3_wgemm_gate_up_v2_pairs(const Expert& expert, const uint16_t* xh_g_pairs_f16,
                                 const uint16_t* xh_u_pairs_f16, int tokens, const RouteWork& work,
                                 uint16_t* act_xh_f16, cudaStream_t stream,
                                 uint16_t* opt_act_bf16) {
    SEPPIA_CHECK((expert.exl3_flags & k_exl3_flag_shared_w13_suh) == 0u,
                 "moe::exl3_wgemm_gate_up_v2_pairs: shared_w13_suh must use exl3_wgemm_gate_up_v2");
    const GuMode mode =
        exl3_prefill_split_gu_suh(expert) ? GuMode::split_pair_xh : GuMode::pair_xh;
    launch_exl3_gu_v2("moe::exl3_wgemm_gate_up_v2_pairs", mode, expert, xh_g_pairs_f16,
                      xh_u_pairs_f16, tokens, work, act_xh_f16, stream, opt_act_bf16);
}

void exl3_wgemm_down_v2(const Expert& expert, const uint16_t* act_xh_f16, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, cudaStream_t stream,
                        Exl3DownTile tile) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_wgemm_down_v2: negative tokens");
    if (tokens == 0) return;
    const Shape& s = work.shape;
    SEPPIA_CHECK(exl3_prefill_v2_supported(expert, s),
                 "moe::exl3_wgemm_down_v2: expert/shape unsupported");
    SEPPIA_CHECK(expert.w2 != nullptr && expert.w2_svh != nullptr,
                 "moe::exl3_wgemm_down_v2: null weight pointer");
    SEPPIA_CHECK(act_xh_f16 != nullptr && down_bf16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr && work.pair_dst != nullptr,
                 "moe::exl3_wgemm_down_v2: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w2) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(act_xh_f16) & 15u) == 0u,
                 "moe::exl3_wgemm_down_v2: cp.async inputs must be 16-byte aligned");
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    const unsigned row_tiles = compute_row_tiles("moe::exl3_wgemm_down_v2", tokens, work);
    const dim3 grid(static_cast<unsigned>(s.hidden >> 7), row_tiles);
    const bool use_bm128 = pick_exl3_down_tile(tokens, tr, s, tile) == Exl3DownTile::bm128;
    detail::dispatch_exl3_moe_bits(expert.exl3_w2_bits, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        auto* w2_ptr = static_cast<const uint32_t*>(expert.w2);
        auto* act_ptr = reinterpret_cast<const __half*>(act_xh_f16);
        auto* svh_ptr = static_cast<const __half*>(expert.w2_svh);
        auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(down_bf16);
        if (use_bm128) {
            exl3_moe_prefill_down_v2_kernel<K, 128>
                <<<grid, 256, 0, stream>>>(w2_ptr, act_ptr, svh_ptr, work, out_ptr, s.hidden,
                                           s.inter);
        } else {
            exl3_moe_prefill_down_v2_kernel<K, 64>
                <<<grid, 256, 0, stream>>>(w2_ptr, act_ptr, svh_ptr, work, out_ptr, s.hidden,
                                           s.inter);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
