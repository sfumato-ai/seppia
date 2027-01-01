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
    single_xh = 0,
    split_xh = 1,
    raw_bf16 = 2,
};

// 2-bit XOR swizzle across 4x16B chunks per BK=32 FP16 row avoids ldmatrix.x4 bank conflicts.
// Note: ((row + 64) >> 1) & 3 == (row >> 1) & 3, so k_bm=128 shares one column index across rows.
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

// Hoists per-expert Hadamard input rotation out of gu_v2's K-loop (executed once per routed pair
// instead of redundantly across every N-block CTA) and emits contiguous pair-indexed FP16 rows.
template <bool SplitGu>
__global__ void __launch_bounds__(128)
exl3_moe_prefill_rot_pairs_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __half* __restrict__ w13_suh, RouteWork work,
                                  __half* __restrict__ xh_pairs, int hidden,
                                  std::size_t pair_plane_elems) {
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
            store_f16x4(xh_pairs + dst_off, vg);
            if constexpr (SplitGu) {
                float vu[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) vu[j] = xraw[j] * su[j];
                fwht128(vu, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) vu[j] *= k_had_scale;
                store_f16x4(xh_pairs + pair_plane_elems + dst_off, vu);
            }
        } else {
            const float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            store_f16x4(xh_pairs + dst_off, z4);
            if constexpr (SplitGu) {
                store_f16x4(xh_pairs + pair_plane_elems + dst_off, z4);
            }
        }
    }
}

template <int K, bool Nongated, GatedAct Act, GuMode Mode, int k_bm>
__global__ void __launch_bounds__(256, 2)
exl3_moe_prefill_gu_v2_kernel(const uint32_t* __restrict__ w13,
                              const void* __restrict__ x_in,
                              const __half* __restrict__ w13_suh,
                              const __half* __restrict__ w13_svh,
                              const __half* __restrict__ w2_suh,
                              RouteWork work, __half* __restrict__ act_xh,
                              __nv_bfloat16* __restrict__ opt_act_bf16,
                              int hidden, int inter, float act_clamp,
                              std::size_t pair_plane_elems, bool mode_flag) {
    static_assert(K == 2 || K == 3 || K == 4);
    static_assert(!(Nongated && Act != GatedAct::swiglu));
    static_assert(!(Nongated && Mode == GuMode::split_xh));
    static_assert((Mode == GuMode::raw_bf16 && k_bm == (Nongated ? 64 : 32)) ||
                  (Mode != GuMode::raw_bf16 && k_bm == 64));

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
    struct PipeRaw {
        // +8 half pad (272B stride) eliminates 8-way ldmatrix_x4 SMEM bank conflicts.
        __half sA[k_red_halves][k_bm][136];
        uint32_t sW[3][k_ring_u32];
    };
    using Pipe = std::conditional_t<Mode == GuMode::single_xh, PipeSingle,
                                    std::conditional_t<Mode == GuMode::split_xh, PipeSplit, PipeRaw>>;
    union Smem {
        Pipe p;
        // Double-buffered epilogue staging halves __syncthreads() count (1 per 8 rows).
        float red[2][k_red_halves][8][128];
    };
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
    const auto* xh = static_cast<const __half*>(x_in);
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x_in);

    const int a_row0 = tid >> 2;
    const int a_c8 = tid & 3;
    const int a_dst_col = swz32_f16(a_row0, a_c8);
    const int lm_r = lane & 15;
    const int lm_c8 = lane >> 4;
    const int lm_col0 = swz32_f16(lm_r, lm_c8);
    const int lm_col1 = swz32_f16(lm_r, lm_c8 + 2);
    const int col = nb * 128 + 4 * lane;
    const bool needs_tok_sh =
        (Mode == GuMode::raw_bf16) || (Mode == GuMode::single_xh && !mode_flag);

    for (int m0 = 0; m0 < td.pairs; m0 += k_bm) {
        const int cnt = (td.pairs - m0) < k_bm ? (td.pairs - m0) : k_bm;
        if (needs_tok_sh) {
            if (tid < k_bm) {
                tok_sh[tid] = (tid < cnt) ? work.pair_token[td.pair_begin + m0 + tid] : -1;
            }
            __syncthreads();
        }

        int a_src_bytes = 0;
        const __half* a_g_ptr = xh;
        if constexpr (Mode == GuMode::single_xh) {
            const int idx = mode_flag ? (td.pair_begin + m0 + a_row0) : tok_sh[a_row0];
            const bool ok = mode_flag ? (a_row0 < cnt) : (idx >= 0);
            a_src_bytes = ok ? 16 : 0;
            a_g_ptr = ok ? (xh + static_cast<std::size_t>(idx) * hidden + a_c8 * 8) : xh;
        } else if constexpr (Mode == GuMode::split_xh) {
            const bool ok = (a_row0 < cnt);
            const std::size_t off =
                static_cast<std::size_t>(td.pair_begin + m0 + a_row0) * hidden + a_c8 * 8;
            a_src_bytes = ok ? 16 : 0;
            a_g_ptr = ok ? (xh + off) : xh;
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
                if constexpr (Mode == GuMode::single_xh) {
                    cp_async16(&sm.p.sA[st][a_row0][a_dst_col],
                               a_g_ptr + (a_src_bytes ? st * 32 : 0), a_src_bytes);
                } else if constexpr (Mode == GuMode::split_xh) {
                    const int off = a_src_bytes ? st * 32 : 0;
                    const std::size_t u_off = a_src_bytes ? pair_plane_elems : std::size_t{0};
                    cp_async16(&sm.p.sA[st][0][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                    cp_async16(&sm.p.sA[st][1][a_row0][a_dst_col], a_g_ptr + u_off + off,
                               a_src_bytes);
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
                if constexpr (Mode == GuMode::single_xh) {
                    cp_async16(&sm.p.sA[ns][a_row0][a_dst_col],
                               a_g_ptr + (a_src_bytes ? nxt * 32 : 0), a_src_bytes);
                } else if constexpr (Mode == GuMode::split_xh) {
                    const int off = a_src_bytes ? nxt * 32 : 0;
                    const std::size_t u_off = a_src_bytes ? pair_plane_elems : std::size_t{0};
                    cp_async16(&sm.p.sA[ns][0][a_row0][a_dst_col], a_g_ptr + off, a_src_bytes);
                    cp_async16(&sm.p.sA[ns][1][a_row0][a_dst_col], a_g_ptr + u_off + off,
                               a_src_bytes);
                }
                if (do_load_w) {
                    cp_async16(sm.p.sW[ns] + w_dst_u32,
                               w_base + static_cast<std::size_t>(nxt) * k_half_u32, 16);
                }
            }
            cp_async_commit();  // Unconditional commit keeps cp.async wait_group depth balanced on tail steps.

            if constexpr (Mode == GuMode::raw_bf16) {
                if ((i & 3) == 0) {
                    const int k128 = (i >> 2) * 128;
                    const bool split_suh = (!Nongated && !mode_flag);
                    const std::size_t suh_e_off =
                        (split_suh ? (static_cast<std::size_t>(e) * 2u) : static_cast<std::size_t>(e)) *
                            hidden +
                        k128 + 4 * lane;
                    float sg_suh[4];
                    load_f16x4(w13_suh + suh_e_off, sg_suh);
                    float su_suh[4];
                    if constexpr (!Nongated) {
                        if (split_suh) load_f16x4(w13_suh + suh_e_off + hidden, su_suh);
                    }
                    for (int r = wn; r < k_bm; r += 8) {
                        if (r < cnt && tok_sh[r] >= 0) {
                            float xraw[4];
                            load_bf16x4(x_bf16 + static_cast<std::size_t>(tok_sh[r]) * hidden +
                                            k128 + 4 * lane,
                                        xraw);
                            float vg[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) vg[j] = xraw[j] * sg_suh[j];
                            fwht128(vg, lane);
#pragma unroll
                            for (int j = 0; j < 4; ++j) vg[j] *= k_had_scale;
                            store_f16x4(&sm.p.sA[0][r][4 * lane], vg);
                            if constexpr (!Nongated) {
                                if (split_suh) {
                                    float vu[4];
#pragma unroll
                                    for (int j = 0; j < 4; ++j) vu[j] = xraw[j] * su_suh[j];
                                    fwht128(vu, lane);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) vu[j] *= k_had_scale;
                                    store_f16x4(&sm.p.sA[1][r][4 * lane], vu);
                                }
                            }
                        } else {
                            const float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            store_f16x4(&sm.p.sA[0][r][4 * lane], z4);
                            if constexpr (!Nongated) {
                                if (split_suh) store_f16x4(&sm.p.sA[1][r][4 * lane], z4);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            const int cs = i % 3;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t bg0[2], bg1[2], bu0[2], bu1[2];
                const int toff = (kk * 8 + wn) * k_tw;
                smem_decode_mcg<K>(sm.p.sW[cs] + toff, lane, bg0, bg1);
                if constexpr (!Nongated) {
                    smem_decode_mcg<K>(sm.p.sW[cs] + k_half_u32 + toff, lane, bu0, bu1);
                }
                if constexpr (Mode == GuMode::single_xh) {
                    const int coff = (kk == 0) ? lm_col0 : lm_col1;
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
                } else if constexpr (Mode == GuMode::split_xh) {
                    const int coff = (kk == 0) ? lm_col0 : lm_col1;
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
                    const int k_off = ((i & 3) * 2 + kk) * 16 + lm_c8 * 8;
#pragma unroll
                    for (int mt = 0; mt < k_mt; ++mt) {
                        if (mt * 16 < cnt) {
                            uint32_t xv[4];
                            ldmatrix_x4(xv, &sm.p.sA[0][mt * 16 + lm_r][k_off]);
                            mma_m16n8k16_f16(acc_g[mt][0], xv, bg0);
                            mma_m16n8k16_f16(acc_g[mt][1], xv, bg1);
                            if constexpr (!Nongated) {
                                if (!mode_flag) {
                                    ldmatrix_x4(xv, &sm.p.sA[1][mt * 16 + lm_r][k_off]);
                                }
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

        float sg[4];
        float su[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Nongated) {
            load_f16x4(w13_svh + static_cast<std::size_t>(e) * inter + col, sg);
#pragma unroll
            for (int j = 0; j < 4; ++j) sg[j] *= k_had_scale;
        } else {
            load_f16x4(w13_svh + (static_cast<std::size_t>(e) * 2u + 0u) * inter + col, sg);
            load_f16x4(w13_svh + (static_cast<std::size_t>(e) * 2u + 1u) * inter + col, su);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sg[j] *= k_had_scale;
                su[j] *= k_had_scale;
            }
        }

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
                    float act[4];
                    if constexpr (Nongated) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            act[j] = detail::squared_relu_tanh_act(gv[j] * sg[j], act_clamp);
                        }
                    } else {
                        const float4 fu =
                            *reinterpret_cast<const float4*>(&sm.red[buf][1][wn][4 * lane]);
                        float uv[4] = {fu.x, fu.y, fu.z, fu.w};
                        fwht128(uv, lane);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            act[j] = exl3_swiglu<Act>(gv[j] * sg[j], uv[j] * su[j]);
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
                    load_f16x4(w2_suh + static_cast<std::size_t>(e) * inter + col, s2);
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

    union Smem {
        struct {
            __half sA[3][k_bm][32];
            uint32_t sW[3][k_stage_u32];
        } p;
        // Double-buffered epilogue staging halves __syncthreads() count (1 per 8 rows).
        float red[2][8][128];
    };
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
    const int lm_c8 = lane >> 4;
    const int lm_col0 = swz32_f16(lm_r, lm_c8);
    const int lm_col1 = swz32_f16(lm_r, lm_c8 + 2);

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
                const int coff = (kk == 0) ? lm_col0 : lm_col1;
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

template <int K, GuMode Mode, int k_bm_gated>
void launch_exl3_prefill_gu_mode(bool nongated, GatedAct act, dim3 grid, const uint32_t* w13,
                                 const void* x_in, const __half* w13_suh, const __half* svh,
                                 const __half* w2_suh, const RouteWork& work, __half* out_xh,
                                 __nv_bfloat16* out_bf, int hidden, int inter, float act_clamp,
                                 std::size_t pair_plane_elems, bool mode_flag,
                                 cudaStream_t stream) {
    if constexpr (Mode != GuMode::split_xh) {
        if (nongated) {
            constexpr int k_bm_ng = (Mode == GuMode::raw_bf16) ? 64 : k_bm_gated;
            exl3_moe_prefill_gu_v2_kernel<K, true, GatedAct::swiglu, Mode, k_bm_ng>
                <<<grid, 256, 0, stream>>>(w13, x_in, w13_suh, svh, w2_suh, work, out_xh, out_bf,
                                           hidden, inter, act_clamp, pair_plane_elems, mode_flag);
            return;
        }
    }
    detail::dispatch_gated_act(act, [&](auto act_c) {
        exl3_moe_prefill_gu_v2_kernel<K, false, std::decay_t<decltype(act_c)>::value, Mode,
                                      k_bm_gated><<<grid, 256, 0, stream>>>(
            w13, x_in, w13_suh, svh, w2_suh, work, out_xh, out_bf, hidden, inter, act_clamp,
            pair_plane_elems, mode_flag);
    });
}

void validate_exl3_gu_v2_common(const char* op, const Expert& expert, const uint16_t* x_in,
                                const RouteWork& work, const uint16_t* act_xh_f16) {
    const Shape& s = work.shape;
    SEPPIA_CHECK(exl3_prefill_v2_supported(expert, s),
                 std::string(op) + ": expert/shape unsupported");
    SEPPIA_CHECK(expert.w13 != nullptr && expert.w13_scale != nullptr && expert.w13_svh != nullptr &&
                     expert.w2_scale != nullptr,
                 std::string(op) + ": null weight pointer");
    SEPPIA_CHECK(x_in != nullptr && act_xh_f16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr && work.pair_token != nullptr &&
                     work.pair_dst != nullptr,
                 std::string(op) + ": null pointer");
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

void exl3_prefill_rot_pairs(const uint16_t* x_bf16, int tokens, const void* w13_suh_f16,
                            const RouteWork& work, uint16_t* xh_pairs_f16, bool split_gu_suh,
                            cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_prefill_rot_pairs: negative tokens");
    if (tokens == 0) return;
    const Shape& s = work.shape;
    SEPPIA_CHECK(x_bf16 != nullptr && w13_suh_f16 != nullptr && xh_pairs_f16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     work.pair_token != nullptr,
                 "moe::exl3_prefill_rot_pairs: null pointer");
    SEPPIA_CHECK(s.hidden > 0 && (s.hidden % 128) == 0 && s.top_k > 0 && s.experts > 0,
                 "moe::exl3_prefill_rot_pairs: invalid shape");
    const std::uintptr_t x_addr = reinterpret_cast<std::uintptr_t>(x_bf16);
    const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(xh_pairs_f16);
    SEPPIA_CHECK((out_addr & 15u) == 0u,
                 "moe::exl3_prefill_rot_pairs: xh_pairs_f16 must be 16-byte aligned");
    const std::size_t x_bytes =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(uint16_t);
    const std::size_t out_bytes = exl3_prefill_rot_pairs_bytes(tokens, s, split_gu_suh);
    SEPPIA_CHECK(out_bytes > 0, "moe::exl3_prefill_rot_pairs: pair buffer byte overflow");
    SEPPIA_CHECK((out_addr >= x_addr + x_bytes) || (x_addr >= out_addr + out_bytes),
                 "moe::exl3_prefill_rot_pairs: xh_pairs_f16 must not alias x_bf16");
    const unsigned row_tiles = compute_row_tiles("moe::exl3_prefill_rot_pairs", tokens, work);
    const unsigned gx = static_cast<unsigned>(((s.hidden >> 7) + 3) / 4);
    const dim3 grid(gx, row_tiles);
    const std::size_t pair_plane_elems =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.top_k) *
        static_cast<std::size_t>(s.hidden);
    auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* suh_ptr = static_cast<const __half*>(w13_suh_f16);
    auto* out_ptr = reinterpret_cast<__half*>(xh_pairs_f16);
    if (split_gu_suh) {
        exl3_moe_prefill_rot_pairs_kernel<true><<<grid, 128, 0, stream>>>(
            x_ptr, suh_ptr, work, out_ptr, s.hidden, pair_plane_elems);
    } else {
        exl3_moe_prefill_rot_pairs_kernel<false><<<grid, 128, 0, stream>>>(
            x_ptr, suh_ptr, work, out_ptr, s.hidden, pair_plane_elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void exl3_wgemm_gate_up_v2(const Expert& expert, const uint16_t* xh_f16, int tokens,
                           const RouteWork& work, uint16_t* act_xh_f16, cudaStream_t stream,
                           uint16_t* opt_act_bf16) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_wgemm_gate_up_v2: negative tokens");
    if (tokens == 0) return;
    validate_exl3_gu_v2_common("moe::exl3_wgemm_gate_up_v2", expert, xh_f16, work, act_xh_f16);
    const Shape& s = work.shape;
    const unsigned row_tiles = compute_row_tiles("moe::exl3_wgemm_gate_up_v2", tokens, work);
    const dim3 grid(static_cast<unsigned>(s.inter >> 7), row_tiles);
    auto* w13 = static_cast<const uint32_t*>(expert.w13);
    auto* w13_suh = static_cast<const __half*>(expert.w13_scale);
    auto* svh = static_cast<const __half*>(expert.w13_svh);
    auto* w2_suh = static_cast<const __half*>(expert.w2_scale);
    auto* out_xh = reinterpret_cast<__half*>(act_xh_f16);
    auto* out_bf = reinterpret_cast<__nv_bfloat16*>(opt_act_bf16);
    const bool nongated = (expert.gate_up == GateUpLayout::nongated);
    const GatedAct act = detail::resolve_gated_act(s);
    const bool shared_suh = (expert.exl3_flags & k_exl3_flag_shared_w13_suh) != 0u;
    const bool shared_gu_suh = (expert.exl3_flags & k_exl3_flag_shared_gu_suh) != 0u;
    detail::dispatch_exl3_moe_bits(expert.exl3_w13_bits, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        if (shared_suh) {
            launch_exl3_prefill_gu_mode<K, GuMode::single_xh, 64>(
                nongated, act, grid, w13, xh_f16, w13_suh, svh, w2_suh, work, out_xh, out_bf,
                s.hidden, s.inter, s.act_clamp, 0u, false, stream);
        } else {
            launch_exl3_prefill_gu_mode<K, GuMode::raw_bf16, 32>(
                nongated, act, grid, w13, xh_f16, w13_suh, svh, w2_suh, work, out_xh, out_bf,
                s.hidden, s.inter, s.act_clamp, 0u, shared_gu_suh, stream);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void exl3_wgemm_gate_up_v2_pairs(const Expert& expert, const uint16_t* xh_pairs_f16, int tokens,
                                 const RouteWork& work, uint16_t* act_xh_f16, cudaStream_t stream,
                                 uint16_t* opt_act_bf16) {
    SEPPIA_CHECK(tokens >= 0, "moe::exl3_wgemm_gate_up_v2_pairs: negative tokens");
    if (tokens == 0) return;
    validate_exl3_gu_v2_common("moe::exl3_wgemm_gate_up_v2_pairs", expert, xh_pairs_f16, work,
                               act_xh_f16);
    SEPPIA_CHECK((expert.exl3_flags & k_exl3_flag_shared_w13_suh) == 0u,
                 "moe::exl3_wgemm_gate_up_v2_pairs: shared_w13_suh must use exl3_wgemm_gate_up_v2");
    const Shape& s = work.shape;
    const unsigned row_tiles =
        compute_row_tiles("moe::exl3_wgemm_gate_up_v2_pairs", tokens, work);
    const dim3 grid(static_cast<unsigned>(s.inter >> 7), row_tiles);
    auto* w13 = static_cast<const uint32_t*>(expert.w13);
    auto* w13_suh = static_cast<const __half*>(expert.w13_scale);
    auto* svh = static_cast<const __half*>(expert.w13_svh);
    auto* w2_suh = static_cast<const __half*>(expert.w2_scale);
    auto* out_xh = reinterpret_cast<__half*>(act_xh_f16);
    auto* out_bf = reinterpret_cast<__nv_bfloat16*>(opt_act_bf16);
    const bool nongated = (expert.gate_up == GateUpLayout::nongated);
    const GatedAct act = detail::resolve_gated_act(s);
    const bool single_plane =
        nongated || ((expert.exl3_flags & k_exl3_flag_shared_gu_suh) != 0u);
    const std::size_t pair_plane_elems =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.top_k) *
        static_cast<std::size_t>(s.hidden);
    detail::dispatch_exl3_moe_bits(expert.exl3_w13_bits, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        if (single_plane) {
            launch_exl3_prefill_gu_mode<K, GuMode::single_xh, 64>(
                nongated, act, grid, w13, xh_pairs_f16, w13_suh, svh, w2_suh, work, out_xh,
                out_bf, s.hidden, s.inter, s.act_clamp, pair_plane_elems, true, stream);
        } else {
            launch_exl3_prefill_gu_mode<K, GuMode::split_xh, 64>(
                false, act, grid, w13, xh_pairs_f16, w13_suh, svh, w2_suh, work, out_xh, out_bf,
                s.hidden, s.inter, s.act_clamp, pair_plane_elems, true, stream);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void exl3_wgemm_down_v2(const Expert& expert, const uint16_t* act_xh_f16, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, cudaStream_t stream) {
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
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    const unsigned row_tiles = compute_row_tiles("moe::exl3_wgemm_down_v2", tokens, work);
    const dim3 grid(static_cast<unsigned>(s.hidden >> 7), row_tiles);
    const bool use_bm128 = (tr >= 128);
    detail::dispatch_exl3_moe_bits(expert.exl3_w2_bits, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        if (use_bm128) {
            exl3_moe_prefill_down_v2_kernel<K, 128><<<grid, 256, 0, stream>>>(
                static_cast<const uint32_t*>(expert.w2),
                reinterpret_cast<const __half*>(act_xh_f16),
                static_cast<const __half*>(expert.w2_svh), work,
                reinterpret_cast<__nv_bfloat16*>(down_bf16), s.hidden, s.inter);
        } else {
            exl3_moe_prefill_down_v2_kernel<K, 64><<<grid, 256, 0, stream>>>(
                static_cast<const uint32_t*>(expert.w2),
                reinterpret_cast<const __half*>(act_xh_f16),
                static_cast<const __half*>(expert.w2_svh), work,
                reinterpret_cast<__nv_bfloat16*>(down_bf16), s.hidden, s.inter);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
