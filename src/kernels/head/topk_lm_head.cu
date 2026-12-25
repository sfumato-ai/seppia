#include "kernels/head/topk_lm_head.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"
#include "kernels/dense/weight_tile_dp4a.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::head {
namespace {

using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_max;
using seppia::kernels::warp_reduce_sum;
using seppia::kernels::common::warp_bitonic_merge32_desc;
using seppia::kernels::common::warp_bitonic_sort32_asc;

template <bool BlockMajor = false>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_topk_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float* __restrict__ q8_d,
                            uint32_t zero_opaque) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m * nblocks;
    if (idx >= total) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    pdl_wait_fenced(zero_opaque);
    const float xf = __bfloat162float(
        pdl_ldg_dep_bf16(x + static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
                         static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)));
    const float amax = warp_reduce_max(fabsf(xf));
    float d = 0.0f;
    float inv_d = 0.0f;
    const bool valid = valid_quant_amax(amax);
    quant_scale_pair(amax, 127.0f, d, inv_d);
    const int32_t q = valid ? max(-127, min(127, __float2int_rn(xf * inv_d))) : 0;
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    pdl_launch_dependents();
    if ((lane & 3) == 0) {
        const int32_t packed = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if constexpr (BlockMajor) {
            const std::size_t half = static_cast<std::size_t>(lane >> 4);
            const std::size_t word = static_cast<std::size_t>((lane >> 2) & 3);
            const std::size_t dst =
                ((static_cast<std::size_t>(b) * 2u + half) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)) *
                    4u +
                word;
            q8_qs[dst] = packed;
        } else {
            q8_qs[static_cast<std::size_t>(idx) * 8u + static_cast<std::size_t>(lane >> 2)] =
                packed;
        }
    }
    if (lane == 0) {
        if constexpr (BlockMajor) {
            q8_d[static_cast<std::size_t>(b) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)] = d;
        } else {
            q8_d[idx] = d;
        }
    }
}

template <int M, int Threads>
__device__ __forceinline__ void q6k_topk_write_stage(const float (&sm_vals)[M][k_topk_max_k],
                                                     const int32_t (&sm_ids)[M][k_topk_max_k],
                                                     int top_k, int tid,
                                                     float* __restrict__ stage_vals,
                                                     int32_t* __restrict__ stage_ids,
                                                     int chunk_offset = 0, int total_chunks = 0) {
    const int n_blocks = (total_chunks > 0) ? total_chunks : static_cast<int>(gridDim.x);
    const int blk = chunk_offset + static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += Threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

template <int M, int RedStride>
__device__ __forceinline__ void q6k_topk_ballot_insert(float (&red_row)[M][RedStride],
                                                       float (&sm_vals)[M][k_topk_max_k],
                                                       int32_t (&sm_ids)[M][k_topk_max_k],
                                                       float (&sm_kth_val)[M],
                                                       int32_t (&sm_kth_id)[M], float sum, int r0,
                                                       int valid_vocab, int top_k, int tid,
                                                       int lane) {
    const int pm = tid >> 4;
    const int pr = tid & 15;
    float v = -INFINITY;
    bool pass = false;
    if (pm < M && (r0 + pr) < valid_vocab) {
        v = __bfloat162float(__float2bfloat16_rn(sum));
        pass = seppia::kernels::common::topk_better(v, r0 + pr, sm_kth_val[pm], sm_kth_id[pm]);
    }
    const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, pass);
    if (warp_mask != 0u) {
        if (pm < M) red_row[pm][pr] = v;
        __syncwarp();
        if (pr == 0 && pm < M) {
            uint32_t mm = (lane == 0) ? (warp_mask & 0xFFFFu) : (warp_mask >> 16);
            while (mm != 0u) {
                const int ri = __ffs(static_cast<int>(mm)) - 1;
                mm &= (mm - 1u);
                const float cv = red_row[pm][ri];
                const int cid = r0 + ri;
                if (seppia::kernels::common::topk_better(cv, cid, sm_kth_val[pm], sm_kth_id[pm])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k, cv,
                                                              cid);
                    sm_kth_val[pm] = sm_vals[pm][top_k - 1];
                    sm_kth_id[pm] = sm_ids[pm][top_k - 1];
                }
            }
        }
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
q6k_topk_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                int32_t* __restrict__ stage_ids, uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    __shared__ float sm_vals[k_warps][M][k_topk_max_k];
    __shared__ int32_t sm_ids[k_warps][M][k_topk_max_k];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < k_warps * M * top_k; i += 256) {
        const int w_idx = i / (M * top_k);
        const int rem = i - w_idx * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w_idx][pm][pk] = -INFINITY;
        sm_ids[w_idx][pm][pk] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g = lane & 7;
    const int is = g >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int sc_shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float kth_val[M];
    int32_t kth_id[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        kth_val[mi] = -INFINITY;
        kth_id[mi] = 0x7FFFFFFF;
    }

    const int stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = static_cast<int>(blockIdx.x) * k_warps + warp; row < valid_vocab;
         row += stride) {
        float acc[M];
#pragma unroll
        for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;

        const int phys_row = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const std::size_t row_blk0 =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        for (int c = 0; c < nchunks; ++c) {
            const std::size_t global_blk = row_blk0 + static_cast<std::size_t>(c);
            uint32_t u0 = 0u, u1 = 0u;
            bool odd = false;
            seppia::kernels::dense::load_q6k_raw_warp<Evict>(w_data, global_blk, wpol, lane, u0,
                                                             u1, odd);
            const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
            const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
            const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
            const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
            const uint32_t vl =
                odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
            const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
            const float d = seppia::kernels::quant_f16_to_f32(
                static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
            const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
            const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
            const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
            const int32_t q_lo =
                static_cast<int32_t>(seppia::kernels::q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
            const int32_t q_hi =
                static_cast<int32_t>(seppia::kernels::q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
            const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
            const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
            const float ds_lo =
                d * static_cast<float>(static_cast<int8_t>((sc_lo_w >> sc_shift) & 0xFFu));
            const float ds_hi =
                d * static_cast<float>(static_cast<int8_t>((sc_hi_w >> sc_shift) & 0xFFu));
            const int blk_base = c << 3;
#pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_lo);
                const std::size_t b_hi =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_hi);
                const int32_t dp_lo = __dp4a(q_lo, pdl_ldg_dep_i32(q8_qs + b_lo * 8u + g), 0);
                const int32_t dp_hi = __dp4a(q_hi, pdl_ldg_dep_i32(q8_qs + b_hi * 8u + g), 0);
                acc[mi] =
                    fmaf(ds_lo * pdl_ldg_dep_f32(q8_d + b_lo), static_cast<float>(dp_lo), acc[mi]);
                acc[mi] =
                    fmaf(ds_hi * pdl_ldg_dep_f32(q8_d + b_hi), static_cast<float>(dp_hi), acc[mi]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const float v = __bfloat162float(__float2bfloat16_rn(warp_reduce_sum(acc[mi])));
            if (lane == 0 && seppia::kernels::common::topk_better(v, row, kth_val[mi], kth_id[mi])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi], sm_ids[warp][mi],
                                                          top_k, v, row);
                kth_val[mi] = sm_vals[warp][mi][top_k - 1];
                kth_id[mi] = sm_ids[warp][mi][top_k - 1];
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        for (int w_idx = 1; w_idx < k_warps; ++w_idx) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w_idx][tid][pk];
                const int32_t id = sm_ids[w_idx][tid][pk];
                if (seppia::kernels::common::topk_better(v, id, sm_vals[0][tid][top_k - 1],
                                                         sm_ids[0][tid][top_k - 1])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid],
                                                              top_k, v, id);
                }
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    q6k_topk_write_stage<M, 256>(sm_vals[0], sm_ids[0], top_k, tid, stage_vals, stage_ids);
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, M == 7 ? 7 : 8)
q6k_topk_mma_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                    int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                    const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                    int32_t* __restrict__ stage_ids, uint32_t zero_opaque) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;
    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            float ds[k_tile_rows][17];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_topk_max_k];
    __shared__ int32_t sm_ids[M][k_topk_max_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab; r0 += stride) {
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] = (row < valid_vocab)
                               ? ((row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row)
                               : 0;
        }

        uint32_t u0_r[4];
        uint32_t u1_r[4];
        bool odd_r[4];
        if (nchunks > 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t global_blk =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks);
                seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                    w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < nchunks; ++c) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                seppia::kernels::dense::unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane,
                                                           sm.q.w[r_local], sm.q.ds[r_local]);
            }
            __syncthreads();
            if (c + 1 < nchunks) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::size_t global_blk =
                        static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                        static_cast<std::size_t>(c + 1);
                    seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                        w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
                }
            }

            const int blk_base = c << 3;
#pragma unroll
            for (int ws = 0; ws < 2; ++ws) {
                const int sb = warp * 2 + ws;
                const float xd0 =
                    (2 * t < M) ? pdl_ldg_dep_f32(q8_d + (2 * t) * nblocks + blk_base + sb) : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? pdl_ldg_dep_f32(q8_d + (2 * t + 1) * nblocks + blk_base + sb)
                                    : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t qa = sm.q.w[rg][sb * 8 + p * 4 + t];
                    const uint32_t qb = sm.q.w[rg + 8][sb * 8 + p * 4 + t];
                    const uint32_t bx =
                        (rg < M)
                            ? static_cast<uint32_t>(pdl_ldg_dep_i32(
                                  q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                            : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    const uint32_t a_op[4] = {qa, qb, 0u, 0u};
                    seppia::kernels::mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds[rg][2 * sb + p];
                    const float ds_b = sm.q.ds[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
            __syncthreads();
        }

        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm.red[warp][m0][rg] = acc[0];
            sm.red[warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm.red[warp][m1][rg] = acc[1];
            sm.red[warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();

        const int pm = tid >> 4;
        const int pr = tid & 15;
        const float sum = (pm < M && (r0 + pr) < valid_vocab)
                              ? (sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                                 sm.red[3][pm][pr])
                              : 0.0f;
        q6k_topk_ballot_insert<M>(sm.red[0], sm_vals, sm_ids, sm_kth_val, sm_kth_id, sum, r0,
                                  valid_vocab, top_k, tid, lane);
        __syncthreads();
    }

    pdl_launch_dependents();
    q6k_topk_write_stage<M, 128>(sm_vals, sm_ids, top_k, tid, stage_vals, stage_ids);
}

template <int M, int ChunksPerStep, bool Gather, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
q6k_topk_mma_cpasync_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                            int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                            const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                            int32_t* __restrict__ stage_ids, uint32_t zero_opaque,
                            int start_row = 0, int chunk_offset = 0, int total_chunks = 0) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_tile_rows = 16;
    constexpr int k_step_bytes =
        ChunksPerStep * static_cast<int>(sizeof(seppia::kernels::BlockQ6_K));
    constexpr int k_u4_row = (k_step_bytes + 14 + 15) / 16;
    // Stride 15 (60 u32 = 28 mod 32) or 29 (116 u32 = 20 mod 32) avoids bank conflicts across rg=0..7.
    constexpr int k_stride = k_u4_row + 1;

    union TileSmem {
        struct {
            uint4 raw[2][k_tile_rows][k_stride];
            uint8_t off[2][k_tile_rows];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_topk_max_k];
    __shared__ int32_t sm_ids[M][k_topk_max_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;
    const int half = lw >> 1;
    const int q = lw & 1;

    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const std::size_t row_bytes =
        static_cast<std::size_t>(nchunks) * sizeof(seppia::kernels::BlockQ6_K);
    const std::uintptr_t w_base = reinterpret_cast<std::uintptr_t>(w_data);
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int r_a = tid / k_u4_row;
    const int o_a = tid - r_a * k_u4_row;
    const int idx_b = tid + k_threads;
    const bool has_b = idx_b < k_tile_rows * k_u4_row;
    const int r_b = has_b ? (idx_b / k_u4_row) : 0;
    const int o_b = has_b ? (idx_b - r_b * k_u4_row) : 0;

    auto load_xd = [&](int mi, int blk) { return __ldg(q8_d + mi * nblocks + blk); };

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = start_row + static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab;
         r0 += stride) {
        const int row_a = r0 + r_a;
        const int phys_a =
            (row_a < valid_vocab)
                ? (Gather ? seppia::kernels::ld_ro_weight_i32(row_map + row_a) : row_a)
                : 0;
        const int row_b = r0 + r_b;
        const int phys_b =
            (has_b && row_b < valid_vocab)
                ? (Gather ? seppia::kernels::ld_ro_weight_i32(row_map + row_b) : row_b)
                : 0;
        const std::uintptr_t base_a = w_base + static_cast<std::size_t>(phys_a) * row_bytes;
        const std::uintptr_t base_b = w_base + static_cast<std::size_t>(phys_b) * row_bytes;

        auto issue_stage = [&](int step, int st) {
            const std::size_t step_off = static_cast<std::size_t>(step) * k_step_bytes;
            seppia::kernels::l2::cp_async16_slice<Evict>(
                &sm.q.raw[st][r_a][o_a], &sm.q.off[st][r_a], base_a + step_off, k_step_bytes, o_a,
                wpol);
            if (has_b) {
                seppia::kernels::l2::cp_async16_slice<Evict>(
                    &sm.q.raw[st][r_b][o_b], &sm.q.off[st][r_b], base_b + step_off, k_step_bytes,
                    o_b, wpol);
            }
            seppia::kernels::cp_async_commit();
        };

        if (nsteps > 0) issue_stage(0, 0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int step = 0; step < nsteps; ++step) {
            const int st = step & 1;
            if (step + 1 < nsteps) {
                issue_stage(step + 1, st ^ 1);
                seppia::kernels::cp_async_wait<1>();
            } else {
                seppia::kernels::cp_async_wait<0>();
            }
            __syncthreads();

            const uint8_t* pa = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg]) +
                                sm.q.off[st][rg] + cip * sizeof(seppia::kernels::BlockQ6_K);
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg + 8]) +
                                sm.q.off[st][rg + 8] + cip * sizeof(seppia::kernels::BlockQ6_K);
            const int blk_base = (step * ChunksPerStep + cip) << 3;
            seppia::kernels::dense::mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base,
                                                          q8_qs, load_xd, acc);
            if (step + 2 < nsteps) __syncthreads();
        }

        const float sum = seppia::kernels::dense::mma_cpasync_reduce_row<M, k_warps>(
            sm.red, acc, tid, warp, rg, t, r0, valid_vocab);
        q6k_topk_ballot_insert<M>(sm.red[0], sm_vals, sm_ids, sm_kth_val, sm_kth_id, sum, r0,
                                  valid_vocab, top_k, tid, lane);
        __syncthreads();
    }

    pdl_launch_dependents();
    q6k_topk_write_stage<M, k_threads>(sm_vals, sm_ids, top_k, tid, stage_vals, stage_ids,
                                       chunk_offset, total_chunks);
}

template <int M>
__global__ void __launch_bounds__(256, 3)
s8tc_q6k_hot_tail_topk_kernel(const seppia::kernels::dense::detail::S8tcTileQ6_K* __restrict__ w_tiles,
                              const int32_t* __restrict__ row_map, int cols, int total_vocab,
                              int top_k, const int32_t* __restrict__ q8_qs,
                              const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                              int32_t* __restrict__ stage_ids, int start_row, int chunk_offset,
                              int total_chunks, uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    constexpr int k_threads = k_warps * 32;
    __shared__ int32_t sm_qs[64][M][9];
    __shared__ float sm_d[64][M];
    __shared__ float sm_vals[k_warps][M][k_topk_max_k];
    __shared__ int32_t sm_ids[k_warps][M][k_topk_max_k];
    __shared__ float sm_kth_v[k_warps][M];
    __shared__ int32_t sm_kth_i[k_warps][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int gth = lane & 3;
    const int nblocks = cols >> 5;
    const bool use_smem_x = (nblocks <= 64);

    for (int i = tid; i < k_warps * M * top_k; i += k_threads) {
        const int w = i / (M * top_k);
        const int rem = i - w * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w][pm][pk] = -INFINITY;
        sm_ids[w][pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < k_warps * M; i += k_threads) {
        const int w = i / M;
        const int pm = i - w * M;
        sm_kth_v[w][pm] = -INFINITY;
        sm_kth_i[w][pm] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    if (use_smem_x) {
        for (int i = tid; i < M * nblocks * 8; i += k_threads) {
            const int m = i / (nblocks * 8);
            const int rem = i - m * (nblocks * 8);
            sm_qs[rem >> 3][m][rem & 7] = pdl_ldg_dep_i32(q8_qs + i);
        }
        for (int i = tid; i < M * nblocks; i += k_threads) {
            const int m = i / nblocks;
            const int b = i - m * nblocks;
            sm_d[b][m] = pdl_ldg_dep_f32(q8_d + i);
        }
    }
    __syncthreads();

    const int row_stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = start_row + static_cast<int>(blockIdx.x) * k_warps + warp; row < total_vocab;
         row += row_stride) {
        const int phys = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const int tile_idx = phys >> 4;
        const int r_in_tile = phys & 15;
        const int gid = r_in_tile & 7;
        const int is_hi_row = r_in_tile >> 3;
        const int t_lane = gid * 4 + gth;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int b0 = 0; b0 < nblocks; b0 += 8) {
            const int blk = b0 + g;
            if (blk < nblocks) {
                const auto* st = w_tiles + static_cast<std::size_t>(tile_idx) * nblocks + blk;
                const uint32_t ql = is_hi_row ? seppia::kernels::ld_ro_weight_u32(&st->ql[t_lane].y)
                                              : seppia::kernels::ld_ro_weight_u32(&st->ql[t_lane].x);
                const uint32_t qh =
                    seppia::kernels::ld_ro_weight_u32(&st->qh[t_lane]) >> (is_hi_row ? 4 : 0);
                const uint32_t sc_bits = seppia::kernels::ld_ro_weight_u32(
                    reinterpret_cast<const uint32_t*>(&st->sc[r_in_tile]));
                const float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&sc_bits));
                const int32_t w_lo = __vsub4(
                    static_cast<int>((ql & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
                const int32_t w_hi = __vsub4(
                    static_cast<int>(((ql >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)),
                    0x20202020);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int32_t x_lo, x_hi;
                    float xd;
                    if (use_smem_x) {
                        x_lo = sm_qs[blk][m][gth];
                        x_hi = sm_qs[blk][m][gth + 4];
                        xd = sm_d[blk][m];
                    } else {
                        const std::size_t qb = (static_cast<std::size_t>(m) * nblocks + blk) * 8u;
                        x_lo = pdl_ldg_dep_i32(q8_qs + qb + gth);
                        x_hi = pdl_ldg_dep_i32(q8_qs + qb + gth + 4);
                        xd = pdl_ldg_dep_f32(q8_d + static_cast<std::size_t>(m) * nblocks + blk);
                    }
                    const int32_t d_lo = __dp4a(w_lo, x_lo, 0);
                    const int32_t d_hi = __dp4a(w_hi, x_hi, 0);
                    acc[m] = fmaf(
                        xd, fmaf(sc.x, static_cast<float>(d_lo), sc.y * static_cast<float>(d_hi)),
                        acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0 &&
                seppia::kernels::common::topk_better(s, row, sm_kth_v[warp][m], sm_kth_i[warp][m])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][m], sm_ids[warp][m], top_k,
                                                          s, row);
                sm_kth_v[warp][m] = sm_vals[warp][m][top_k - 1];
                sm_kth_i[warp][m] = sm_ids[warp][m][top_k - 1];
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        for (int w = 1; w < k_warps; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][tid][k];
                if (id == 0x7FFFFFFF) break;
                const float val = sm_vals[w][tid][k];
                if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][tid][top_k - 1],
                                                          sm_ids[0][tid][top_k - 1])) {
                    break;
                }
                seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid], top_k,
                                                          val, id);
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
}

__device__ __forceinline__ void warp_topk_insert_ballot(bool pass, float v, int32_t id, int lane,
                                                        int top_k, float* warp_vals,
                                                        int32_t* warp_ids, float* cand_vals,
                                                        int32_t* cand_ids, float& kth_val,
                                                        int32_t& kth_id) {
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
    if (mask == 0u) return;
    if (pass) {
        cand_vals[lane] = v;
        cand_ids[lane] = id;
    }
    __syncwarp();
    if (lane == 0) {
        while (mask != 0u) {
            const int b = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float cv = cand_vals[b];
            const int32_t cid = cand_ids[b];
            if (seppia::kernels::common::topk_better(cv, cid, warp_vals[top_k - 1],
                                                     warp_ids[top_k - 1])) {
                seppia::kernels::common::insert_topk_smem(warp_vals, warp_ids, top_k, cv, cid);
            }
        }
    }
    __syncwarp();
    kth_val = warp_vals[top_k - 1];
    kth_id = warp_ids[top_k - 1];
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids,
                   uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_warps][k_topk_max_k];
    __shared__ int32_t sm_ids[k_warps][k_topk_max_k];
    __shared__ float sm_cvals[k_warps][32];
    __shared__ int32_t sm_cids[k_warps][32];

    if (lane < top_k) {
        sm_vals[warp][lane] = -INFINITY;
        sm_ids[warp][lane] = 0x7FFFFFFF;
    }
    __syncwarp();
    pdl_wait_fenced(zero_opaque);

    float kth_val = -INFINITY;
    int32_t kth_id = 0x7FFFFFFF;
    const float* row_ptr =
        logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    for (int base = begin + warp * 32; base < end; base += k_warps * 32) {
        const int idx = base + lane;
        const bool in_bounds = idx < end;
        const float v = in_bounds ? pdl_ldg_dep_f32(row_ptr + idx) : -INFINITY;
        const bool pass =
            in_bounds && seppia::kernels::common::topk_better(v, idx, kth_val, kth_id);
        warp_topk_insert_ballot(pass, v, idx, lane, top_k, sm_vals[warp], sm_ids[warp],
                                sm_cvals[warp], sm_cids[warp], kth_val, kth_id);
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
        float kv = sm_vals[0][top_k - 1];
        int32_t ki = sm_ids[0][top_k - 1];
        for (int w = 1; w < k_warps; ++w) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w][pk];
                const int32_t id = sm_ids[w][pk];
                if (!seppia::kernels::common::topk_better(v, id, kv, ki)) break;
                seppia::kernels::common::insert_topk_smem(sm_vals[0], sm_ids[0], top_k, v, id);
                kv = sm_vals[0][top_k - 1];
                ki = sm_ids[0][top_k - 1];
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[0][tid];
        stage_ids[out_idx] = sm_ids[0][tid];
    }
}

__global__ void __launch_bounds__(512)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   const int32_t* __restrict__ row_map, int num_chunks, int top_k,
                   float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out,
                   uint32_t zero_opaque) {
    static_assert(k_topk_max_k == 32);
    constexpr int k_warps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);

    __shared__ float sm_vals[k_warps][k_topk_max_k];
    __shared__ int32_t sm_ids[k_warps][k_topk_max_k];
    pdl_wait_fenced(zero_opaque);

    float cur_v = -INFINITY;
    int32_t cur_id = 0x7FFFFFFF;
    for (int base = warp * 32; base < total; base += k_warps * 32) {
        const int i = base + lane;
        const bool in_bounds = i < total;
        const float in_v =
            in_bounds ? pdl_ldg_dep_f32(stage_vals + row_off + static_cast<std::size_t>(i))
                      : -INFINITY;
        const int32_t in_id =
            in_bounds ? pdl_ldg_dep_i32(stage_ids + row_off + static_cast<std::size_t>(i))
                      : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, cur_v, top_k - 1);
        const int32_t kth_id = __shfl_sync(0xFFFFFFFFu, cur_id, top_k - 1);
        const bool pass = in_bounds && (in_id != 0x7FFFFFFF) &&
                          seppia::kernels::common::topk_better(in_v, in_id, kth_v, kth_id);
        if (__ballot_sync(0xFFFFFFFFu, pass) == 0u) continue;
        float cand_v = pass ? in_v : -INFINITY;
        int32_t cand_id = pass ? in_id : 0x7FFFFFFF;
        warp_bitonic_sort32_asc(cand_v, cand_id, lane);
        if (seppia::kernels::common::topk_better(cand_v, cand_id, cur_v, cur_id)) {
            cur_v = cand_v;
            cur_id = cand_id;
        }
        warp_bitonic_merge32_desc(cur_v, cur_id, lane);
        if (lane >= top_k) {
            cur_v = -INFINITY;
            cur_id = 0x7FFFFFFF;
        }
    }
    sm_vals[warp][lane] = cur_v;
    sm_ids[warp][lane] = cur_id;
    __syncthreads();

#pragma unroll
    for (int step = 8; step >= 1; step >>= 1) {
        if (warp < step) {
            const int partner = warp + step;
            float v = sm_vals[warp][lane];
            int32_t id = sm_ids[warp][lane];
            const float pv = sm_vals[partner][31 - lane];
            const int32_t pi = sm_ids[partner][31 - lane];
            if (seppia::kernels::common::topk_better(pv, pi, v, id)) {
                v = pv;
                id = pi;
            }
            warp_bitonic_merge32_desc(v, id, lane);
            sm_vals[warp][lane] = (lane < top_k) ? v : -INFINITY;
            sm_ids[warp][lane] = (lane < top_k) ? id : 0x7FFFFFFF;
        }
        __syncthreads();
    }

    pdl_launch_dependents();
    if (tid < top_k) {
        float v = sm_vals[0][tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        int32_t tok_id = sm_ids[0][tid];
        if (tok_id == 0x7FFFFFFF || tok_id < 0) {
            tok_id = 0;
        } else if (row_map != nullptr) {
            tok_id = seppia::kernels::ld_ro_weight_i32(row_map + tok_id);
            if (tok_id < 0) tok_id = 0;
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = tok_id;
        unary_logits_out[out_idx] = v;
    }
}

template <int MM, int Chunks, bool Gather>
void launch_q6k_topk_cpasync_g(dim3 grid, cudaStream_t stream, const uint8_t* w_bytes,
                               const int32_t* row_map, int k, int valid_vocab, int top_k,
                               const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                               int32_t* stage_ids, int start_row = 0, int chunk_offset = 0,
                               int total_chunks = 0) {
    auto fn = q6k_topk_mma_cpasync_kernel<MM, Chunks, Gather, seppia::kernels::l2::Evict::first>;
    static const cudaError_t carve =
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    CUDA_CHECK(carve);
    CUDA_CHECK(pdl_launch(fn, grid, dim3(static_cast<unsigned>(Chunks * 128)), 0, stream,
                          false, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                          q8_d_ws, stage_vals, stage_ids, start_row, chunk_offset, total_chunks,
                          0u));
}

template <int MM, int Chunks>
void launch_q6k_topk_cpasync(dim3 grid, cudaStream_t stream, const uint8_t* w_bytes,
                             const int32_t* row_map, int k, int valid_vocab, int top_k,
                             const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                             int32_t* stage_ids, int start_row = 0, int chunk_offset = 0,
                             int total_chunks = 0) {
    if (row_map != nullptr) {
        launch_q6k_topk_cpasync_g<MM, Chunks, true>(grid, stream, w_bytes, row_map, k, valid_vocab,
                                                    top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids,
                                                    start_row, chunk_offset, total_chunks);
    } else {
        launch_q6k_topk_cpasync_g<MM, Chunks, false>(grid, stream, w_bytes, nullptr, k, valid_vocab,
                                                     top_k, q8_qs_ws, q8_d_ws, stage_vals,
                                                     stage_ids, start_row, chunk_offset,
                                                     total_chunks);
    }
}

template <int MM>
void prewarm_topk_m() noexcept {
    (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(s8tc_q6k_hot_tail_topk_kernel<MM>),
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (MM >= 2) {
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                q6k_topk_mma_cpasync_kernel<MM, 1, false, seppia::kernels::l2::Evict::first>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                q6k_topk_mma_cpasync_kernel<MM, 1, true, seppia::kernels::l2::Evict::first>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
}

}  // namespace

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_q6k_topk_max_m && top_k >= 1 && top_k <= k_topk_max_k &&
           w.format == weights::DenseFormat::q6_k &&
           (w.layout == weights::DenseLayout::row_major ||
            w.layout == weights::DenseLayout::s8tc_16x32) &&
           w.rows > 0 && w.cols > 0 && (w.cols % 256) == 0 &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u);
}

void prewarm_topk_attributes() {
    static std::once_flag once;
    std::call_once(once, [] {
        prewarm_topk_m<1>();
        prewarm_topk_m<2>();
        prewarm_topk_m<3>();
        prewarm_topk_m<4>();
        prewarm_topk_m<5>();
        prewarm_topk_m<6>();
        prewarm_topk_m<7>();
        prewarm_topk_m<8>();
        (void)cudaGetLastError();
    });
}

void q6k_lm_head_topk(const void* x_bf16, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (m <= 0) return;
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && q8_qs_ws != nullptr && q8_d_ws != nullptr &&
                     stage_vals != nullptr && stage_ids != nullptr,
                 "head::q6k_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q6k_lm_head_topk(w, m, top_k) && k == w.cols &&
                     valid_vocab >= top_k && valid_vocab <= w.rows,
                 "head::q6k_lm_head_topk: invalid shape or format");
    const int nblocks = k >> 5;
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const bool pdl = pdl_device_enabled();
    CUDA_CHECK(pdl_launch(quantize_x_q8_1_topk_kernel<false>, qgrid, dim3(128), 0, stream, pdl,
                          x, m, k, nblocks, q8_qs_ws, q8_d_ws, 0u));

    const int n_blocks = q6k_topk_blocks(valid_vocab);
    const dim3 grid(static_cast<unsigned>(n_blocks));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(w_bytes) & 15u) == 0u;
    const bool is_s8tc = (w.layout == weights::DenseLayout::s8tc_16x32);
    for (int m_off = 0; m_off < m; m_off += 8) {
        const int chunk = std::min(8, m - m_off);
        const int32_t* qs_p = q8_qs_ws + static_cast<std::size_t>(m_off) * nblocks * 8u;
        const float* d_p = q8_d_ws + static_cast<std::size_t>(m_off) * nblocks;
        float* sv_p = stage_vals + static_cast<std::size_t>(m_off) * n_blocks * top_k;
        int32_t* si_p = stage_ids + static_cast<std::size_t>(m_off) * n_blocks * top_k;
        auto launch = [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            if (is_s8tc) {
                auto hfn = s8tc_q6k_hot_tail_topk_kernel<k_m>;
                static const cudaError_t hcarve =
                    cudaFuncSetAttribute(hfn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                CUDA_CHECK(hcarve);
                CUDA_CHECK(pdl_launch(
                    hfn, grid, dim3(256), 0, stream, pdl,
                    reinterpret_cast<const seppia::kernels::dense::detail::S8tcTileQ6_K*>(w_bytes),
                    w.row_map, k, valid_vocab, top_k, qs_p, d_p, sv_p, si_p, 0, 0, n_blocks, 0u));
            } else if constexpr (k_m >= 2) {
                if (aligned16) {
                    launch_q6k_topk_cpasync<k_m, 1>(grid, stream, w_bytes, w.row_map, k, valid_vocab,
                                                   top_k, qs_p, d_p, sv_p, si_p);
                } else {
                    CUDA_CHECK(pdl_launch(q6k_topk_mma_kernel<k_m, seppia::kernels::l2::Evict::first>,
                                          grid, dim3(128), 0, stream, pdl, w_bytes, w.row_map, k,
                                          valid_vocab, top_k, qs_p, d_p, sv_p, si_p, 0u));
                }
            } else {
                CUDA_CHECK(pdl_launch(q6k_topk_kernel<k_m, seppia::kernels::l2::Evict::first>, grid,
                                      dim3(256), 0, stream, pdl, w_bytes, w.row_map, k, valid_vocab,
                                      top_k, qs_p, d_p, sv_p, si_p, 0u));
            }
        };
        switch (chunk) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: SEPPIA_CHECK(false, "head::q6k_lm_head_topk: chunk must be in 1..8");
        }
    }
}

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "head::topk_merge: null pointer");
    SEPPIA_CHECK(num_chunks >= 1 && top_k >= 1 && top_k <= k_topk_max_k,
                 "head::topk_merge: invalid shape");
    CUDA_CHECK(pdl_launch(topk_stage2_kernel, dim3(static_cast<unsigned>(rows)), dim3(512), 0,
                          stream, pdl_device_enabled(), stage_vals, stage_ids, row_map, num_chunks,
                          top_k, output_multiplier, pre_softcap, cand_ids_out, unary_logits_out,
                          0u));
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "head::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= top_k && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_topk_max_k,
                 "head::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    CUDA_CHECK(pdl_launch(topk_stage1_kernel, grid1, dim3(256), 0, stream, pdl_device_enabled(),
                          logits, valid_vocab, row_stride, top_k, stage_vals, stage_ids, 0u));
    topk_merge(stage_vals, stage_ids, rows, k_topk_chunks, top_k, output_multiplier, pre_softcap,
               cand_ids_out, unary_logits_out, stream, row_map);
}

}  // namespace seppia::kernels::head
