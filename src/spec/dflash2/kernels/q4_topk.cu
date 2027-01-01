#include "spec/dflash2/dflash2.h"
#include "spec/dflash2/kernels/device.cuh"

#include "core/check.h"
#include "cuda/check.h"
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
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::spec::dflash2::kernels {
namespace {

using detail::dot_wf4_bf16x4;
using detail::dot_wf8_bf16x8;
using detail::load_dep_u4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_load_dep_u2;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_max;
using seppia::kernels::warp_reduce_sum;

template <bool BlockMajor = false>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_dflash2_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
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
    const bool valid = seppia::kernels::valid_quant_amax(amax);
    seppia::kernels::quant_scale_pair(amax, 127.0f, d, inv_d);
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

struct alignas(16) Q4BlockTile {
    uint2 q[32];
    uint32_t d[8];
};
static_assert(sizeof(Q4BlockTile) == k_q4_tile_bytes);

struct alignas(16) Q4BlockTile2K {
    uint4 q[32];
    uint2 d[8];
};
static_assert(sizeof(Q4BlockTile2K) == 2u * k_q4_tile_bytes);

__device__ __forceinline__ void store_q4_block_paired(Q4BlockTile* __restrict__ dst_tiles,
                                                      int tile_idx, int n_blks, int blk, int lane,
                                                      int gid, int gth, uint32_t q0, uint32_t q1,
                                                      float d0, float d1) {
    auto* row_bytes =
        reinterpret_cast<uint8_t*>(dst_tiles + static_cast<std::size_t>(tile_idx) *
                                                   static_cast<std::size_t>(n_blks));
    const int paired_blks = n_blks & ~1;
    const __half2 dh = seppia::kernels::f32x2_to_f16x2_clamped(d0, d1);
    const uint32_t dh_bits = *reinterpret_cast<const uint32_t*>(&dh);
    if (blk < paired_blks) {
        auto* dst2 = reinterpret_cast<Q4BlockTile2K*>(row_bytes) + (blk >> 1);
        const int half = blk & 1;
        reinterpret_cast<uint2*>(&dst2->q[lane])[half] = make_uint2(q0, q1);
        if (gth == 0) reinterpret_cast<uint32_t*>(&dst2->d[gid])[half] = dh_bits;
    } else {
        auto* dst1 = reinterpret_cast<Q4BlockTile*>(
            row_bytes + static_cast<std::size_t>(paired_blks) * k_q4_tile_bytes);
        dst1->q[lane] = make_uint2(q0, q1);
        if (gth == 0) dst1->d[gid] = dh_bits;
    }
}

__device__ __forceinline__ void quant_q4_lane_pair(const float (&v_lo)[4], const float (&v_hi)[4],
                                                   uint32_t& q_pack, float& d_out) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const bool valid = isfinite(amax) && amax > 1e-12f;
    const float d = valid ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv_d = valid ? (7.0f / amax) : 0.0f;
    d_out = d;
    uint32_t pack = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ql =
            static_cast<uint32_t>(valid ? max(1, min(15, __float2int_rn(v_lo[j] * inv_d) + 8)) : 8);
        const uint32_t qh =
            static_cast<uint32_t>(valid ? max(1, min(15, __float2int_rn(v_hi[j] * inv_d) + 8)) : 8);
        pack |= ((ql | (qh << 4)) << (j * 8));
    }
    q_pack = pack;
}

template <weights::QuantFormat Fmt>
__device__ __forceinline__ void decode_s8tc_word4(uint32_t word, float dw, float dm, bool hi_half,
                                                  float (&out)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Fmt == weights::QuantFormat::q6_k || Fmt == weights::QuantFormat::q3_k) {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = (hi_half ? dm : dw) * static_cast<float>(b);
        } else if constexpr (Fmt == weights::QuantFormat::q4_k ||
                             Fmt == weights::QuantFormat::q5_k) {
            const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
            out[j] = fmaf(dw, static_cast<float>(b), -dm);
        } else {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = dw * static_cast<float>(b);
        }
    }
}

template <weights::QuantFormat Fmt>
__global__ void __launch_bounds__(128)
repack_row_major_to_q4_tiles_kernel(weights::Dense w, int max_rows,
                                    Q4BlockTile* __restrict__ dst_tiles) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int col_lo = blk * 32 + ((gth >> 1) * 8);
    const int col_hi = col_lo + 16;
    const bool hi4 = (gth & 1) != 0;

    auto decode_row = [&](int r, uint32_t& q_pack, float& d_out) {
        float v_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r < max_rows) {
            const float rs = Tile::load_row_scale(w, r);
            float buf8[8];
            const typename Tile::BlockState st_lo =
                Tile::load_block(w, r, col_lo / Tile::k_block_k);
            Tile::decode8_f32(st_lo, col_lo % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_lo[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
            const typename Tile::BlockState st_hi =
                Tile::load_block(w, r, col_hi / Tile::k_block_k);
            Tile::decode8_f32(st_hi, col_hi % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_hi[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
        }
        quant_q4_lane_pair(v_lo, v_hi, q_pack, d_out);
    };

    const int r0 = tile_idx * 16 + gid;
    uint32_t q0 = 0u, q1 = 0u;
    float d0 = 0.0f, d1 = 0.0f;
    decode_row(r0, q0, d0);
    decode_row(r0 + 8, q1, d1);
    store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1);
}

template <weights::QuantFormat Fmt>
__global__ void __launch_bounds__(128)
repack_s8tc_to_q4_tiles_kernel(const uint8_t* __restrict__ src_tiles, int max_rows, int cols,
                               Q4BlockTile* __restrict__ dst_tiles) {
    constexpr std::size_t k_tb = seppia::kernels::dense::detail::s8tc_tile_bytes_ct<Fmt>();
    const int n_blks = cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* tile_ptr =
        src_tiles + (static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) +
                     static_cast<std::size_t>(blk)) *
                        k_tb;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    seppia::kernels::dense::detail::unpack_s8tc_tile<Fmt, seppia::kernels::l2::Evict::none>(
        tile_ptr, lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    const int r0 = tile_idx * 16 + gid;
    float v0_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v0_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r0 < max_rows) {
        decode_s8tc_word4<Fmt>(a0, dw0, dm0, false, v0_lo);
        decode_s8tc_word4<Fmt>(a2, dw0, dm0, true, v0_hi);
    }
    if (r0 + 8 < max_rows) {
        decode_s8tc_word4<Fmt>(a1, dw1, dm1, false, v1_lo);
        decode_s8tc_word4<Fmt>(a3, dw1, dm1, true, v1_hi);
    }
    uint32_t q0 = 0u, q1 = 0u;
    float d0 = 0.0f, d1 = 0.0f;
    quant_q4_lane_pair(v0_lo, v0_hi, q0, d0);
    quant_q4_lane_pair(v1_lo, v1_hi, q1, d1);
    store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1);
}

__device__ __forceinline__ void q4_hot_tail_epilogue(
    bool fast_1row, int tid, int warp, int lane, int m, int top_k, int chunk, int total_chunks,
    float (&sm_vals)[4][8][k_q4_max_top_k], int32_t (&sm_ids)[4][8][k_q4_max_top_k],
    float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    if (fast_1row) {
        for (int idx = tid; idx < m * top_k; idx += 128) {
            const int pm = idx / top_k;
            const int pk = idx - pm * top_k;
            if (pk >= 4) {
                const std::size_t off =
                    (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                     static_cast<std::size_t>(chunk)) *
                        static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(pk);
                stage_vals[off] = -INFINITY;
                stage_ids[off] = 0x7FFFFFFF;
            }
        }
        return;
    }
    (void)warp;
    (void)lane;
    __syncthreads();
    if (tid < m) {
        for (int w = 1; w < 4; ++w) {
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
    for (int idx = tid; idx < m * top_k; idx += 128) {
        const int pm = idx / top_k;
        const int pk = idx - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
}

template <weights::QuantFormat Fmt>
__global__ void __launch_bounds__(128, 4)
q4_hot_tail_row_major_kernel(weights::Dense w, const __nv_bfloat16* __restrict__ x, int m,
                             int total_vocab, int top_k, float* __restrict__ stage_vals,
                             int32_t* __restrict__ stage_ids, int start_row, int chunk_offset,
                             int total_chunks, uint32_t zero_opaque) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    __shared__ float sm_vals[4][8][k_q4_max_top_k];
    __shared__ int32_t sm_ids[4][8][k_q4_max_top_k];

    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_chunk = min(8, m - m_off);
    if (m_chunk <= 0) return;
    x += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(w.cols);
    stage_vals += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                  static_cast<std::size_t>(top_k);
    stage_ids += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                 static_cast<std::size_t>(top_k);
    m = m_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    const int hot_count = total_vocab - start_row;
    const bool fast_1row = (hot_count <= static_cast<int>(gridDim.x) * 4) && (top_k >= 4);

    if (!fast_1row) {
        for (int pm = 0; pm < m; ++pm) {
            if (lane < top_k) {
                sm_vals[warp][pm][lane] = -INFINITY;
                sm_ids[warp][pm][lane] = 0x7FFFFFFF;
            }
        }
        __syncwarp();
    }

    pdl_wait_fenced(zero_opaque);

    const int h_u4 = w.cols >> 3;
    const auto* x4_base = reinterpret_cast<const uint4*>(x);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const int first_row = start_row + static_cast<int>(blockIdx.x) * 4 + warp;

    if (fast_1row) {
        if (first_row < total_vocab) {
            const int phys = (w.row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(w.row_map + first_row) : first_row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, load_dep_u4(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8),
                            acc[mi]);
                    }
                }
            }
            pdl_launch_dependents();
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]) * rs;
                    if (lane == 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = s;
                        stage_ids[off] = first_row;
                    }
                }
            }
        } else {
            pdl_launch_dependents();
            if (lane == 0) {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = -INFINITY;
                        stage_ids[off] = 0x7FFFFFFF;
                    }
                }
            }
        }
    } else {
        for (int row = first_row; row < total_vocab; row += row_stride) {
            const int phys = (w.row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(w.row_map + row) : row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, load_dep_u4(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8),
                            acc[mi]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]) * rs;
                    if (lane == 0 && seppia::kernels::common::topk_better(
                                         s, row, sm_vals[warp][mi][top_k - 1],
                                         sm_ids[warp][mi][top_k - 1])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi],
                                                                  sm_ids[warp][mi], top_k, s, row);
                    }
                }
            }
        }
    }

    q4_hot_tail_epilogue(fast_1row, tid, warp, lane, m, top_k, chunk, total_chunks, sm_vals, sm_ids,
                         stage_vals, stage_ids);
}

template <weights::QuantFormat Fmt>
__global__ void __launch_bounds__(128, 4)
q4_hot_tail_s8tc_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ row_map,
                        int cols, const __nv_bfloat16* __restrict__ x, int m, int total_vocab,
                        int top_k, float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids,
                        int start_row, int chunk_offset, int total_chunks, uint32_t zero_opaque) {
    constexpr std::size_t k_tb = seppia::kernels::dense::detail::s8tc_tile_bytes_ct<Fmt>();
    __shared__ float sm_vals[4][8][k_q4_max_top_k];
    __shared__ int32_t sm_ids[4][8][k_q4_max_top_k];

    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_chunk = min(8, m - m_off);
    if (m_chunk <= 0) return;
    x += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(cols);
    stage_vals += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                  static_cast<std::size_t>(top_k);
    stage_ids += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                 static_cast<std::size_t>(top_k);
    m = m_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int gth = lane & 3;
    const int nblocks = cols >> 5;
    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    const int hot_count = total_vocab - start_row;
    const bool fast_1row = (hot_count <= static_cast<int>(gridDim.x) * 4) && (top_k >= 4);

    if (!fast_1row) {
        for (int pm = 0; pm < m; ++pm) {
            if (lane < top_k) {
                sm_vals[warp][pm][lane] = -INFINITY;
                sm_ids[warp][pm][lane] = 0x7FFFFFFF;
            }
        }
        __syncwarp();
    }

    pdl_wait_fenced(zero_opaque);

    auto score_row = [&](int row, float (&acc)[8]) {
        const int phys = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const int tile_idx = phys >> 4;
        const int r_in_tile = phys & 15;
        const int gid = r_in_tile & 7;
        const int is_hi_row = r_in_tile >> 3;
        const int t_lane = gid * 4 + gth;
        for (int b0 = 0; b0 < nblocks; b0 += 8) {
            const int blk = b0 + g;
            if (blk < nblocks) {
                const uint8_t* tile_ptr =
                    w_tiles +
                    (static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) +
                     static_cast<std::size_t>(blk)) *
                        k_tb;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
                seppia::kernels::dense::detail::unpack_s8tc_tile<Fmt,
                                                                 seppia::kernels::l2::Evict::none>(
                    tile_ptr, t_lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
                const uint32_t u_lo = is_hi_row ? a1 : a0;
                const uint32_t u_hi = is_hi_row ? a3 : a2;
                const float dw = is_hi_row ? dw1 : dw0;
                const float dm = is_hi_row ? dm1 : dm0;
                float v_lo[4], v_hi[4];
                decode_s8tc_word4<Fmt>(u_lo, dw, dm, false, v_lo);
                decode_s8tc_word4<Fmt>(u_hi, dw, dm, true, v_hi);
                const int col_lo = blk * 32 + gth * 4;
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const __nv_bfloat16* xm =
                            x + static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
                            col_lo;
                        acc[mi] = dot_wf4_bf16x4(v_lo, pdl_load_dep_u2(xm), acc[mi]);
                        acc[mi] = dot_wf4_bf16x4(v_hi, pdl_load_dep_u2(xm + 16), acc[mi]);
                    }
                }
            }
        }
    };

    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const int first_row = start_row + static_cast<int>(blockIdx.x) * 4 + warp;

    if (fast_1row) {
        if (first_row < total_vocab) {
            float acc[8] = {};
            score_row(first_row, acc);
            pdl_launch_dependents();
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]);
                    if (lane == 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = s;
                        stage_ids[off] = first_row;
                    }
                }
            }
        } else {
            pdl_launch_dependents();
            if (lane == 0) {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = -INFINITY;
                        stage_ids[off] = 0x7FFFFFFF;
                    }
                }
            }
        }
    } else {
        for (int row = first_row; row < total_vocab; row += row_stride) {
            float acc[8] = {};
            score_row(row, acc);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]);
                    if (lane == 0 && seppia::kernels::common::topk_better(
                                         s, row, sm_vals[warp][mi][top_k - 1],
                                         sm_ids[warp][mi][top_k - 1])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi],
                                                                  sm_ids[warp][mi], top_k, s, row);
                    }
                }
            }
        }
    }

    q4_hot_tail_epilogue(fast_1row, tid, warp, lane, m, top_k, chunk, total_chunks, sm_vals, sm_ids,
                         stage_vals, stage_ids);
}

template <int MB>
__device__ __forceinline__ void q4_mma_block_step(uint32_t qx, uint32_t qy, uint32_t d_bits,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float* __restrict__ q8_d, int blk, int m,
                                                  int rg, int t, int col0, int col1,
                                                  float (&acc)[MB][4]) {
    const uint32_t a[4] = {
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 4) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 4) & 0x0F0F0F0Fu), 0x08080808)),
    };
    const float2 dw = __half22float2(*reinterpret_cast<const __half2*>(&d_bits));
    const std::size_t m_sz = static_cast<std::size_t>(m);
    const std::size_t q_base0 = static_cast<std::size_t>(blk) * 8u * m_sz;
    const std::size_t q_base1 = q_base0 + 4u * m_sz;
    const std::size_t d_base = static_cast<std::size_t>(blk) * m_sz;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        const int row_x = mb * 8 + rg;
        uint32_t b0 = 0u, b1 = 0u;
        if (row_x < m) {
            const std::size_t lane_off =
                static_cast<std::size_t>(row_x) * 4u + static_cast<std::size_t>(t);
            b0 = static_cast<uint32_t>(pdl_ldg_dep_i32(q8_qs + q_base0 + lane_off));
            b1 = static_cast<uint32_t>(pdl_ldg_dep_i32(q8_qs + q_base1 + lane_off));
        }
        int32_t d_int[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int, a, b0, b1);

        const int c0 = mb * 8 + col0;
        const int c1 = mb * 8 + col1;
        const float xd0 = (c0 < m) ? pdl_ldg_dep_f32(q8_d + d_base + c0) : 0.0f;
        const float xd1 = (c1 < m) ? pdl_ldg_dep_f32(q8_d + d_base + c1) : 0.0f;
        acc[mb][0] = fmaf(dw.x * xd0, static_cast<float>(d_int[0]), acc[mb][0]);
        acc[mb][1] = fmaf(dw.x * xd1, static_cast<float>(d_int[1]), acc[mb][1]);
        acc[mb][2] = fmaf(dw.y * xd0, static_cast<float>(d_int[2]), acc[mb][2]);
        acc[mb][3] = fmaf(dw.y * xd1, static_cast<float>(d_int[3]), acc[mb][3]);
    }
}

template <int MB, seppia::kernels::l2::Evict Evict>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(256, MB >= 4 ? 1 : 2)
#else
__global__ void __launch_bounds__(256, 2)
#endif
q4_topk_mma_ksplit_kernel(const Q4BlockTile* __restrict__ q4_tiles, int cols, int prefix_vocab,
                          int m, int top_k, const int32_t* __restrict__ q8_qs,
                          const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids, int q4_blocks, int total_chunks,
                          uint32_t zero_opaque) {
    constexpr int k_groups = 2;
    constexpr int k_warps_per_grp = 4;
    constexpr int k_threads = k_groups * k_warps_per_grp * 32;
    constexpr int k_m_cap = MB * 8;
    __shared__ float sm_red[2][k_groups][k_warps_per_grp][8][17];
    __shared__ float sm_vals[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ int32_t sm_ids[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ float sm_kth_v[k_groups][k_m_cap];
    __shared__ int32_t sm_kth_i[k_groups][k_m_cap];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    const int n_pairs = nblocks >> 1;
    for (int i = tid; i < k_groups * m * top_k; i += k_threads) {
        const int g_idx = i / (m * top_k);
        const int rem = i - g_idx * (m * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[g_idx][pm][pk] = -INFINITY;
        sm_ids[g_idx][pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < k_groups * m; i += k_threads) {
        const int g_idx = i / m;
        const int pm = i - g_idx * m;
        sm_kth_v[g_idx][pm] = -INFINITY;
        sm_kth_i[g_idx][pm] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int grp = tid >> 7;
    const int ltid = tid & 127;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int p0 = (warp * n_pairs) >> 2;
    const int p1 = ((warp + 1) * n_pairs) >> 2;
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x) * k_groups;
    const int n_tile_iters = (n_tiles + tile_stride - 1) / tile_stride;
    for (int it = 0; it < n_tile_iters; ++it) {
        const int tile_idx = it * tile_stride + static_cast<int>(blockIdx.x) * k_groups + grp;
        const bool tile_valid = (tile_idx < n_tiles);
        float acc[MB][4];
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            acc[mb][0] = 0.0f;
            acc[mb][1] = 0.0f;
            acc[mb][2] = 0.0f;
            acc[mb][3] = 0.0f;
        }

        if (tile_valid) {
            const uint64_t wpol = seppia::kernels::l2::policy<Evict>();
            const uint8_t* row_base = reinterpret_cast<const uint8_t*>(q4_tiles) +
                                      static_cast<std::size_t>(tile_idx) *
                                          static_cast<std::size_t>(nblocks) * k_q4_tile_bytes;
            const auto* pairs = reinterpret_cast<const Q4BlockTile2K*>(row_base);
#pragma unroll 1
            for (int p = p0; p < p1; ++p) {
                const uint4 q_cur =
                    seppia::kernels::l2::ld_stream<Evict>(&pairs[p].q[lane], wpol);
                const uint2 d_cur = seppia::kernels::ld_ro_weight_u32x2(&pairs[p].d[rg]);
                q4_mma_block_step<MB>(q_cur.x, q_cur.y, d_cur.x, q8_qs, q8_d, p * 2, m, rg, t,
                                      col0, col1, acc);
                q4_mma_block_step<MB>(q_cur.z, q_cur.w, d_cur.y, q8_qs, q8_d, p * 2 + 1, m, rg, t,
                                      col0, col1, acc);
            }
            if ((nblocks & 1) != 0 && warp == 0) {
                const auto* tail = reinterpret_cast<const Q4BlockTile*>(
                    row_base + static_cast<std::size_t>(n_pairs * 2) * k_q4_tile_bytes);
                const uint2 q_tail =
                    seppia::kernels::l2::ld_stream_u2<Evict>(&tail->q[lane], wpol);
                const uint32_t d_tail = seppia::kernels::ld_ro_weight_u32(&tail->d[rg]);
                q4_mma_block_step<MB>(q_tail.x, q_tail.y, d_tail, q8_qs, q8_d, nblocks - 1, m, rg,
                                      t, col0, col1, acc);
            }
        }

        const int mi = ltid >> 4;
        const int ri = ltid & 15;
        const int half_w = mi & 1;
        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int st = (it * MB + mb) & 1;
            const int c0 = mb * 8 + col0;
            const int c1 = mb * 8 + col1;
            if (c0 < m) {
                sm_red[st][grp][warp][col0][rg] = acc[mb][0];
                sm_red[st][grp][warp][col0][rg + 8] = acc[mb][2];
            }
            if (c1 < m) {
                sm_red[st][grp][warp][col1][rg] = acc[mb][1];
                sm_red[st][grp][warp][col1][rg + 8] = acc[mb][3];
            }
            __syncthreads();

            const int row_m = mb * 8 + mi;
            const bool active = tile_valid && (row_m < m) && (row_id < prefix_vocab);
            const float sum =
                active ? ((sm_red[st][grp][0][mi][ri] + sm_red[st][grp][1][mi][ri]) +
                          (sm_red[st][grp][2][mi][ri] + sm_red[st][grp][3][mi][ri]))
                       : -INFINITY;
            const bool beat = active && seppia::kernels::common::topk_better(
                                            sum, row_id, sm_kth_v[grp][row_m],
                                            sm_kth_i[grp][row_m]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][grp][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k_idx = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        seppia::kernels::common::insert_topk_smem(
                            sm_vals[grp][row_m], sm_ids[grp][row_m], top_k,
                            sm_red[st][grp][0][mi][k_idx], r0 + k_idx);
                    }
                    sm_kth_v[grp][row_m] = sm_vals[grp][row_m][top_k - 1];
                    sm_kth_i[grp][row_m] = sm_ids[grp][row_m][top_k - 1];
                }
            }
        }
    }

    __syncthreads();
    for (int pm = tid; pm < m; pm += k_threads) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = sm_ids[1][pm][k];
            if (id == 0x7FFFFFFF) break;
            const float val = sm_vals[1][pm][k];
            if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][pm][top_k - 1],
                                                      sm_ids[0][pm][top_k - 1])) {
                break;
            }
            seppia::kernels::common::insert_topk_smem(sm_vals[0][pm], sm_ids[0][pm], top_k, val,
                                                      id);
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const int active_blocks = static_cast<int>(gridDim.x);
    for (int i = tid; i < m * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(blockIdx.x)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
    for (int pad_chunk = active_blocks + static_cast<int>(blockIdx.x); pad_chunk < q4_blocks;
         pad_chunk += active_blocks) {
        for (int i = tid; i < m * top_k; i += k_threads) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                 static_cast<std::size_t>(pad_chunk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = -INFINITY;
            stage_ids[off] = 0x7FFFFFFF;
        }
    }
}

bool supports_compact_q4_head_base(const weights::Dense& w) noexcept {
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 32) != 0) return false;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return seppia::kernels::dense::s8tc_supports_format(w.format);
    }
    if (w.layout != weights::DenseLayout::row_major) return false;
    using F = weights::QuantFormat;
    switch (w.format) {
        case F::bf16:
            return true;
        case F::fp8:
        case F::int8:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::fp8_block:
        case F::nvfp4:
            return w.scales != nullptr || w.data == nullptr;
        case F::int4:
            return w.group_elems == 128 && (w.cols % 128) == 0 &&
                   (w.scales != nullptr || w.data == nullptr);
        case F::q4_0:
        case F::q4_1:
        case F::q5_0:
        case F::q5_1:
        case F::q8_0:
        case F::iq4_nl:
        case F::mxfp4:
        case F::q2_0:
            return true;
        case F::q2_k:
        case F::q3_k:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_xs:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

template <weights::QuantFormat Fmt>
void launch_repack_row_major_fmt(const weights::Dense& w, int max_rows, Q4BlockTile* dst,
                                 dim3 grid, Stream stream) {
    repack_row_major_to_q4_tiles_kernel<Fmt><<<grid, 128, 0, stream>>>(w, max_rows, dst);
}

template <weights::QuantFormat Fmt>
void launch_repack_s8tc_fmt(const weights::Dense& w, int max_rows, Q4BlockTile* dst, dim3 grid,
                            Stream stream) {
    repack_s8tc_to_q4_tiles_kernel<Fmt><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), max_rows, w.cols, dst);
}

template <weights::QuantFormat Fmt>
void launch_q4_hot_tail_row_major_fmt(const weights::Dense& hot_w, const __nv_bfloat16* x, int m,
                                      int total_vocab, int top_k, float* stage_vals,
                                      int32_t* stage_ids, int start_row, int chunk_offset,
                                      int total_chunks, dim3 grid, Stream stream) {
    CUDA_CHECK(pdl_launch(q4_hot_tail_row_major_kernel<Fmt>, grid, dim3(128), 0, stream,
                          pdl_device_enabled(), hot_w, x, m, total_vocab, top_k, stage_vals,
                          stage_ids, start_row, chunk_offset, total_chunks, 0u));
}

template <weights::QuantFormat Fmt>
void launch_q4_hot_tail_s8tc_fmt(const weights::Dense& hot_w, const __nv_bfloat16* x, int m,
                                 int total_vocab, int top_k, float* stage_vals,
                                 int32_t* stage_ids, int start_row, int chunk_offset,
                                 int total_chunks, dim3 grid, Stream stream) {
    CUDA_CHECK(pdl_launch(q4_hot_tail_s8tc_kernel<Fmt>, grid, dim3(128), 0, stream,
                          pdl_device_enabled(), static_cast<const uint8_t*>(hot_w.data),
                          hot_w.row_map, hot_w.cols, x, m, total_vocab, top_k, stage_vals,
                          stage_ids, start_row, chunk_offset, total_chunks, 0u));
}

void launch_q4_hot_tail(const __nv_bfloat16* x, int m, int prefix_vocab,
                        const weights::Dense& hot_w, int total_vocab, int top_k, int q4_blocks,
                        int hot_blocks, int total_chunks, float* stage_vals, int32_t* stage_ids,
                        Stream stream) {
    if (hot_blocks <= 0) return;
    const int m_chunks = (m + 7) >> 3;
    const dim3 grid(static_cast<unsigned>(hot_blocks), static_cast<unsigned>(m_chunks));
    using F = weights::QuantFormat;
    if (hot_w.layout == weights::DenseLayout::s8tc_16x32) {
        switch (hot_w.format) {
            case F::q4_0: launch_q4_hot_tail_s8tc_fmt<F::q4_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q5_0: launch_q4_hot_tail_s8tc_fmt<F::q5_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q8_0: launch_q4_hot_tail_s8tc_fmt<F::q8_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q3_k: launch_q4_hot_tail_s8tc_fmt<F::q3_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q4_k: launch_q4_hot_tail_s8tc_fmt<F::q4_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q5_k: launch_q4_hot_tail_s8tc_fmt<F::q5_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q6_k: launch_q4_hot_tail_s8tc_fmt<F::q6_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq4_nl: launch_q4_hot_tail_s8tc_fmt<F::iq4_nl>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq4_xs: launch_q4_hot_tail_s8tc_fmt<F::iq4_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq3_xxs: launch_q4_hot_tail_s8tc_fmt<F::iq3_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq3_s: launch_q4_hot_tail_s8tc_fmt<F::iq3_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::q4_lm_head_topk: unsupported s8tc hot format");
        }
        return;
    }
    switch (hot_w.format) {
        case F::bf16: launch_q4_hot_tail_row_major_fmt<F::bf16>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::fp8: launch_q4_hot_tail_row_major_fmt<F::fp8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int8: launch_q4_hot_tail_row_major_fmt<F::int8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int4: launch_q4_hot_tail_row_major_fmt<F::int4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp8: launch_q4_hot_tail_row_major_fmt<F::mxfp8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp8_block32: launch_q4_hot_tail_row_major_fmt<F::mxfp8_block32>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::fp8_block: launch_q4_hot_tail_row_major_fmt<F::fp8_block>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::nvfp4: launch_q4_hot_tail_row_major_fmt<F::nvfp4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_0: launch_q4_hot_tail_row_major_fmt<F::q4_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_1: launch_q4_hot_tail_row_major_fmt<F::q4_1>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_0: launch_q4_hot_tail_row_major_fmt<F::q5_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_1: launch_q4_hot_tail_row_major_fmt<F::q5_1>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q8_0: launch_q4_hot_tail_row_major_fmt<F::q8_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q2_k: launch_q4_hot_tail_row_major_fmt<F::q2_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q3_k: launch_q4_hot_tail_row_major_fmt<F::q3_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_k: launch_q4_hot_tail_row_major_fmt<F::q4_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_k: launch_q4_hot_tail_row_major_fmt<F::q5_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q6_k: launch_q4_hot_tail_row_major_fmt<F::q6_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_nl: launch_q4_hot_tail_row_major_fmt<F::iq4_nl>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_xs: launch_q4_hot_tail_row_major_fmt<F::iq4_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp4: launch_q4_hot_tail_row_major_fmt<F::mxfp4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q2_0: launch_q4_hot_tail_row_major_fmt<F::q2_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq1_s: launch_q4_hot_tail_row_major_fmt<F::iq1_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq1_m: launch_q4_hot_tail_row_major_fmt<F::iq1_m>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_xxs: launch_q4_hot_tail_row_major_fmt<F::iq2_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_xs: launch_q4_hot_tail_row_major_fmt<F::iq2_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_s: launch_q4_hot_tail_row_major_fmt<F::iq2_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq3_xxs: launch_q4_hot_tail_row_major_fmt<F::iq3_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq3_s: launch_q4_hot_tail_row_major_fmt<F::iq3_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        default: SEPPIA_CHECK(false, "dflash2::q4_lm_head_topk: unsupported row_major hot format");
    }
}

int dflash2_device_sms() noexcept {
    static std::array<std::atomic<int>, 32> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 128;
    }
    int sms = cache[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (sms > 0) return sms;
    int queried = 0;
    if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        queried <= 0) {
        (void)cudaGetLastError();
        queried = 128;
    }
    cache[static_cast<std::size_t>(dev)].store(queried, std::memory_order_relaxed);
    return queried;
}

int pick_q4_wave_blocks(int prefix_vocab, int q4_blocks, int warps) noexcept {
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int max_useful = std::min(q4_blocks, std::max(1, (n_tiles + warps - 1) / warps));
    const int sms = dflash2_device_sms();
    if (max_useful < sms) return max_useful;
    return (max_useful / sms) * sms;
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, 3)
q4_topk_mma_sm86_kernel(const Q4BlockTile* __restrict__ q4_tiles, int cols, int prefix_vocab,
                        int m, int top_k, const int32_t* __restrict__ q8_qs,
                        const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                        int32_t* __restrict__ stage_ids, int q4_blocks, int total_chunks,
                        uint32_t zero_opaque) {
    constexpr int k_warps = 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_max_blks = 64;
    constexpr int k_max_m = 8;
    __shared__ int32_t sm_qs[k_max_blks][k_max_m][9];
    __shared__ float sm_d[k_max_blks][k_max_m];
    __shared__ float sm_red[k_warps][8][17];
    __shared__ float sm_vals[k_max_m][k_q4_max_top_k];
    __shared__ int32_t sm_ids[k_max_m][k_q4_max_top_k];
    __shared__ float sm_kth_v[k_max_m];
    __shared__ int32_t sm_kth_i[k_max_m];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    for (int i = tid; i < m * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m) {
        sm_kth_v[tid] = -INFINITY;
        sm_kth_i[tid] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    const std::size_t m_sz = static_cast<std::size_t>(m);
    const int total_qs = nblocks * 2 * m * 4;
    for (int i = tid; i < total_qs; i += k_threads) {
        const int b = i / (2 * m * 4);
        const int rem0 = i - b * (2 * m * 4);
        const int half = rem0 / (m * 4);
        const int rem1 = rem0 - half * (m * 4);
        const int mi = rem1 >> 2;
        const int word = rem1 & 3;
        sm_qs[b][mi][half * 4 + word] = pdl_ldg_dep_i32(
            q8_qs + ((static_cast<std::size_t>(b) * 2u + static_cast<std::size_t>(half)) * m_sz +
                     static_cast<std::size_t>(mi)) *
                        4u +
            static_cast<std::size_t>(word));
    }
    for (int i = tid; i < nblocks * m; i += k_threads) {
        const int b = i / m;
        const int mi = i - b * m;
        sm_d[b][mi] = pdl_ldg_dep_f32(q8_d + static_cast<std::size_t>(b) * m_sz + mi);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int n_pairs = nblocks >> 1;
    const int p0 = (warp * n_pairs) >> 2;
    const int p1 = ((warp + 1) * n_pairs) >> 2;
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    const int n_tile_iters = (n_tiles + tile_stride - 1) / tile_stride;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();
    const bool b_valid_rg = (rg < m);
    const bool b_valid_c0 = (col0 < m);
    const bool b_valid_c1 = (col1 < m);

    auto block_mma = [&](uint32_t qx, uint32_t qy, uint32_t d_bits, int blk, float& a0, float& a1,
                         float& a2, float& a3) {
        const uint32_t a[4] = {
            static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 0) & 0x0F0F0F0Fu), 0x08080808)),
            static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 0) & 0x0F0F0F0Fu), 0x08080808)),
            static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 4) & 0x0F0F0F0Fu), 0x08080808)),
            static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 4) & 0x0F0F0F0Fu), 0x08080808)),
        };
        const float2 dw = __half22float2(*reinterpret_cast<const __half2*>(&d_bits));
        const uint32_t b0 = b_valid_rg ? static_cast<uint32_t>(sm_qs[blk][rg][t]) : 0u;
        const uint32_t b1 = b_valid_rg ? static_cast<uint32_t>(sm_qs[blk][rg][4 + t]) : 0u;
        int32_t d_int[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int, a, b0, b1);
        const float xd0 = b_valid_c0 ? sm_d[blk][col0] : 0.0f;
        const float xd1 = b_valid_c1 ? sm_d[blk][col1] : 0.0f;
        a0 = fmaf(dw.x * xd0, static_cast<float>(d_int[0]), a0);
        a1 = fmaf(dw.x * xd1, static_cast<float>(d_int[1]), a1);
        a2 = fmaf(dw.y * xd0, static_cast<float>(d_int[2]), a2);
        a3 = fmaf(dw.y * xd1, static_cast<float>(d_int[3]), a3);
    };

    for (int it = 0; it < n_tile_iters; ++it) {
        const int tile_idx = it * tile_stride + static_cast<int>(blockIdx.x);
        const bool tile_valid = (tile_idx < n_tiles);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (tile_valid) {
            const uint8_t* row_base = reinterpret_cast<const uint8_t*>(q4_tiles) +
                                      static_cast<std::size_t>(tile_idx) *
                                          static_cast<std::size_t>(nblocks) * k_q4_tile_bytes;
            const auto* pairs = reinterpret_cast<const Q4BlockTile2K*>(row_base);
            if (p0 < p1) {
                uint4 q_cur = seppia::kernels::l2::ld_stream<Evict>(&pairs[p0].q[lane], wpol);
                uint2 d_cur = seppia::kernels::ld_ro_weight_u32x2(&pairs[p0].d[rg]);
#pragma unroll 2
                for (int p = p0; p < p1; ++p) {
                    uint4 q_next{};
                    uint2 d_next{};
                    if (p + 1 < p1) {
                        q_next =
                            seppia::kernels::l2::ld_stream<Evict>(&pairs[p + 1].q[lane], wpol);
                        d_next = seppia::kernels::ld_ro_weight_u32x2(&pairs[p + 1].d[rg]);
                    }
                    block_mma(q_cur.x, q_cur.y, d_cur.x, p * 2, acc0, acc1, acc2, acc3);
                    block_mma(q_cur.z, q_cur.w, d_cur.y, p * 2 + 1, acc0, acc1, acc2, acc3);
                    q_cur = q_next;
                    d_cur = d_next;
                }
            }
            if ((nblocks & 1) != 0 && warp == 0) {
                const auto* tail = reinterpret_cast<const Q4BlockTile*>(
                    row_base + static_cast<std::size_t>(n_pairs * 2) * k_q4_tile_bytes);
                const uint2 q_tail =
                    seppia::kernels::l2::ld_stream_u2<Evict>(&tail->q[lane], wpol);
                const uint32_t d_tail = seppia::kernels::ld_ro_weight_u32(&tail->d[rg]);
                block_mma(q_tail.x, q_tail.y, d_tail, nblocks - 1, acc0, acc1, acc2, acc3);
            }
        }

        if (b_valid_c0) {
            sm_red[warp][col0][rg] = acc0;
            sm_red[warp][col0][rg + 8] = acc2;
        }
        if (b_valid_c1) {
            sm_red[warp][col1][rg] = acc1;
            sm_red[warp][col1][rg + 8] = acc3;
        }
        __syncthreads();

        const int mi = tid >> 4;
        const int ri = tid & 15;
        const int half_w = mi & 1;
        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
        const bool active = tile_valid && (mi < m) && (row_id < prefix_vocab);
        const float sum = active ? ((sm_red[0][mi][ri] + sm_red[1][mi][ri]) +
                                    (sm_red[2][mi][ri] + sm_red[3][mi][ri]))
                                 : -INFINITY;
        const bool beat =
            active && seppia::kernels::common::topk_better(sum, row_id, sm_kth_v[mi], sm_kth_i[mi]);
        const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
        if (hit != 0u) {
            if (active) sm_red[0][mi][ri] = sum;
            __syncwarp();
            const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
            if (ri == 0 && m_bits != 0u) {
                uint32_t bits = m_bits;
                while (bits != 0u) {
                    const int k_idx = __ffs(static_cast<int>(bits)) - 1;
                    bits &= (bits - 1u);
                    seppia::kernels::common::insert_topk_smem(
                        sm_vals[mi], sm_ids[mi], top_k, sm_red[0][mi][k_idx], r0 + k_idx);
                }
                sm_kth_v[mi] = sm_vals[mi][top_k - 1];
                sm_kth_i[mi] = sm_ids[mi][top_k - 1];
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
    const int active_blocks = static_cast<int>(gridDim.x);
    for (int i = tid; i < m * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(blockIdx.x)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
    for (int pad_chunk = active_blocks + static_cast<int>(blockIdx.x); pad_chunk < q4_blocks;
         pad_chunk += active_blocks) {
        for (int i = tid; i < m * top_k; i += k_threads) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                 static_cast<std::size_t>(pad_chunk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = -INFINITY;
            stage_ids[off] = 0x7FFFFFFF;
        }
    }
}

template <int MB>
void launch_q4_topk_ksplit(const Q4BlockTile* q4_tiles, int k, int prefix_vocab, int m, int top_k,
                           const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                           int32_t* stage_ids, int q4_blocks, int total_chunks, bool use_l2,
                           int cc_major, Stream stream) {
    if constexpr (MB == 1) {
        if (cc_major < 9 && m <= 8 && (k >> 5) <= 64) {
            const int active_blocks = pick_q4_wave_blocks(prefix_vocab, q4_blocks, 1);
            if (use_l2) {
                CUDA_CHECK(pdl_launch(q4_topk_mma_sm86_kernel<seppia::kernels::l2::Evict::first>,
                                      dim3(static_cast<unsigned>(active_blocks)), dim3(128), 0,
                                      stream, pdl_device_enabled(), q4_tiles, k, prefix_vocab, m,
                                      top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids, q4_blocks,
                                      total_chunks, 0u));
            } else {
                CUDA_CHECK(pdl_launch(q4_topk_mma_sm86_kernel<seppia::kernels::l2::Evict::none>,
                                      dim3(static_cast<unsigned>(active_blocks)), dim3(128), 0,
                                      stream, pdl_device_enabled(), q4_tiles, k, prefix_vocab, m,
                                      top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids, q4_blocks,
                                      total_chunks, 0u));
            }
            return;
        }
    }
    const int active_blocks = pick_q4_wave_blocks(prefix_vocab, q4_blocks, 2);
    if (use_l2) {
        CUDA_CHECK(pdl_launch(q4_topk_mma_ksplit_kernel<MB, seppia::kernels::l2::Evict::first>,
                              dim3(static_cast<unsigned>(active_blocks)), dim3(256), 0, stream,
                              pdl_device_enabled(), q4_tiles, k, prefix_vocab, m, top_k, q8_qs_ws,
                              q8_d_ws, stage_vals, stage_ids, q4_blocks, total_chunks, 0u));
    } else {
        CUDA_CHECK(pdl_launch(q4_topk_mma_ksplit_kernel<MB, seppia::kernels::l2::Evict::none>,
                              dim3(static_cast<unsigned>(active_blocks)), dim3(256), 0, stream,
                              pdl_device_enabled(), q4_tiles, k, prefix_vocab, m, top_k, q8_qs_ws,
                              q8_d_ws, stage_vals, stage_ids, q4_blocks, total_chunks, 0u));
    }
}

}  // namespace

bool supports_compact_q4_head(const weights::Dense& w) noexcept {
    return w.row_map == nullptr && supports_compact_q4_head_base(w);
}

bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_max_batch_draft_rows && top_k >= 1 && top_k <= k_q4_max_top_k &&
           supports_compact_q4_head_base(w);
}

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream) {
    SEPPIA_CHECK(w.data != nullptr && dst_q4_tiles != nullptr && supports_compact_q4_head(w) &&
                     max_rows > 0 && max_rows <= w.rows,
                 "dflash2::repack_to_q4_tiles: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    auto* dst = static_cast<Q4BlockTile*>(dst_q4_tiles);
    using F = weights::QuantFormat;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        switch (w.format) {
            case F::q4_0: launch_repack_s8tc_fmt<F::q4_0>(w, max_rows, dst, grid, stream); break;
            case F::q5_0: launch_repack_s8tc_fmt<F::q5_0>(w, max_rows, dst, grid, stream); break;
            case F::q8_0: launch_repack_s8tc_fmt<F::q8_0>(w, max_rows, dst, grid, stream); break;
            case F::q3_k: launch_repack_s8tc_fmt<F::q3_k>(w, max_rows, dst, grid, stream); break;
            case F::q4_k: launch_repack_s8tc_fmt<F::q4_k>(w, max_rows, dst, grid, stream); break;
            case F::q5_k: launch_repack_s8tc_fmt<F::q5_k>(w, max_rows, dst, grid, stream); break;
            case F::q6_k: launch_repack_s8tc_fmt<F::q6_k>(w, max_rows, dst, grid, stream); break;
            case F::iq4_nl: launch_repack_s8tc_fmt<F::iq4_nl>(w, max_rows, dst, grid, stream); break;
            case F::iq4_xs: launch_repack_s8tc_fmt<F::iq4_xs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_xxs: launch_repack_s8tc_fmt<F::iq3_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_s: launch_repack_s8tc_fmt<F::iq3_s>(w, max_rows, dst, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::repack_to_q4_tiles: unsupported s8tc format");
        }
    } else {
        switch (w.format) {
            case F::bf16: launch_repack_row_major_fmt<F::bf16>(w, max_rows, dst, grid, stream); break;
            case F::fp8: launch_repack_row_major_fmt<F::fp8>(w, max_rows, dst, grid, stream); break;
            case F::int8: launch_repack_row_major_fmt<F::int8>(w, max_rows, dst, grid, stream); break;
            case F::int4: launch_repack_row_major_fmt<F::int4>(w, max_rows, dst, grid, stream); break;
            case F::mxfp8: launch_repack_row_major_fmt<F::mxfp8>(w, max_rows, dst, grid, stream); break;
            case F::mxfp8_block32: launch_repack_row_major_fmt<F::mxfp8_block32>(w, max_rows, dst, grid, stream); break;
            case F::fp8_block: launch_repack_row_major_fmt<F::fp8_block>(w, max_rows, dst, grid, stream); break;
            case F::nvfp4: launch_repack_row_major_fmt<F::nvfp4>(w, max_rows, dst, grid, stream); break;
            case F::q4_0: launch_repack_row_major_fmt<F::q4_0>(w, max_rows, dst, grid, stream); break;
            case F::q4_1: launch_repack_row_major_fmt<F::q4_1>(w, max_rows, dst, grid, stream); break;
            case F::q5_0: launch_repack_row_major_fmt<F::q5_0>(w, max_rows, dst, grid, stream); break;
            case F::q5_1: launch_repack_row_major_fmt<F::q5_1>(w, max_rows, dst, grid, stream); break;
            case F::q8_0: launch_repack_row_major_fmt<F::q8_0>(w, max_rows, dst, grid, stream); break;
            case F::q2_k: launch_repack_row_major_fmt<F::q2_k>(w, max_rows, dst, grid, stream); break;
            case F::q3_k: launch_repack_row_major_fmt<F::q3_k>(w, max_rows, dst, grid, stream); break;
            case F::q4_k: launch_repack_row_major_fmt<F::q4_k>(w, max_rows, dst, grid, stream); break;
            case F::q5_k: launch_repack_row_major_fmt<F::q5_k>(w, max_rows, dst, grid, stream); break;
            case F::q6_k: launch_repack_row_major_fmt<F::q6_k>(w, max_rows, dst, grid, stream); break;
            case F::iq4_nl: launch_repack_row_major_fmt<F::iq4_nl>(w, max_rows, dst, grid, stream); break;
            case F::iq4_xs: launch_repack_row_major_fmt<F::iq4_xs>(w, max_rows, dst, grid, stream); break;
            case F::mxfp4: launch_repack_row_major_fmt<F::mxfp4>(w, max_rows, dst, grid, stream); break;
            case F::q2_0: launch_repack_row_major_fmt<F::q2_0>(w, max_rows, dst, grid, stream); break;
            case F::iq1_s: launch_repack_row_major_fmt<F::iq1_s>(w, max_rows, dst, grid, stream); break;
            case F::iq1_m: launch_repack_row_major_fmt<F::iq1_m>(w, max_rows, dst, grid, stream); break;
            case F::iq2_xxs: launch_repack_row_major_fmt<F::iq2_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq2_xs: launch_repack_row_major_fmt<F::iq2_xs>(w, max_rows, dst, grid, stream); break;
            case F::iq2_s: launch_repack_row_major_fmt<F::iq2_s>(w, max_rows, dst, grid, stream); break;
            case F::iq3_xxs: launch_repack_row_major_fmt<F::iq3_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_s: launch_repack_row_major_fmt<F::iq3_s>(w, max_rows, dst, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::repack_to_q4_tiles: unsupported row_major format");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && q4_tiles != nullptr && hot_w.data != nullptr &&
                     q8_qs_ws != nullptr && q8_d_ws != nullptr && stage_vals != nullptr &&
                     stage_ids != nullptr,
                 "dflash2::q4_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q4_lm_head_topk(hot_w, m, top_k) && k == hot_w.cols &&
                     prefix_vocab > 0 && prefix_vocab <= total_vocab && total_vocab <= hot_w.rows,
                 "dflash2::q4_lm_head_topk: invalid shape");
    const int nblocks = k >> 5;
    const bool pdl = pdl_device_enabled();
    const bool use_l2 = (paths.l2_evict_first) && facts.has_l2_evict_first;
    const auto* tiles = static_cast<const Q4BlockTile*>(q4_tiles);
    const int q4_blocks = q4_topk_blocks(prefix_vocab);
    const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
    const int total_chunks = q4_blocks + hot_blocks;
    for (int m_off = 0; m_off < m; m_off += 32) {
        const int chunk = std::min(32, m - m_off);
        const __nv_bfloat16* x_p = x + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(k);
        int32_t* qs_p = q8_qs_ws + static_cast<std::size_t>(m_off) * nblocks * 8u;
        float* d_p = q8_d_ws + static_cast<std::size_t>(m_off) * nblocks;
        float* sv_p = stage_vals + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        int32_t* si_p = stage_ids + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        const dim3 qgrid(static_cast<unsigned>((chunk * nblocks + 3) / 4));
        CUDA_CHECK(pdl_launch(quantize_x_q8_1_dflash2_kernel<true>, qgrid, dim3(128), 0, stream,
                              pdl, x_p, chunk, k, nblocks, qs_p, d_p, 0u));
        if (chunk <= 8) {
            launch_q4_topk_ksplit<1>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, facts.cc_major, stream);
        } else if (chunk <= 16) {
            launch_q4_topk_ksplit<2>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, facts.cc_major, stream);
        } else if (chunk <= 24) {
            launch_q4_topk_ksplit<3>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, facts.cc_major, stream);
        } else {
            launch_q4_topk_ksplit<4>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, use_l2, facts.cc_major, stream);
        }
        launch_q4_hot_tail(x_p, chunk, prefix_vocab, hot_w, total_vocab, top_k, q4_blocks,
                           hot_blocks, total_chunks, sv_p, si_p, stream);
    }
}

}  // namespace seppia::spec::dflash2::kernels
