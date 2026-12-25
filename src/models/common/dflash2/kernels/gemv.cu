#include "models/common/dflash2.h"
#include "models/common/dflash2/kernels/device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::dflash2::kernels {
namespace {

using detail::i4_byte_to_bf16x2;
using detail::load_dep_u4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_max;

struct DraftTokenPack {
    int32_t tokens[k_max_block_size];
};

__global__ void __launch_bounds__(32)
set_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                  const int32_t* __restrict__ anchor_dev, int32_t mask_token_id, int block_size,
                  int64_t commit_start_pos, bool write_commit_pos, int64_t prefix_len,
                  int64_t rope_pos_offset, float temperature, int32_t top_k, float top_p,
                  uint64_t seed, float tree_temp, float tree_depth_decay, int32_t tree_max_width,
                  SuffixHint suffix_hint, int32_t vocab_size, int32_t tree_target_nodes,
                  int32_t tree_evict_nodes) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        if (a < 0 || (vocab_size > 0 && a >= vocab_size)) a = mask_token_id;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        if (write_commit_pos) params->commit_start_pos = commit_start_pos;
        params->prefix_len = prefix_len;
        params->rope_pos_offset = rope_pos_offset;
        params->temperature = temperature;
        params->top_k = top_k;
        params->top_p = top_p;
        params->seed = seed;
        params->draft_count = block_size - 1;
        params->tree_temp = tree_temp;
        params->tree_depth_decay = tree_depth_decay;
        params->tree_max_width = tree_max_width;
        params->tree_target_nodes = tree_target_nodes;
        params->tree_evict_nodes = tree_evict_nodes;
        params->tree_exhausted = 0;
        params->suffix_hint = suffix_hint;
    }
}

__global__ void __launch_bounds__(32)
set_commit_pos_kernel(DeviceParams* __restrict__ params, int64_t commit_start_pos) {
    if (threadIdx.x == 0) params->commit_start_pos = commit_start_pos;
}

__global__ void __launch_bounds__(32)
override_draft_tokens_kernel(DeviceParams* __restrict__ params, DraftTokenPack pack, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        params->draft_tokens[tid] = pack.tokens[tid];
        params->draft_confidences[tid] = 1.0f;
    }
    if (tid == 0) params->draft_count = count;
}

__global__ void __launch_bounds__(128)
quantize_int4_g128_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                          uint32_t* __restrict__ out_qwords,
                          uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_groups = cols >> 7;
    const int gidx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_groups = rows * num_groups;
    if (gidx >= total_groups) return;
    const int row = gidx / num_groups;
    const int grp = gidx - row * num_groups;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = warp_reduce_max(local_max);
    const bool valid = seppia::kernels::valid_quant_amax(amax);
    const __half s_h = valid ? seppia::kernels::f32_to_f16_clamped(amax * (1.0f / 7.0f))
                             : __float2half_rn(0.0f);
    const float s_q = __half2float(s_h);
    const float inv_s = (valid && s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)) : 8);
    const uint32_t q1 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)) : 8);
    const uint32_t q2 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)) : 8);
    const uint32_t q3 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)) : 8);
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((lane & 1) == 0) {
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(lane >> 1);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        out_scales_f16[gidx] = __half_as_ushort(s_h);
    }
}

__global__ void __launch_bounds__(128)
quantize_int4_g32_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                         uint32_t* __restrict__ out_qwords,
                         uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_sg = cols >> 7;
    const int sg_idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_sg = rows * num_sg;
    if (sg_idx >= total_sg) return;
    const int row = sg_idx / num_sg;
    const int sg = sg_idx - row * num_sg;
    const int s = lane >> 3;
    const int sub = lane & 7;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(sg) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const bool valid = seppia::kernels::valid_quant_amax(amax);
    const __half s_h = valid ? seppia::kernels::f32_to_f16_clamped(amax * (1.0f / 7.0f))
                             : __float2half_rn(0.0f);
    const float s_q = __half2float(s_h);
    const float inv_s = (valid && s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)) : 8);
    const uint32_t q1 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)) : 8);
    const uint32_t q2 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)) : 8);
    const uint32_t q3 =
        static_cast<uint32_t>(valid ? max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)) : 8);
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((sub & 1) == 0) {
        const int t = sub >> 1;
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u +
            static_cast<std::size_t>(s);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (sub == 0) {
        out_scales_f16[static_cast<std::size_t>(sg_idx) * 4u + static_cast<std::size_t>(s)] =
            __half_as_ushort(s_h);
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void int4_g32_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, uint32_t zero_opaque,
    float (&acc)[MBlocks][4]) {
    const int num_sg = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const std::size_t row_scales = static_cast<std::size_t>(cols >> 5);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * row_scales;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * row_scales;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    auto load_sg = [&](int sg, uint4& av, uint4& bv, uint2& sa_p, uint2& sb_p) {
        const std::size_t w_off =
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a ? seppia::kernels::l2::ld_stream<Evict>(qa_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b ? seppia::kernels::l2::ld_stream<Evict>(qb_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa_p = valid_a ? seppia::kernels::ld_ro_weight_u32x2(
                             reinterpret_cast<const uint2*>(sa_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
        sb_p = valid_b ? seppia::kernels::ld_ro_weight_u32x2(
                             reinterpret_cast<const uint2*>(sb_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (SplitK <= 4);
    uint4 av{}, bv{};
    uint2 sa_p{}, sb_p{};
    if constexpr (k_pipe) {
        if (sk < num_sg) load_sg(sk, av, bv, sa_p, sb_p);
    }
    pdl_wait_fenced(zero_opaque);

    if (sk < num_sg) {
        for (int sg = sk; sg < num_sg; sg += SplitK) {
            uint4 nav{}, nbv{};
            uint2 nsa_p = make_uint2(0u, 0u), nsb_p = make_uint2(0u, 0u);
            if constexpr (k_pipe) {
                const int nsg = sg + SplitK;
                if (nsg < num_sg) load_sg(nsg, nav, nbv, nsa_p, nsb_p);
            } else {
                load_sg(sg, av, bv, sa_p, sb_p);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t sg_col = static_cast<std::size_t>(sg) * 128u +
                                       static_cast<std::size_t>(t) * 8u;

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t sa_w = (s < 2) ? sa_p.x : sa_p.y;
                const uint32_t sb_w = (s < 2) ? sb_p.x : sb_p.y;
                const float2 sa_pair = __half22float2(*reinterpret_cast<const __half2*>(&sa_w));
                const float2 sb_pair = __half22float2(*reinterpret_cast<const __half2*>(&sb_w));
                const float sa_s = (s & 1) ? sa_pair.y : sa_pair.x;
                const float sb_s = (s & 1) ? sb_pair.y : sb_pair.x;
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
#pragma unroll
                for (int mb = 0; mb < MBlocks; ++mb) {
                    const int row_x = mb * 8 + g;
                    const bool lx = row_x < m_tile;
                    const uint4 xv =
                        lx ? load_dep_u4(x + static_cast<std::size_t>(m_base + row_x) *
                                                 static_cast<std::size_t>(cols) +
                                         sg_col + s * 32)
                           : make_uint4(0u, 0u, 0u, 0u);
                    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                    seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
                    if (valid_a) {
                        acc[mb][0] = fmaf(gacc[0], sa_s, acc[mb][0]);
                        acc[mb][1] = fmaf(gacc[1], sa_s, acc[mb][1]);
                    }
                    if (valid_b) {
                        acc[mb][2] = fmaf(gacc[2], sb_s, acc[mb][2]);
                        acc[mb][3] = fmaf(gacc[3], sb_s, acc[mb][3]);
                    }
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa_p = nsa_p;
                sb_p = nsb_p;
            }
        }
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void int4_g128_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, uint32_t zero_opaque,
    float (&acc)[MBlocks][4]) {
    const int num_groups = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * num_groups;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * num_groups;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    auto load_grp = [&](int grp, uint4& av, uint4& bv, float& sa, float& sb) {
        const std::size_t w_off =
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a ? seppia::kernels::l2::ld_stream<Evict>(qa_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b ? seppia::kernels::l2::ld_stream<Evict>(qb_base + w_off, wpol)
                     : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa = valid_a ? __half2float(__ushort_as_half(seppia::kernels::ld_ro_weight_u16(sa_base + grp)))
                     : 0.0f;
        sb = valid_b ? __half2float(__ushort_as_half(seppia::kernels::ld_ro_weight_u16(sb_base + grp)))
                     : 0.0f;
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (MBlocks <= 3 && SplitK <= 4);
    uint4 av{}, bv{};
    float sa = 0.0f, sb = 0.0f;
    if constexpr (k_pipe) {
        if (sk < num_groups) load_grp(sk, av, bv, sa, sb);
    }
    pdl_wait_fenced(zero_opaque);

    if (sk < num_groups) {
        for (int grp = sk; grp < num_groups; grp += SplitK) {
            uint4 nav{}, nbv{};
            float nsa = 0.0f, nsb = 0.0f;
            if constexpr (k_pipe) {
                const int ngrp = grp + SplitK;
                if (ngrp < num_groups) load_grp(ngrp, nav, nbv, nsa, nsb);
            } else {
                load_grp(grp, av, bv, sa, sb);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t grp_col = static_cast<std::size_t>(grp) * 128u +
                                        static_cast<std::size_t>(t) * 32u;

            float gacc[MBlocks][4];
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                gacc[mb][0] = 0.0f;
                gacc[mb][1] = 0.0f;
                gacc[mb][2] = 0.0f;
                gacc[mb][3] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
#pragma unroll
                for (int mb = 0; mb < MBlocks; ++mb) {
                    const int row_x = mb * 8 + g;
                    const bool lx = row_x < m_tile;
                    const uint4 xv =
                        lx ? load_dep_u4(x + static_cast<std::size_t>(m_base + row_x) *
                                                 static_cast<std::size_t>(cols) +
                                         grp_col + s * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af0, xv.x, xv.y);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af1, xv.z, xv.w);
                }
            }
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                if (valid_a) {
                    acc[mb][0] = fmaf(gacc[mb][0], sa, acc[mb][0]);
                    acc[mb][1] = fmaf(gacc[mb][1], sa, acc[mb][1]);
                }
                if (valid_b) {
                    acc[mb][2] = fmaf(gacc[mb][2], sb, acc[mb][2]);
                    acc[mb][3] = fmaf(gacc[mb][3], sb, acc[mb][3]);
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa = nsa;
                sb = nsb;
            }
        }
    }
}

template <int SplitK, bool AddToOut, int MBlocks, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(SplitK * 32)
int4_g32_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                          const uint32_t* __restrict__ qwords,
                          const uint16_t* __restrict__ scales_f16, int rows, int cols,
                          __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;

    float acc[MBlocks][4];
    int4_g32_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, warp, g,
                                               t, ra, rb, valid_a, valid_b, zero_opaque, acc);
    pdl_launch_dependents();

    __shared__ float cs[SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[warp][2 * t][g] = acc[mb][0];
        cs[warp][2 * t + 1][g] = acc[mb][1];
        cs[warp][2 * t][g + 8] = acc[mb][2];
        cs[warp][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_row = r0 + ri;
            if (out_row < rows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
                __nv_bfloat16* dst =
                    out + static_cast<std::size_t>(m_base + mb * 8 + mi) *
                              static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(out_row);
                if constexpr (AddToOut) {
                    *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
                } else {
                    *dst = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int SplitK, bool AddToOut, int MBlocks, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(SplitK * 32, (SplitK == 4 && MBlocks == 1) ? 8 : 1)
int4_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                      const uint32_t* __restrict__ qwords,
                      const uint16_t* __restrict__ scales_f16, int rows, int cols,
                      __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;

    float acc[MBlocks][4];
    int4_g128_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, warp,
                                                g, t, ra, rb, valid_a, valid_b, zero_opaque, acc);
    pdl_launch_dependents();

    __shared__ float cs[SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[warp][2 * t][g] = acc[mb][0];
        cs[warp][2 * t + 1][g] = acc[mb][1];
        cs[warp][2 * t][g + 8] = acc[mb][2];
        cs[warp][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_row = r0 + ri;
            if (out_row < rows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
                __nv_bfloat16* dst =
                    out + static_cast<std::size_t>(m_base + mb * 8 + mi) *
                              static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(out_row);
                if constexpr (AddToOut) {
                    *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
                } else {
                    *dst = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int SplitK, int MBlocks, bool IsG32, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(2 * SplitK * 32)
int4_gemv_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                             const uint32_t* __restrict__ qwords,
                             const uint16_t* __restrict__ scales_f16, int inter, int cols,
                             __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_warp = tid >> 5;
    const int is_up = (raw_warp >= SplitK) ? 1 : 0;
    const int sk = is_up ? (raw_warp - SplitK) : raw_warp;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int row_base = is_up ? (inter + r0) : r0;
    const int ra = row_base + g;
    const int rb = row_base + g + 8;
    const bool valid_a = (r0 + g) < inter;
    const bool valid_b = (r0 + g + 8) < inter;

    float acc[MBlocks][4];
    if constexpr (IsG32) {
        int4_g32_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, sk,
                                                   g, t, ra, rb, valid_a, valid_b, zero_opaque,
                                                   acc);
    } else {
        int4_g128_mma_accum<SplitK, MBlocks, Evict>(x, qwords, scales_f16, cols, m_base, m_tile, sk,
                                                    g, t, ra, rb, valid_a, valid_b, zero_opaque,
                                                    acc);
    }
    pdl_launch_dependents();

    __shared__ float cs[2][SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[is_up][sk][2 * t][g] = acc[mb][0];
        cs[is_up][sk][2 * t + 1][g] = acc[mb][1];
        cs[is_up][sk][2 * t][g + 8] = acc[mb][2];
        cs[is_up][sk][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_col = r0 + ri;
            if (out_col < inter) {
                float g_sum = 0.0f;
                float u_sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) {
                    g_sum += cs[0][w][mi][ri];
                    u_sum += cs[1][w][mi][ri];
                }
                const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
                out[static_cast<std::size_t>(m_base + mb * 8 + mi) *
                        static_cast<std::size_t>(inter) +
                    static_cast<std::size_t>(out_col)] = __float2bfloat16_rn(y);
            }
        }
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
void launch_int4_gemv_split(dim3 grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                            const uint16_t* sc, int rows, int cols, __nv_bfloat16* out,
                            bool is_g32, bool add_to_out, Stream stream) {
    const bool pdl = pdl_device_enabled();
    const dim3 block(static_cast<unsigned>(SplitK * 32));
    if (is_g32) {
        if (add_to_out) {
            CUDA_CHECK(pdl_launch(int4_g32_gemv_bf16_kernel<SplitK, true, MBlocks, Evict>, grid,
                                  block, 0, stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
        } else {
            CUDA_CHECK(pdl_launch(int4_g32_gemv_bf16_kernel<SplitK, false, MBlocks, Evict>, grid,
                                  block, 0, stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
        }
    } else if (add_to_out) {
        CUDA_CHECK(pdl_launch(int4_gemv_bf16_kernel<SplitK, true, MBlocks, Evict>, grid, block, 0,
                              stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
    } else {
        CUDA_CHECK(pdl_launch(int4_gemv_bf16_kernel<SplitK, false, MBlocks, Evict>, grid, block, 0,
                              stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
    }
}

template <int MBlocks, seppia::kernels::l2::Evict Evict>
void dispatch_int4_gemv_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, bool add_to_out, Stream stream) {
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if (w.rows <= 2560 && num_groups == 16) {
        launch_int4_gemv_split<16, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                                   add_to_out, stream);
    } else if (w.rows <= 2560 && num_groups >= 8) {
        launch_int4_gemv_split<8, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                                  add_to_out, stream);
    } else {
        launch_int4_gemv_split<4, MBlocks, Evict>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                                  add_to_out, stream);
    }
}

template <int SplitK, int MBlocks, seppia::kernels::l2::Evict Evict>
void launch_int4_swiglu_split(dim3 grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                              const uint16_t* sc, int inter, int cols, __nv_bfloat16* out,
                              bool is_g32, Stream stream) {
    const bool pdl = pdl_device_enabled();
    const dim3 block(static_cast<unsigned>(2 * SplitK * 32));
    if (is_g32) {
        CUDA_CHECK(pdl_launch(int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, true, Evict>, grid,
                              block, 0, stream, pdl, x, m, qw, sc, inter, cols, out, 0u));
    } else {
        CUDA_CHECK(pdl_launch(int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, false, Evict>, grid,
                              block, 0, stream, pdl, x, m, qw, sc, inter, cols, out, 0u));
    }
}

template <int MBlocks, seppia::kernels::l2::Evict Evict>
void dispatch_int4_swiglu_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                             __nv_bfloat16* out, Stream stream) {
    const int inter = w.rows >> 1;
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((inter + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if (inter <= 2560 && num_groups >= 8) {
        launch_int4_swiglu_split<8, MBlocks, Evict>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                                    stream);
    } else {
        launch_int4_swiglu_split<4, MBlocks, Evict>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                                    stream);
    }
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_int4_gemv(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                        bool add_to_out, Stream stream) {
    if (m <= 8) dispatch_int4_gemv_mb<1, Evict>(x, m, w, out, add_to_out, stream);
    else if (m <= 16) dispatch_int4_gemv_mb<2, Evict>(x, m, w, out, add_to_out, stream);
    else if (m <= 24) dispatch_int4_gemv_mb<3, Evict>(x, m, w, out, add_to_out, stream);
    else dispatch_int4_gemv_mb<4, Evict>(x, m, w, out, add_to_out, stream);
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_int4_swiglu(const __nv_bfloat16* x, int m, const weights::Dense& w,
                          __nv_bfloat16* out, Stream stream) {
    if (m <= 8) dispatch_int4_swiglu_mb<1, Evict>(x, m, w, out, stream);
    else if (m <= 16) dispatch_int4_swiglu_mb<2, Evict>(x, m, w, out, stream);
    else if (m <= 24) dispatch_int4_swiglu_mb<3, Evict>(x, m, w, out, stream);
    else dispatch_int4_swiglu_mb<4, Evict>(x, m, w, out, stream);
}

}  // namespace

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                Stream stream, int32_t top_k, float top_p, uint64_t seed, float tree_temp,
                float tree_depth_decay, int32_t tree_max_width, SuffixHint suffix_hint,
                int64_t rope_pos_offset, int32_t vocab_size, int32_t tree_target_nodes,
                int32_t tree_evict_nodes) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, 0, false, prefix_len, rope_pos_offset,
                                            temperature, top_k, top_p, seed, tree_temp,
                                            tree_depth_decay, tree_max_width, suffix_hint,
                                            vocab_size, tree_target_nodes, tree_evict_nodes);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && commit_start_pos >= 0,
                 "dflash2::set_commit_pos: invalid arguments");
    set_commit_pos_kernel<<<1, 32, 0, stream>>>(params_dev, commit_start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        Stream stream, int32_t top_k, float top_p, uint64_t seed, float tree_temp,
                        float tree_depth_decay, int32_t tree_max_width, SuffixHint suffix_hint,
                        int64_t rope_pos_offset, int32_t vocab_size, int32_t tree_target_nodes,
                        int32_t tree_evict_nodes) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size &&
                     commit_start_pos >= 0,
                 "dflash2::set_advance_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, commit_start_pos, true, prefix_len,
                                            rope_pos_offset, temperature, top_k, top_p, seed,
                                            tree_temp, tree_depth_decay, tree_max_width,
                                            suffix_hint, vocab_size, tree_target_nodes,
                                            tree_evict_nodes);
    CUDA_CHECK(cudaGetLastError());
}

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_max_batch_draft_rows && w.format == weights::DenseFormat::int4 &&
           (w.group_elems == 128 || w.group_elems == 32) && w.zeros == nullptr &&
           w.row_map == nullptr && w.rows > 0 && w.cols > 0 && (w.cols % 128) == 0;
}

bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept {
    return supports_int4_gemv(w, m) && (w.rows % 2) == 0;
}

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g128: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g128: cols must be positive multiple of 128");
    const int total_groups = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_groups + 3) / 4));
    quantize_int4_g128_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                        out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g32: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g32: cols must be positive multiple of 128");
    const int total_sg = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_sg + 3) / 4));
    quantize_int4_g32_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                       out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv(w, m), "dflash2::int4_gemv_bf16: unsupported shape or format");
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (use_l2) dispatch_int4_gemv<seppia::kernels::l2::Evict::first>(x, m, w, out, add_to_out, stream);
    else dispatch_int4_gemv<seppia::kernels::l2::Evict::none>(x, m, w, out, add_to_out, stream);
}

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, const gpu::Facts& facts, const gpu::Paths& paths,
                           Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_swiglu_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv_swiglu(w, m),
                 "dflash2::int4_gemv_swiglu_bf16: unsupported shape or format");
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (use_l2) dispatch_int4_swiglu<seppia::kernels::l2::Evict::first>(x, m, w, out, stream);
    else dispatch_int4_swiglu<seppia::kernels::l2::Evict::none>(x, m, w, out, stream);
}

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && count >= 0 && count <= k_max_block_size,
                 "dflash2::override_draft_tokens: invalid arguments");
    DraftTokenPack pack{};
    for (int i = 0; i < count; ++i) pack.tokens[i] = host_tokens[i];
    override_draft_tokens_kernel<<<1, 32, 0, stream>>>(params_dev, pack, count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::dflash2::kernels
