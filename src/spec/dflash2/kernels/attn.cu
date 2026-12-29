#include "spec/dflash2/dflash2.h"
#include "spec/dflash2/kernels/device.cuh"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace seppia::spec::dflash2::kernels {
namespace {

using detail::apply_neox_rope_pair;
using detail::load_dep_i64;
using detail::load_dep_u32;
using detail::load_dep_u4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_f32x2;
using seppia::kernels::pdl_ldg_dep_f32x4;
using seppia::kernels::pdl_load_gpu_relaxed_u2;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_sum;

template <int k_threads, bool k_taps_eq_2>
__global__ void __launch_bounds__(k_threads)
grouped_conv_add_norm_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ delta,
                                 const __nv_bfloat16* __restrict__ base,
                                 const __nv_bfloat16* __restrict__ norm_w,
                                 __nv_bfloat16* __restrict__ residual,
                                 __nv_bfloat16* __restrict__ h_out, int hidden, int block_size,
                                 int taps, int group_size, int num_groups, int delta_row_stride,
                                 int delta_side_offset, float rms_norm_eps, uint32_t zero_opaque) {
    constexpr int k_warps = k_threads / 32;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;

    __shared__ float sm_red[k_warps];
    float ss = 0.0f;
    pdl_wait_fenced(zero_opaque);

    const int hidden8 = hidden >> 3;
    float up_reg[2][8];
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int col8 = tid + item * k_threads;
        if (col8 < hidden8) {
            const int col = col8 << 3;
            const int g = col / group_size;
            float xf[8], bf[8], rf[8];
            seppia::kernels::unpack_bf16x8(load_dep_u4(x + row_off + col), xf);
            seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(base + col), bf);
            seppia::kernels::unpack_bf16x8(load_dep_u4(residual + row_off + col), rf);
            const float d0 = __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = (bf[j] + d0) * xf[j];
            if constexpr (k_taps_eq_2) {
                if (pos_in_block >= 1) {
                    float bt[8], pt[8];
                    seppia::kernels::unpack_bf16x8(
                        seppia::kernels::ld_ro_weight_u128(
                            base + static_cast<std::size_t>(hidden) + col),
                        bt);
                    seppia::kernels::unpack_bf16x8(
                        load_dep_u4(x + static_cast<std::size_t>(row - 1) * hidden + col), pt);
                    const float dt = __bfloat162float(pdl_ldg_dep_bf16(d_row + num_groups + g));
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(bt[j] + dt, pt[j], acc[j]);
                }
            } else {
                for (int tap = 1; tap < taps; ++tap) {
                    if (pos_in_block >= tap) {
                        float bt[8], pt[8];
                        seppia::kernels::unpack_bf16x8(
                            seppia::kernels::ld_ro_weight_u128(
                                base + static_cast<std::size_t>(tap) * hidden + col),
                            bt);
                        seppia::kernels::unpack_bf16x8(
                            load_dep_u4(x + static_cast<std::size_t>(row - tap) * hidden + col),
                            pt);
                        const float dt =
                            __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] = fmaf(bt[j] + dt, pt[j], acc[j]);
                    }
                }
            }
            uint32_t rw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = seppia::kernels::round_bf16(acc[2 * j]);
                const float f1 = seppia::kernels::round_bf16(acc[2 * j + 1]);
                const float u0 = seppia::kernels::round_bf16(rf[2 * j] + f0);
                const float u1 = seppia::kernels::round_bf16(rf[2 * j + 1] + f1);
                up_reg[item][2 * j] = u0;
                up_reg[item][2 * j + 1] = u1;
                ss = fmaf(u0, u0, fmaf(u1, u1, ss));
                rw[j] = seppia::kernels::pack_bf16x2(u0, u1);
            }
            *reinterpret_cast<uint4*>(residual + row_off + col) =
                make_uint4(rw[0], rw[1], rw[2], rw[3]);
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < k_warps) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = k_warps / 2; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    pdl_launch_dependents();
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int col8 = tid + item * k_threads;
        if (col8 < hidden8) {
            const int col = col8 << 3;
            float nwf[8];
            seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(norm_w + col), nwf);
            const uint4 out_v = make_uint4(
                seppia::kernels::pack_bf16x2(up_reg[item][0] * inv * nwf[0],
                                             up_reg[item][1] * inv * nwf[1]),
                seppia::kernels::pack_bf16x2(up_reg[item][2] * inv * nwf[2],
                                             up_reg[item][3] * inv * nwf[3]),
                seppia::kernels::pack_bf16x2(up_reg[item][4] * inv * nwf[4],
                                             up_reg[item][5] * inv * nwf[5]),
                seppia::kernels::pack_bf16x2(up_reg[item][6] * inv * nwf[6],
                                             up_reg[item][7] * inv * nwf[7]));
            *reinterpret_cast<uint4*>(h_out + row_off + col) = out_v;
        }
    }
}

__global__ void __launch_bounds__(256)
grouped_conv_add_norm_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ delta,
                                    const __nv_bfloat16* __restrict__ base,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ residual,
                                    __nv_bfloat16* __restrict__ h_out, int hidden, int block_size,
                                    int taps, int group_size, int num_groups, int delta_row_stride,
                                    int delta_side_offset, float rms_norm_eps,
                                    uint32_t zero_opaque) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;

    __shared__ float sm_red[8];
    float ss = 0.0f;
    pdl_wait_fenced(zero_opaque);

    for (int col = tid; col < hidden; col += 256) {
        const int g = col / group_size;
        const float coef = __bfloat162float(base[col]) + __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
        float acc = coef * __bfloat162float(pdl_ldg_dep_bf16(x + row_off + static_cast<std::size_t>(col)));
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                const float c_tap =
                    __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                          static_cast<std::size_t>(col)]) +
                    __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
                const std::size_t prev_off =
                    static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                acc = fmaf(c_tap, __bfloat162float(pdl_ldg_dep_bf16(x + prev_off + static_cast<std::size_t>(col))), acc);
            }
        }
        const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
        const float cur =
            __bfloat162float(pdl_ldg_dep_bf16(residual + row_off + static_cast<std::size_t>(col)));
        const __nv_bfloat16 updated = __float2bfloat16_rn(cur + __bfloat162float(fin));
        residual[row_off + static_cast<std::size_t>(col)] = updated;
        const float rf = __bfloat162float(updated);
        ss = fmaf(rf, rf, ss);
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    pdl_launch_dependents();

    for (int col = tid; col < hidden; col += 256) {
        const float rf = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const float nw = __bfloat162float(norm_w[col]);
        h_out[row_off + static_cast<std::size_t>(col)] = __float2bfloat16_rn(rf * inv * nw);
    }
}

template <int HeadDim, bool Batched = false, bool ApplyRope = true>
__global__ void __launch_bounds__(32)
fused_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ q_norm_w,
                           const __nv_bfloat16* __restrict__ k_norm_w,
                           __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                           __nv_bfloat16* __restrict__ v, int q_heads, int kv_heads,
                           float rms_norm_eps, float neg_2_log_theta_over_d,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                           const int64_t* __restrict__ rope_offset_dev, int block_size,
                           uint32_t zero_opaque) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* src_row =
        qkv + static_cast<std::size_t>(token) * static_cast<std::size_t>(qkv_stride);
    pdl_wait_fenced(zero_opaque);

    if (h_idx >= q_heads + kv_heads) {
        const int vh = h_idx - q_heads - kv_heads;
        const __nv_bfloat16* v_src = src_row + q_dim + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            v + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + vh * HeadDim;
        pdl_launch_dependents();
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] =
                pdl_load_gpu_relaxed_u2(reinterpret_cast<const uint2*>(v_src) + lane);
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                load_dep_u32(reinterpret_cast<const uint32_t*>(v_src) + lane);
        }
        return;
    }

    const bool is_q = h_idx < q_heads;
    const int head = is_q ? h_idx : (h_idx - q_heads);
    const __nv_bfloat16* src = src_row + (is_q ? 0 : q_dim) + head * HeadDim;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_dim) + head * HeadDim)
        : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + head * HeadDim);
    int64_t pos = 0;
    if constexpr (ApplyRope) {
        if constexpr (Batched) {
            (void)rope_offset_dev;
            const int slot = token / block_size;
            const int local = token - slot * block_size;
            pos = load_dep_i64(prefix_len_dev + slot) + static_cast<int64_t>(local);
        } else {
            const int64_t rope_off =
                (rope_offset_dev != nullptr) ? load_dep_i64(rope_offset_dev) : int64_t{0};
            pos = (prefix_len_dev != nullptr ? load_dep_i64(prefix_len_dev) : prefix_len_scalar) +
                  rope_off + static_cast<int64_t>(token);
        }
    } else {
        (void)neg_2_log_theta_over_d;
        (void)prefix_len_dev;
        (void)prefix_len_scalar;
        (void)rope_offset_dev;
        (void)block_size;
    }

    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 64));
        const float b0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float b1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 96));
        const float ss = warp_reduce_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const __nv_bfloat16 ha0 = __float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane]));
        const __nv_bfloat16 ha1 = __float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 64]));
        const __nv_bfloat16 hb0 = __float2bfloat16_rn(b0 * inv * __bfloat162float(nw[lane + 32]));
        const __nv_bfloat16 hb1 = __float2bfloat16_rn(b1 * inv * __bfloat162float(nw[lane + 96]));
        pdl_launch_dependents();
        if constexpr (ApplyRope) {
            apply_neox_rope_pair(__bfloat162float(ha0), __bfloat162float(ha1), lane, pos,
                                 neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
            apply_neox_rope_pair(__bfloat162float(hb0), __bfloat162float(hb1), lane + 32, pos,
                                 neg_2_log_theta_over_d, dst[lane + 32], dst[lane + 96]);
        } else {
            dst[lane] = ha0;
            dst[lane + 64] = ha1;
            dst[lane + 32] = hb0;
            dst[lane + 96] = hb1;
        }
    } else {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float ss = warp_reduce_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const __nv_bfloat16 ha0 = __float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane]));
        const __nv_bfloat16 ha1 = __float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 32]));
        pdl_launch_dependents();
        if constexpr (ApplyRope) {
            apply_neox_rope_pair(__bfloat162float(ha0), __bfloat162float(ha1), lane, pos,
                                 neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
        } else {
            dst[lane] = ha0;
            dst[lane + 32] = ha1;
        }
    }
}

template <int HeadDim, bool Segmented, bool ApplyRope = true>
__global__ void __launch_bounds__(32)
fused_kv_norm_rope_store_kernel(const __nv_bfloat16* __restrict__ kv,
                                const __nv_bfloat16* __restrict__ k_norm_w,
                                __nv_bfloat16* __restrict__ k_ring,
                                __nv_bfloat16* __restrict__ v_ring,
                                const BatchCommitRings* __restrict__ rings_dev,
                                int kv_heads, float rms_norm_eps, float neg_2_log_theta_over_d,
                                const int64_t* __restrict__ start_pos_dev,
                                int64_t start_pos_scalar, int ring_slots, uint32_t zero_opaque) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    int64_t pos = 0;
    __nv_bfloat16* dst_k_ring = k_ring;
    __nv_bfloat16* dst_v_ring = v_ring;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Segmented) {
        const BatchCommitRings& r = *rings_dev;
        int seg_idx = -1;
        int step_in_seg = 0;
        for (int i = 0; i < r.segment_count; ++i) {
            const BatchCommitSegment& seg = r.segments[i];
            if (seg.has_tree_path != 0u) {
                for (int j = 0; j < seg.row_count; ++j) {
                    if (token == seg.row_offset + static_cast<int>(seg.tree_path[j])) {
                        seg_idx = i;
                        step_in_seg = j;
                        break;
                    }
                }
                if (seg_idx >= 0) break;
            } else {
                const int off = seg.row_offset;
                if (token >= off && token < off + seg.row_count) {
                    seg_idx = i;
                    step_in_seg = token - off;
                    break;
                }
            }
        }
        if (seg_idx < 0) return;
        pos = r.segments[seg_idx].start_pos + static_cast<int64_t>(step_in_seg);
        dst_k_ring = r.k_rings[seg_idx];
        dst_v_ring = r.v_rings[seg_idx];
    } else {
        (void)rings_dev;
        pos = (start_pos_dev != nullptr ? load_dep_i64(start_pos_dev) : start_pos_scalar) +
              static_cast<int64_t>(token);
    }
    const int kv_dim = kv_heads * HeadDim;
    const int64_t slot = pos % static_cast<int64_t>(ring_slots);
    const __nv_bfloat16* src_row =
        kv + static_cast<std::size_t>(token) * static_cast<std::size_t>(2 * kv_dim);

    if (h_idx >= kv_heads) {
        const int vh = h_idx - kv_heads;
        const __nv_bfloat16* v_src = src_row + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            dst_v_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
            static_cast<std::size_t>(vh) * HeadDim;
        pdl_launch_dependents();
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] =
                pdl_load_gpu_relaxed_u2(reinterpret_cast<const uint2*>(v_src) + lane);
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                load_dep_u32(reinterpret_cast<const uint32_t*>(v_src) + lane);
        }
        return;
    }

    const __nv_bfloat16* src = src_row + h_idx * HeadDim;
    __nv_bfloat16* dst =
        dst_k_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(h_idx) * HeadDim;
    if constexpr (!ApplyRope) {
        (void)neg_2_log_theta_over_d;
    }
    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 64));
        const float b0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float b1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 96));
        const float ss = warp_reduce_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const __nv_bfloat16 ha0 = __float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane]));
        const __nv_bfloat16 ha1 =
            __float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 64]));
        const __nv_bfloat16 hb0 =
            __float2bfloat16_rn(b0 * inv * __bfloat162float(k_norm_w[lane + 32]));
        const __nv_bfloat16 hb1 =
            __float2bfloat16_rn(b1 * inv * __bfloat162float(k_norm_w[lane + 96]));
        pdl_launch_dependents();
        if constexpr (ApplyRope) {
            apply_neox_rope_pair(__bfloat162float(ha0), __bfloat162float(ha1), lane, pos,
                                 neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
            apply_neox_rope_pair(__bfloat162float(hb0), __bfloat162float(hb1), lane + 32, pos,
                                 neg_2_log_theta_over_d, dst[lane + 32], dst[lane + 96]);
        } else {
            dst[lane] = ha0;
            dst[lane + 64] = ha1;
            dst[lane + 32] = hb0;
            dst[lane + 96] = hb1;
        }
    } else {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float ss = warp_reduce_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const __nv_bfloat16 ha0 = __float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane]));
        const __nv_bfloat16 ha1 =
            __float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 32]));
        pdl_launch_dependents();
        if constexpr (ApplyRope) {
            apply_neox_rope_pair(__bfloat162float(ha0), __bfloat162float(ha1), lane, pos,
                                 neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
        } else {
            dst[lane] = ha0;
            dst[lane + 32] = ha1;
        }
    }
}

__global__ void __launch_bounds__(256)
gather_pred_rows_bf16_kernel(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ out,
                             int block_size, int hidden, bool shift_label, uint32_t zero_opaque) {
    const int dst_row = static_cast<int>(blockIdx.x);
    const int pred_per_slot = block_size - 1;
    const int slot = dst_row / pred_per_slot;
    const int pos = dst_row - slot * pred_per_slot;
    const int src_row = slot * block_size + (shift_label ? pos : (pos + 1));
    const __nv_bfloat16* src = h + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(hidden);
    __nv_bfloat16* dst = out + static_cast<std::size_t>(dst_row) * static_cast<std::size_t>(hidden);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
    if ((hidden & 7) == 0) {
        const int vecs = hidden >> 3;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < vecs; i += 256) d4[i] = load_dep_u4(s4 + i);
    } else {
        for (int i = tid; i < hidden; i += 256) dst[i] = pdl_ldg_dep_bf16(src + i);
    }
}

__global__ void __launch_bounds__(256)
grouped_conv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out,
                    int hidden, int block_size, int taps, int group_size, int num_groups,
                    int delta_row_stride, int delta_side_offset, bool add_to_out,
                    uint32_t zero_opaque) {
    const int row = static_cast<int>(blockIdx.x);
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;
    pdl_wait_fenced(zero_opaque);

    if ((hidden & 7) == 0 && (group_size & 7) == 0) {
        const int col = (static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x)) << 3;
        if (col >= hidden) return;
        const int g = col / group_size;
        float xf[8], bf[8];
        seppia::kernels::unpack_bf16x8(load_dep_u4(x + row_off + col), xf);
        seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(base + col), bf);
        const float d0 = __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = (bf[j] + d0) * xf[j];
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                float bt[8], pt[8];
                seppia::kernels::unpack_bf16x8(
                    seppia::kernels::ld_ro_weight_u128(
                        base + static_cast<std::size_t>(tap) * hidden + col),
                    bt);
                seppia::kernels::unpack_bf16x8(
                    load_dep_u4(x + static_cast<std::size_t>(row - tap) * hidden + col), pt);
                const float dt =
                    __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(bt[j] + dt, pt[j], acc[j]);
            }
        }
        if (add_to_out) {
            float rf[8];
            seppia::kernels::unpack_bf16x8(load_dep_u4(out + row_off + col), rf);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = rf[j] + seppia::kernels::round_bf16(acc[j]);
            }
        }
        pdl_launch_dependents();
        const uint4 out_v = make_uint4(
            seppia::kernels::pack_bf16x2(acc[0], acc[1]),
            seppia::kernels::pack_bf16x2(acc[2], acc[3]),
            seppia::kernels::pack_bf16x2(acc[4], acc[5]),
            seppia::kernels::pack_bf16x2(acc[6], acc[7]));
        *reinterpret_cast<uint4*>(out + row_off + col) = out_v;
        return;
    }

    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;
    const int g = col / group_size;
    float acc = (__bfloat162float(base[col]) + __bfloat162float(pdl_ldg_dep_bf16(d_row + g))) *
                __bfloat162float(pdl_ldg_dep_bf16(x + row_off + static_cast<std::size_t>(col)));
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                      static_cast<std::size_t>(col)]) +
                __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
            const std::size_t prev_off =
                static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
            acc = fmaf(c_tap, __bfloat162float(pdl_ldg_dep_bf16(x + prev_off + static_cast<std::size_t>(col))), acc);
        }
    }
    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    pdl_launch_dependents();
    if (add_to_out) {
        const float cur = __bfloat162float(pdl_ldg_dep_bf16(out + row_off + static_cast<std::size_t>(col)));
        out[row_off + static_cast<std::size_t>(col)] =
            __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + static_cast<std::size_t>(col)] = fin;
    }
}

constexpr int k_attn_bc = 16;
constexpr int k_attn_q_warps = 2;
constexpr int k_attn_q_tile = k_attn_q_warps * 16;

inline int attn_split_count(int block_size, int q_heads, int kv_heads, int num_slots = 1) noexcept {
    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const int total = num_slots * kv_heads * q_tiles;
    const int s = 128 / (total > 0 ? total : 1);
    return (s < 1) ? 1 : ((s > 32) ? 32 : s);
}

template <int HeadDim, bool SplitK, bool Batched = false>
__global__ void __launch_bounds__(64)
block_attention_mma_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k_blk,
                           const __nv_bfloat16* __restrict__ v_blk,
                           const __nv_bfloat16* __restrict__ k_ring,
                           const __nv_bfloat16* __restrict__ v_ring,
                           __nv_bfloat16* __restrict__ out,
                           float* __restrict__ split_scratch, int block_size, int q_heads,
                           int kv_heads, const int64_t* __restrict__ prefix_len_dev,
                           int64_t prefix_len_scalar, int ring_slots, int sliding_window,
                           bool is_causal, int num_splits,
                           const __nv_bfloat16* const* __restrict__ k_rings_dev,
                           const __nv_bfloat16* const* __restrict__ v_rings_dev,
                           int q_tiles_per_slot, uint32_t zero_opaque) {
    constexpr int k_dch = HeadDim / 8;
    const int kvh = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int slot = Batched ? (by / q_tiles_per_slot) : 0;
    const int q_tile = Batched ? (by - slot * q_tiles_per_slot) : by;
    const int split = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    const int q_per_kvh = gqa * block_size;
    const int q_local_base = q_tile * k_attn_q_tile;

    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Batched) {
        const std::size_t q_slot_off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
            static_cast<std::size_t>(q_dim);
        const std::size_t kv_slot_off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
            static_cast<std::size_t>(kv_dim);
        q += q_slot_off;
        k_blk += kv_slot_off;
        v_blk += kv_slot_off;
        out += q_slot_off;
        k_ring = k_rings_dev[slot];
        v_ring = v_rings_dev[slot];
        if constexpr (SplitK) {
            split_scratch += static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_heads) *
                             static_cast<std::size_t>(block_size) *
                             static_cast<std::size_t>(num_splits) * (HeadDim + 4);
        }
    }

    const int64_t prefix_len =
        Batched ? load_dep_i64(prefix_len_dev + slot)
                : (prefix_len_dev != nullptr ? load_dep_i64(prefix_len_dev) : prefix_len_scalar);
    const int64_t r_lo_all = (prefix_len > static_cast<int64_t>(ring_slots))
                                 ? (prefix_len - static_cast<int64_t>(ring_slots))
                                 : int64_t{0};
    int64_t k_min_all = r_lo_all;
    if (sliding_window > 0) {
        const int64_t w_lo0 = prefix_len - static_cast<int64_t>(sliding_window - 1);
        if (w_lo0 > k_min_all) k_min_all = w_lo0;
    }
    const int64_t ctx_count_all = (prefix_len > k_min_all) ? (prefix_len - k_min_all) : int64_t{0};
    const int64_t total_k_all = ctx_count_all + static_cast<int64_t>(block_size);

    int64_t t_begin = 0;
    int64_t t_end = total_k_all;
    if constexpr (SplitK) {
        const int64_t total_tiles = (total_k_all + k_attn_bc - 1) / k_attn_bc;
        const int64_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        t_begin = static_cast<int64_t>(split) * tiles_per_split * k_attn_bc;
        const int64_t t_cap = (static_cast<int64_t>(split) + 1) * tiles_per_split * k_attn_bc;
        t_end = (t_cap < total_k_all) ? t_cap : total_k_all;
        if (t_begin >= t_end) {
            pdl_launch_dependents();
            if (tid < k_attn_q_tile) {
                const int q_local = q_local_base + tid;
                if (q_local < q_per_kvh) {
                    const int qh_off = q_local / block_size;
                    const int qi = q_local - qh_off * block_size;
                    const int qh = kvh * gqa + qh_off;
                    const std::size_t vec_idx =
                        (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                         static_cast<std::size_t>(qi)) *
                            static_cast<std::size_t>(num_splits) +
                        static_cast<std::size_t>(split);
                    float* dst = split_scratch + vec_idx * (HeadDim + 4);
                    dst[HeadDim] = -INFINITY;
                    dst[HeadDim + 1] = 0.0f;
                }
            }
            return;
        }
    }

    __shared__ __align__(16) uint16_t sm_q[k_attn_q_tile * HeadDim];
    __shared__ __align__(16) uint16_t sm_k[k_attn_bc * HeadDim];
    __shared__ __align__(16) uint16_t sm_v[k_attn_bc * HeadDim];

    for (int i = tid; i < k_attn_q_tile * k_dch; i += 64) {
        const int r = i / k_dch;
        const int ch = i - r * k_dch;
        const int q_local = q_local_base + r;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (q_local < q_per_kvh) {
            const int qh_off = q_local / block_size;
            const int qi = q_local - qh_off * block_size;
            const int qh = kvh * gqa + qh_off;
            const std::size_t off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(ch * 8);
            qv = load_dep_u4(q + off);
        }
        *reinterpret_cast<uint4*>(sm_q + seppia::kernels::swizzle_chunk<k_dch>(r, ch)) = qv;
    }
    __syncthreads();

    int64_t k_lo[2] = {0, 0};
    int64_t k_hi[2] = {-1, -1};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local < q_per_kvh) {
            const int qi = q_local % block_size;
            const int64_t q_pos = prefix_len + static_cast<int64_t>(qi);
            int64_t lo = r_lo_all;
            if (sliding_window > 0) {
                const int64_t w_lo = q_pos - static_cast<int64_t>(sliding_window - 1);
                if (w_lo > lo) lo = w_lo;
            }
            k_lo[r] = lo;
            k_hi[r] = is_causal ? q_pos : (prefix_len + static_cast<int64_t>(block_size - 1));
        }
    }

    const float scale_log2e = rsqrtf(static_cast<float>(HeadDim)) * 1.44269504088896340736f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[k_dch][4];
#pragma unroll
    for (int dt = 0; dt < k_dch; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }

    int64_t tile_slot0 =
        (t_begin < ctx_count_all) ? ((k_min_all + t_begin) % static_cast<int64_t>(ring_slots)) : 0;

    constexpr int k_rows_per_step = 64 / k_dch;
    constexpr int k_load_steps = k_attn_bc / k_rows_per_step;
    const int row_in_step = tid / k_dch;
    const int ch = tid - row_in_step * k_dch;

    for (int64_t t0 = t_begin; t0 < t_end; t0 += k_attn_bc) {
#pragma unroll
        for (int s = 0; s < k_load_steps; ++s) {
            const int kr = s * k_rows_per_step + row_in_step;
            const int64_t t = t0 + static_cast<int64_t>(kr);
            const bool valid_row = (t < t_end);
            const __nv_bfloat16* k_src = k_blk;
            const __nv_bfloat16* v_src = v_blk;
            if (valid_row) {
                if (t < ctx_count_all) {
                    int64_t slot = tile_slot0 + static_cast<int64_t>(kr);
                    if (ring_slots >= k_attn_bc) {
                        if (slot >= ring_slots) slot -= ring_slots;
                    } else {
                        slot %= static_cast<int64_t>(ring_slots);
                    }
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_ring + off;
                    v_src = v_ring + off;
                } else {
                    const int64_t bi = t - ctx_count_all;
                    const std::size_t off =
                        static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_blk + off;
                    v_src = v_blk + off;
                }
            }
            const int nbytes = valid_row ? 16 : 0;
            seppia::kernels::cp_async16(
                sm_k + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), k_src, nbytes);
            seppia::kernels::cp_async16(
                sm_v + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), v_src, nbytes);
        }
        seppia::kernels::cp_async_commit();
        if (t0 + k_attn_bc < ctx_count_all) {
            if (ring_slots >= k_attn_bc) {
                tile_slot0 += k_attn_bc;
                if (tile_slot0 >= ring_slots) tile_slot0 -= ring_slots;
            } else {
                tile_slot0 = (k_min_all + t0 + k_attn_bc) % static_cast<int64_t>(ring_slots);
            }
        }
        seppia::kernels::cp_async_wait<0>();
        __syncthreads();

        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t qa[4];
            seppia::kernels::ldmatrix_x4(
                qa, sm_q + seppia::kernels::swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                                 kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            seppia::kernels::ldmatrix_x4(
                kb, sm_k + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 4) << 3),
                                                                 kk * 2 + ((lane >> 3) & 1)));
            seppia::kernels::mma_m16n8k16_bf16(sc[0], qa, kb[0], kb[1]);
            seppia::kernels::mma_m16n8k16_bf16(sc[1], qa, kb[2], kb[3]);
        }

        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int kr = nt * 8 + (lane & 3) * 2 + (e & 1);
                const int64_t t = t0 + static_cast<int64_t>(kr);
                const int64_t k_pos = k_min_all + t;
                const bool ok = (t < t_end) && (k_pos >= k_lo[r]) && (k_pos <= k_hi[r]);
                const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                sc[nt][e] = x;
                rmax[r] = fmaxf(rmax[r], x);
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            if (rmax[r] == -INFINITY) {
                alpha[r] = 1.0f;
                mref[r] = (m[r] == -INFINITY) ? 0.0f : m[r];
            } else {
                const float m_new = fmaxf(m[r], rmax[r]);
                alpha[r] = (m[r] == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m[r] - m_new);
                m[r] = m_new;
                mref[r] = m_new;
                l[r] *= alpha[r];
            }
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[4];
        {
            const float p00 = seppia::kernels::ex2_approx_ftz(sc[0][0] - mref[0]);
            const float p01 = seppia::kernels::ex2_approx_ftz(sc[0][1] - mref[0]);
            const float p02 = seppia::kernels::ex2_approx_ftz(sc[0][2] - mref[1]);
            const float p03 = seppia::kernels::ex2_approx_ftz(sc[0][3] - mref[1]);
            const float p10 = seppia::kernels::ex2_approx_ftz(sc[1][0] - mref[0]);
            const float p11 = seppia::kernels::ex2_approx_ftz(sc[1][1] - mref[0]);
            const float p12 = seppia::kernels::ex2_approx_ftz(sc[1][2] - mref[1]);
            const float p13 = seppia::kernels::ex2_approx_ftz(sc[1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[0] = seppia::kernels::pack_bf16x2(p00, p01);
            pa[1] = seppia::kernels::pack_bf16x2(p02, p03);
            pa[2] = seppia::kernels::pack_bf16x2(p10, p11);
            pa[3] = seppia::kernels::pack_bf16x2(p12, p13);
        }

#pragma unroll
        for (int dp = 0; dp < k_dch / 2; ++dp) {
            uint32_t vb[4];
            seppia::kernels::ldmatrix_x4_trans(
                vb, sm_v + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 3) & 1) * 8,
                                                                 dp * 2 + (lane >> 4)));
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp], pa, vb[0], vb[1]);
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp + 1], pa, vb[2], vb[3]);
        }
        __syncthreads();
    }

    pdl_launch_dependents();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local >= q_per_kvh) continue;
        const int qh_off = q_local / block_size;
        const int qi = q_local - qh_off * block_size;
        const int qh = kvh * gqa + qh_off;
        if constexpr (SplitK) {
            const std::size_t vec_idx =
                (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                 static_cast<std::size_t>(qi)) *
                    static_cast<std::size_t>(num_splits) +
                static_cast<std::size_t>(split);
            float* dst = split_scratch + vec_idx * (HeadDim + 4);
            if ((lane & 3) == 0) {
                dst[HeadDim] = m[r];
                dst[HeadDim + 1] = l[r];
            }
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<float2*>(dst + dt * 8 + (lane & 3) * 2) =
                    make_float2(o[dt][r * 2], o[dt][r * 2 + 1]);
            }
        } else {
            const float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
            const std::size_t row_off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim;
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<uint32_t*>(out + row_off + dt * 8 + (lane & 3) * 2) =
                    seppia::kernels::pack_bf16x2(o[dt][r * 2] * inv, o[dt][r * 2 + 1] * inv);
            }
        }
    }
}

template <int HeadDim, bool Batched = false>
__global__ void __launch_bounds__(32)
block_attention_reduce_kernel(const float* __restrict__ split_scratch,
                              __nv_bfloat16* __restrict__ out, int block_size, int q_heads,
                              int num_splits, uint32_t zero_opaque) {
    constexpr int k_vec = (HeadDim == 128) ? 4 : 2;
    const int qh = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int slot = Batched ? (by / block_size) : 0;
    const int qi = Batched ? (by - slot * block_size) : by;
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Batched) {
        split_scratch += static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_heads) *
                         static_cast<std::size_t>(block_size) *
                         static_cast<std::size_t>(num_splits) * (HeadDim + 4);
        out += static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
               static_cast<std::size_t>(q_dim);
    }
    const std::size_t q_vec_idx =
        static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
        static_cast<std::size_t>(qi);
    const float* base =
        split_scratch + q_vec_idx * static_cast<std::size_t>(num_splits) * (HeadDim + 4);

    float m_all = -INFINITY;
    float l_all = 0.0f;
    float acc[k_vec] = {};
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + static_cast<std::size_t>(s) * (HeadDim + 4);
        const float ls = pdl_ldg_dep_f32(sp + HeadDim + 1);
        if (ls <= 0.0f) continue;
        const float ms = pdl_ldg_dep_f32(sp + HeadDim);
        const float m_new = fmaxf(m_all, ms);
        const float w_old =
            (m_all == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m_all - m_new);
        const float w_new = seppia::kernels::ex2_approx_ftz(ms - m_new);
        m_all = m_new;
        l_all = fmaf(l_all, w_old, ls * w_new);
        if constexpr (HeadDim == 128) {
            const float4 v = pdl_ldg_dep_f32x4(reinterpret_cast<const float4*>(sp + lane * 4));
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
            acc[2] = fmaf(acc[2], w_old, v.z * w_new);
            acc[3] = fmaf(acc[3], w_old, v.w * w_new);
        } else {
            const float2 v = pdl_ldg_dep_f32x2(reinterpret_cast<const float2*>(sp + lane * 2));
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
        }
    }

    pdl_launch_dependents();
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const std::size_t out_off =
        static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
        static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(lane * k_vec);
    if constexpr (HeadDim == 128) {
        uint2 raw;
        raw.x = seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
        raw.y = seppia::kernels::pack_bf16x2(acc[2] * inv, acc[3] * inv);
        *reinterpret_cast<uint2*>(out + out_off) = raw;
    } else {
        *reinterpret_cast<uint32_t*>(out + out_off) =
            seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
    }
}

template <int HeadDim, bool Batched>
void launch_block_attention(dim3 grid, dim3 rgrid, int splits, const __nv_bfloat16* q,
                            const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
                            const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring,
                            const __nv_bfloat16* const* k_rings_dev,
                            const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out,
                            float* split_scratch, int block_size, int q_heads, int kv_heads,
                            const int64_t* prefix_lens_dev, int64_t prefix_len, int ring_slots,
                            int sliding_window, bool is_causal, int q_tiles, Stream stream) {
    const bool pdl = pdl_device_enabled();
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(block_attention_mma_kernel<HeadDim, true, Batched>, grid, dim3(64), 0,
                              stream, pdl, q, k_blk, v_blk, k_ring, v_ring, out, split_scratch,
                              block_size, q_heads, kv_heads, prefix_lens_dev, prefix_len,
                              ring_slots, sliding_window, is_causal, splits, k_rings_dev,
                              v_rings_dev, q_tiles, 0u));
        CUDA_CHECK(pdl_launch(block_attention_reduce_kernel<HeadDim, Batched>, rgrid, dim3(32), 0,
                              stream, pdl, split_scratch, out, block_size, q_heads, splits, 0u));
    } else {
        CUDA_CHECK(pdl_launch(block_attention_mma_kernel<HeadDim, false, Batched>, grid, dim3(64),
                              0, stream, pdl, q, k_blk, v_blk, k_ring, v_ring, out,
                              static_cast<float*>(nullptr), block_size, q_heads, kv_heads,
                              prefix_lens_dev, prefix_len, ring_slots, sliding_window, is_causal, 1,
                              k_rings_dev, v_rings_dev, q_tiles, 0u));
    }
}

template <bool Batched>
void launch_block_attention_checked(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                    const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                                    const __nv_bfloat16* v_ring,
                                    const __nv_bfloat16* const* k_rings_dev,
                                    const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out,
                                    int num_slots, int block_size, int q_heads, int kv_heads,
                                    int head_dim, const int64_t* prefix_lens_dev,
                                    int64_t prefix_len, int ring_slots, int sliding_window,
                                    bool is_causal, Stream stream, float* split_scratch,
                                    std::size_t split_scratch_bytes) {
    if constexpr (Batched) {
        if (num_slots <= 0 || block_size <= 0) return;
    }
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && out != nullptr &&
                     (Batched ? (k_rings_dev != nullptr && v_rings_dev != nullptr &&
                                 prefix_lens_dev != nullptr)
                              : (k_ring != nullptr && v_ring != nullptr)),
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128, "dflash2::block_attention: unsupported head_dim");

    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const std::size_t need_ws =
        block_attention_scratch_bytes(block_size, q_heads, kv_heads, head_dim, num_slots);
    int splits = (split_scratch != nullptr && split_scratch_bytes >= need_ws && need_ws > 0)
                     ? attn_split_count(block_size, q_heads, kv_heads, num_slots)
                     : 1;
    if constexpr (!Batched) {
        if (splits > 1 && prefix_lens_dev == nullptr) {
            const int64_t ctx_max = (prefix_len > static_cast<int64_t>(ring_slots))
                                        ? static_cast<int64_t>(ring_slots)
                                        : (prefix_len > 0 ? prefix_len : 0);
            const int64_t total_max = ctx_max + static_cast<int64_t>(block_size);
            const int max_useful = static_cast<int>((total_max + k_attn_bc - 1) / k_attn_bc);
            if (max_useful < splits) splits = (max_useful > 1) ? max_useful : 1;
        }
    }
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_slots * q_tiles),
                    static_cast<unsigned>(splits));
    const dim3 rgrid(static_cast<unsigned>(q_heads), static_cast<unsigned>(num_slots * block_size));
    const int q_tiles_arg = Batched ? q_tiles : 1;
    if (head_dim == 128) {
        launch_block_attention<128, Batched>(grid, rgrid, splits, q, k_blk, v_blk, k_ring, v_ring,
                                             k_rings_dev, v_rings_dev, out, split_scratch,
                                             block_size, q_heads, kv_heads, prefix_lens_dev,
                                             prefix_len, ring_slots, sliding_window, is_causal,
                                             q_tiles_arg, stream);
    } else {
        launch_block_attention<64, Batched>(grid, rgrid, splits, q, k_blk, v_blk, k_ring, v_ring,
                                            k_rings_dev, v_rings_dev, out, split_scratch,
                                            block_size, q_heads, kv_heads, prefix_lens_dev,
                                            prefix_len, ring_slots, sliding_window, is_causal,
                                            q_tiles_arg, stream);
    }
}

template <bool Segmented, bool ApplyRope>
void launch_fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                                __nv_bfloat16* v, int total_rows, int block_size, int q_heads,
                                int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                                const int64_t* prefix_lens_dev, int64_t prefix_len,
                                const int64_t* rope_offset_dev, Stream stream) {
    SEPPIA_CHECK(qkv != nullptr && q_norm_w != nullptr && k_norm_w != nullptr && q != nullptr &&
                     k != nullptr && v != nullptr &&
                     (!Segmented || !ApplyRope || prefix_lens_dev != nullptr),
                 "dflash2::fused_qkv_norm_rope: null pointer");
    SEPPIA_CHECK(q_heads > 0 && kv_heads > 0 && (!ApplyRope || rope_theta > 1.0f),
                 "dflash2::fused_qkv_norm_rope: invalid shape");
    const float neg_2_log_theta_over_d =
        ApplyRope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                       static_cast<double>(head_dim))
                  : 0.0f;
    const dim3 grid(static_cast<unsigned>(total_rows),
                    static_cast<unsigned>(q_heads + 2 * kv_heads));
    const bool pdl = pdl_device_enabled();
    if (head_dim == 128) {
        CUDA_CHECK(pdl_launch(fused_qkv_norm_rope_kernel<128, Segmented, ApplyRope>, grid, dim3(32),
                              0, stream, pdl, qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, prefix_lens_dev, prefix_len,
                              rope_offset_dev, block_size, 0u));
    } else if (head_dim == 64) {
        CUDA_CHECK(pdl_launch(fused_qkv_norm_rope_kernel<64, Segmented, ApplyRope>, grid, dim3(32),
                              0, stream, pdl, qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, prefix_lens_dev, prefix_len,
                              rope_offset_dev, block_size, 0u));
    } else {
        throw std::invalid_argument("dflash2::fused_qkv_norm_rope: unsupported head_dim");
    }
}

template <bool Segmented, bool ApplyRope>
void launch_fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                     __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                                     const BatchCommitRings* rings_dev, int total_rows,
                                     int kv_heads, int head_dim, float rms_norm_eps,
                                     float rope_theta, const int64_t* start_pos_dev,
                                     int64_t start_pos, int ring_slots, Stream stream) {
    SEPPIA_CHECK(kv != nullptr && k_norm_w != nullptr &&
                     (Segmented ? (rings_dev != nullptr) : (k_ring != nullptr && v_ring != nullptr)),
                 "dflash2::fused_kv_norm_rope_store: null pointer");
    SEPPIA_CHECK(kv_heads > 0 && ring_slots > 0 && (!ApplyRope || rope_theta > 1.0f),
                 "dflash2::fused_kv_norm_rope_store: invalid shape");
    const float neg_2_log_theta_over_d =
        ApplyRope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                       static_cast<double>(head_dim))
                  : 0.0f;
    const dim3 grid(static_cast<unsigned>(total_rows), static_cast<unsigned>(2 * kv_heads));
    const bool pdl = pdl_device_enabled();
    if (head_dim == 128) {
        CUDA_CHECK(pdl_launch(fused_kv_norm_rope_store_kernel<128, Segmented, ApplyRope>, grid,
                              dim3(32), 0, stream, pdl, kv, k_norm_w, k_ring, v_ring, rings_dev,
                              kv_heads, rms_norm_eps, neg_2_log_theta_over_d, start_pos_dev,
                              start_pos, ring_slots, 0u));
    } else if (head_dim == 64) {
        CUDA_CHECK(pdl_launch(fused_kv_norm_rope_store_kernel<64, Segmented, ApplyRope>, grid,
                              dim3(32), 0, stream, pdl, kv, k_norm_w, k_ring, v_ring, rings_dev,
                              kv_heads, rms_norm_eps, neg_2_log_theta_over_d, start_pos_dev,
                              start_pos, ring_slots, 0u));
    } else {
        throw std::invalid_argument("dflash2::fused_kv_norm_rope_store: unsupported head_dim");
    }
}

}  // namespace

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && norm_w != nullptr &&
                     residual != nullptr && h_out != nullptr,
                 "dflash2::grouped_conv_add_norm: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv_add_norm: invalid shape");
    const int num_groups = hidden / group_size;
    auto is_aligned_16 = [](const void* p) noexcept {
        return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
    };
    const bool can_vec = (hidden & 7) == 0 && (group_size & 7) == 0 && hidden <= 8192 &&
                         is_aligned_16(x) && is_aligned_16(base) && is_aligned_16(norm_w) &&
                         is_aligned_16(residual) && is_aligned_16(h_out);
    const dim3 grid(static_cast<unsigned>(tokens));
    const bool pdl = pdl_device_enabled();
    if (can_vec && hidden <= 4096) {
        if (taps == 2) {
            CUDA_CHECK(pdl_launch(grouped_conv_add_norm_vec_kernel<256, true>, grid, dim3(256), 0,
                                  stream, pdl, x, delta, base, norm_w, residual, h_out, hidden,
                                  block_size, taps, group_size, num_groups, delta_row_stride,
                                  delta_side_offset, rms_norm_eps, 0u));
        } else {
            CUDA_CHECK(pdl_launch(grouped_conv_add_norm_vec_kernel<256, false>, grid, dim3(256), 0,
                                  stream, pdl, x, delta, base, norm_w, residual, h_out, hidden,
                                  block_size, taps, group_size, num_groups, delta_row_stride,
                                  delta_side_offset, rms_norm_eps, 0u));
        }
        return;
    }
    if (can_vec) {
        if (taps == 2) {
            CUDA_CHECK(pdl_launch(grouped_conv_add_norm_vec_kernel<512, true>, grid, dim3(512), 0,
                                  stream, pdl, x, delta, base, norm_w, residual, h_out, hidden,
                                  block_size, taps, group_size, num_groups, delta_row_stride,
                                  delta_side_offset, rms_norm_eps, 0u));
        } else {
            CUDA_CHECK(pdl_launch(grouped_conv_add_norm_vec_kernel<512, false>, grid, dim3(512), 0,
                                  stream, pdl, x, delta, base, norm_w, residual, h_out, hidden,
                                  block_size, taps, group_size, num_groups, delta_row_stride,
                                  delta_side_offset, rms_norm_eps, 0u));
        }
        return;
    }
    CUDA_CHECK(pdl_launch(grouped_conv_add_norm_scalar_kernel, grid, dim3(256), 0, stream, pdl, x,
                          delta, base, norm_w, residual, h_out, hidden, block_size, taps,
                          group_size, num_groups, delta_row_stride, delta_side_offset, rms_norm_eps,
                          0u));
}

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int block_size, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_lens_dev,
                         int64_t prefix_len, Stream stream, int num_slots,
                         const int64_t* rope_offset_dev, bool apply_rope) {
    if (num_slots <= 0 || block_size <= 0) return;
    if (num_slots > 1) {
        if (apply_rope) {
            launch_fused_qkv_norm_rope<true, true>(qkv, q_norm_w, k_norm_w, q, k, v,
                                                   num_slots * block_size, block_size, q_heads,
                                                   kv_heads, head_dim, rms_norm_eps, rope_theta,
                                                   prefix_lens_dev, 0, nullptr, stream);
        } else {
            launch_fused_qkv_norm_rope<true, false>(qkv, q_norm_w, k_norm_w, q, k, v,
                                                    num_slots * block_size, block_size, q_heads,
                                                    kv_heads, head_dim, rms_norm_eps, rope_theta,
                                                    prefix_lens_dev, 0, nullptr, stream);
        }
    } else if (apply_rope) {
        launch_fused_qkv_norm_rope<false, true>(qkv, q_norm_w, k_norm_w, q, k, v, block_size, 0,
                                                q_heads, kv_heads, head_dim, rms_norm_eps,
                                                rope_theta, prefix_lens_dev, prefix_len,
                                                rope_offset_dev, stream);
    } else {
        launch_fused_qkv_norm_rope<false, false>(qkv, q_norm_w, k_norm_w, q, k, v, block_size, 0,
                                                 q_heads, kv_heads, head_dim, rms_norm_eps,
                                                 rope_theta, prefix_lens_dev, prefix_len,
                                                 rope_offset_dev, stream);
    }
}

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream, bool apply_rope) {
    if (tokens <= 0) return;
    if (apply_rope) {
        launch_fused_kv_norm_rope_store<false, true>(kv, k_norm_w, k_ring, v_ring, nullptr, tokens,
                                                     kv_heads, head_dim, rms_norm_eps, rope_theta,
                                                     start_pos_dev, start_pos, ring_slots, stream);
    } else {
        launch_fused_kv_norm_rope_store<false, false>(kv, k_norm_w, k_ring, v_ring, nullptr, tokens,
                                                      kv_heads, head_dim, rms_norm_eps, rope_theta,
                                                      start_pos_dev, start_pos, ring_slots, stream);
    }
}

void fused_kv_norm_rope_store_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                  const BatchCommitRings* rings_dev, int total_rows, int kv_heads,
                                  int head_dim, float rms_norm_eps, float rope_theta,
                                  int ring_slots, Stream stream, bool apply_rope) {
    if (total_rows <= 0 || rings_dev == nullptr) return;
    if (apply_rope) {
        launch_fused_kv_norm_rope_store<true, true>(kv, k_norm_w, nullptr, nullptr, rings_dev,
                                                    total_rows, kv_heads, head_dim, rms_norm_eps,
                                                    rope_theta, nullptr, 0, ring_slots, stream);
    } else {
        launch_fused_kv_norm_rope_store<true, false>(kv, k_norm_w, nullptr, nullptr, rings_dev,
                                                     total_rows, kv_heads, head_dim, rms_norm_eps,
                                                     rope_theta, nullptr, 0, ring_slots, stream);
    }
}

void gather_pred_rows_bf16(const __nv_bfloat16* h, __nv_bfloat16* out, int num_slots,
                           int block_size, int hidden, bool shift_label, Stream stream) {
    if (num_slots <= 0 || block_size <= 1) return;
    SEPPIA_CHECK(h != nullptr && out != nullptr && hidden > 0,
                 "dflash2::gather_pred_rows_bf16: invalid arguments");
    const int dst_rows = num_slots * (block_size - 1);
    CUDA_CHECK(pdl_launch(gather_pred_rows_bf16_kernel, dim3(static_cast<unsigned>(dst_rows)),
                          dim3(256), 0, stream, pdl_device_enabled(), h, out, block_size, hidden,
                          shift_label, 0u));
}

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && out != nullptr,
                 "dflash2::grouped_conv: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv: invalid shape");
    const int num_groups = hidden / group_size;
    const int work = ((hidden & 7) == 0 && (group_size & 7) == 0) ? (hidden >> 3) : hidden;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((work + 255) / 256));
    CUDA_CHECK(pdl_launch(grouped_conv_kernel, grid, dim3(256), 0, stream, pdl_device_enabled(), x,
                          delta, base, out, hidden, block_size, taps, group_size, num_groups,
                          delta_row_stride, delta_side_offset, add_to_out, 0u));
}

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim, int num_slots) noexcept {
    if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || num_slots <= 0 ||
        (q_heads % kv_heads) != 0) {
        return 0;
    }
    const int splits = attn_split_count(block_size, q_heads, kv_heads, num_slots);
    if (splits <= 1) return 0;
    return static_cast<std::size_t>(num_slots) * static_cast<std::size_t>(splits) *
           static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(block_size) *
           static_cast<std::size_t>(head_dim + 4) * sizeof(float);
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream,
                     float* split_scratch, std::size_t split_scratch_bytes) {
    launch_block_attention_checked<false>(q, k_blk, v_blk, k_ring, v_ring, nullptr, nullptr, out, 1,
                                          block_size, q_heads, kv_heads, head_dim, prefix_len_dev,
                                          prefix_len, ring_slots, sliding_window, is_causal, stream,
                                          split_scratch, split_scratch_bytes);
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* const* k_rings_dev,
                     const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out, int num_slots,
                     int block_size, int q_heads, int kv_heads, int head_dim,
                     const int64_t* prefix_lens_dev, int ring_slots, int sliding_window,
                     bool is_causal, Stream stream, float* split_scratch,
                     std::size_t split_scratch_bytes) {
    launch_block_attention_checked<true>(q, k_blk, v_blk, nullptr, nullptr, k_rings_dev,
                                         v_rings_dev, out, num_slots, block_size, q_heads, kv_heads,
                                         head_dim, prefix_lens_dev, 0, ring_slots, sliding_window,
                                         is_causal, stream, split_scratch, split_scratch_bytes);
}

}  // namespace seppia::spec::dflash2::kernels
