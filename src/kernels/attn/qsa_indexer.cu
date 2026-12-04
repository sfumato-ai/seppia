#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_qsa.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_append_nw = 4;
constexpr int k_append_nt = k_append_nw * 32;
constexpr int k_score_nw = 8;
constexpr int k_score_nt = k_score_nw * 32;
constexpr int k_score_blocks_per_warp = 4;
constexpr int k_score_blocks_per_cta = k_score_nw * k_score_blocks_per_warp;
constexpr int k_score_max_x_ctas = 128;
constexpr int k_score_tc_nw = 4;
constexpr int k_score_tc_nt = k_score_tc_nw * 32;
constexpr int k_score_tc_bm = 16;
constexpr int k_score_tc_bn = 64;
constexpr int k_score_tc_min_m = 7;
constexpr int k_score_tc_max_x_decode = 256;
constexpr int k_score_tc_q_slots = 4;
constexpr int k_score_tc_dch = k_qsa_head_dim / 8;
constexpr int k_score_pf_nw = 8;
constexpr int k_score_pf_nt = k_score_pf_nw * 32;
constexpr int k_score_pf_bm = 64;
constexpr int k_score_pf_bn = 64;
constexpr int k_score_pf_min_m = 64;
constexpr int k_topk_smem_eq_cap = 2048;
constexpr int k_topk_nt = 256;
constexpr int k_max_qsa_heads = 16;

constexpr int k_topk_multi_min_blocks = 4096;
constexpr int k_topk_multi_max_m = 16;
constexpr int k_topk_hist_bins = 2048;
constexpr int k_topk_cand_eq_cap = 4096;
constexpr std::size_t k_topk_aux_hist_off = 0;
constexpr std::size_t k_topk_aux_meta_off = k_topk_hist_bins * sizeof(uint32_t);
constexpr std::size_t k_topk_aux_gt_off = k_topk_aux_meta_off + 128;
constexpr std::size_t k_topk_aux_eq_off =
    k_topk_aux_gt_off + static_cast<std::size_t>(k_qsa_max_top_blocks) * sizeof(uint64_t);
constexpr std::size_t k_topk_aux_bytes_per_row = 49152;
static_assert(k_topk_aux_eq_off + static_cast<std::size_t>(k_topk_cand_eq_cap) * sizeof(uint64_t) <=
              k_topk_aux_bytes_per_row);

__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_kernel(const uint16_t* __restrict__ k_raw,
                         const float* __restrict__ k_norm_weight, float norm_eps, int rotary_dim,
                         float neg_2_log_theta_over_d, int compress_ratio, int tokens,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         const float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b >= b_end) return;

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int slot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            float v[4];
            load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    if (k_norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(mu[0], mu[0], fmaf(mu[1], mu[1], fmaf(mu[2], mu[2], mu[3] * mu[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane);
        mu[0] *= rs * w.x;
        mu[1] *= rs * w.y;
        mu[2] *= rs * w.z;
        mu[3] *= rs * w.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(&s_vec[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
        __syncwarp();

        const int half_rot = rotary_dim >> 1;
        const float block_pos = static_cast<float>(b * compress_ratio);
        // Cody-Waite 2*pi reduction before __sincosf avoids libm local-memory stack spills.
        constexpr float k_inv_two_pi = 0.15915494309189533577f;
        constexpr float k_two_pi_hi = 6.28318500518798828125f;
        constexpr float k_two_pi_lo = 3.019915982909033e-7f;
        for (int pair = lane; pair < half_rot; pair += 32) {
            const float inv_freq = __expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
            const float angle = block_pos * inv_freq;
            const float turns = rintf(angle * k_inv_two_pi);
            const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
            float s = 0.0f;
            float c = 0.0f;
            __sincosf(rem, &s, &c);
            const float x0 = s_vec[warp][pair];
            const float x1 = s_vec[warp][pair + half_rot];
            s_vec[warp][pair] = fmaf(x0, c, -x1 * s);
            s_vec[warp][pair + half_rot] = fmaf(x0, s, x1 * c);
        }
        __syncwarp();

        const float4 r = *reinterpret_cast<const float4*>(&s_vec[warp][4 * lane]);
        mu[0] = r.x;
        mu[1] = r.y;
        mu[2] = r.z;
        mu[3] = r.w;
    }

    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__global__ void __launch_bounds__(32)
qsa_save_tail_kernel(const uint16_t* __restrict__ k_raw, int compress_ratio, int tokens,
                     int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                     float* __restrict__ k_raw_tail) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        float v[4];
        load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void __launch_bounds__(k_score_nt)
qsa_score_blocks_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                        int q_heads, int compress_ratio, int64_t pos0_val,
                        const int64_t* __restrict__ pos_dev, int max_blocks,
                        float* __restrict__ scores) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int b_first = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (b_first >= n_blocks) return;

    const auto* const q_row =
        q_idx + static_cast<std::size_t>(mi) * q_heads * k_qsa_head_dim;
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    const int grid_stride = static_cast<int>(gridDim.x) * k_score_blocks_per_cta;
    if (q_heads == 4) {
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][4 * lane]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][4 * lane]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][4 * lane]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][4 * lane]);
        for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
#pragma unroll
            for (int step = 0; step < k_score_blocks_per_warp; ++step) {
                const int b = b_base + step * k_score_nw + warp;
                if (b >= n_blocks) break;
                const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                    k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane));
                float k4[4];
                fp8x::unpack_e4m3x4(pk, k4);
                const float d0 = warp_reduce_sum(
                    fmaf(q0.x, k4[0], fmaf(q0.y, k4[1], fmaf(q0.z, k4[2], q0.w * k4[3]))));
                const float d1 = warp_reduce_sum(
                    fmaf(q1.x, k4[0], fmaf(q1.y, k4[1], fmaf(q1.z, k4[2], q1.w * k4[3]))));
                const float d2 = warp_reduce_sum(
                    fmaf(q2.x, k4[0], fmaf(q2.y, k4[1], fmaf(q2.z, k4[2], q2.w * k4[3]))));
                const float d3 = warp_reduce_sum(
                    fmaf(q3.x, k4[0], fmaf(q3.y, k4[1], fmaf(q3.z, k4[2], q3.w * k4[3]))));
                const float total =
                    fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
        return;
    }

    for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
#pragma unroll
        for (int step = 0; step < k_score_blocks_per_warp; ++step) {
            const int b = b_base + step * k_score_nw + warp;
            if (b >= n_blocks) break;
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane));
            float k4[4];
            fp8x::unpack_e4m3x4(pk, k4);
            float total = 0.0f;
            for (int h = 0; h < q_heads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
                const float d = warp_reduce_sum(
                    fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
                total += fmaxf(d, 0.0f);
            }
            if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
        }
    }
}

__device__ __forceinline__ void stage_qsa_q_head(uint16_t* dst, const uint16_t* __restrict__ q_idx,
                                                 int m_base, int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_tc_bm * k_score_tc_dch) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_tc_nt, 3)
qsa_score_blocks_tc_kernel(const uint16_t* __restrict__ q_idx,
                           const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                           int compress_ratio, int64_t pos0_val,
                           const int64_t* __restrict__ pos_dev, int max_blocks,
                           float* __restrict__ scores) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[k_score_tc_q_slots][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_first = static_cast<int>(blockIdx.x) * k_score_tc_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (p0 + m_end) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    if (b_first >= n_blocks_max) return;

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + gid + r * 8;
        if (mi < m) {
            const int64_t nv = (p0 + mi + 1) / compress_ratio;
            n_blocks_r[r] = nv < max_blocks ? static_cast<int>(nv) : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

    const bool q_resident = (q_heads <= k_score_tc_q_slots);
    if (q_resident) {
        for (int h = 0; h < q_heads; ++h) {
            stage_qsa_q_head(s_q[h], q_idx, m_base, m, q_heads, h, tid);
        }
        cp_async_wait<0>();
    }

    const int grid_stride = static_cast<int>(gridDim.x) * k_score_tc_bn;
    for (int b_base = b_first; b_base < n_blocks_max; b_base += grid_stride) {
#pragma unroll
        for (int u = 0; u < (k_score_tc_bn * (k_qsa_head_dim / 16)) / k_score_tc_nt; ++u) {
            const int id = tid + u * k_score_tc_nt;
            const int r = id >> 3;
            const int c = id & 7;
            const int b = b_base + r;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (b < n_blocks_max) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
            }
            *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
                make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                           fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
            *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
                make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                           fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
        }

        float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (q_resident) {
            __syncthreads();
            for (int h = 0; h < q_heads; ++h) {
                float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
                    uint32_t qa[4];
                    ldmatrix_x4(qa, s_q[h] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                           kk * 2 + (lane >> 4)));
                    uint32_t kb[4];
                    ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                              warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                              kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
                    mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
                }
            }
        } else {
            stage_qsa_q_head(s_q[0], q_idx, m_base, m, q_heads, 0, tid);
            cp_async_wait<0>();
            __syncthreads();
            for (int h = 0; h < q_heads; ++h) {
                const int cur = h & 1;
                if (h + 1 < q_heads) {
                    stage_qsa_q_head(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
                }
                float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
                    uint32_t qa[4];
                    ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                             kk * 2 + (lane >> 4)));
                    uint32_t kb[4];
                    ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                              warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                              kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
                    mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
                }
                if (h + 1 < q_heads) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int mi = m_base + gid + r * 8;
                const int b = b_base + warp * 16 + nt * 8 + t4 * 2 + (e & 1);
                if (b < n_blocks_r[r]) {
                    scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                        fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
                }
            }
        }

        if (b_base + grid_stride < n_blocks_max) __syncthreads();
    }
}

__device__ __forceinline__ void stage_qsa_q_head_64(uint16_t* dst,
                                                    const uint16_t* __restrict__ q_idx, int m_base,
                                                    int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_pf_bm * k_score_tc_dch) / k_score_pf_nt; ++u) {
        const int id = tid + u * k_score_pf_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_pf_nt, 2)
qsa_score_blocks_tc_prefill_kernel(const uint16_t* __restrict__ q_idx,
                                   const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                                   int compress_ratio, int64_t pos0_val,
                                   const int64_t* __restrict__ pos_dev, int max_blocks,
                                   float* __restrict__ scores) {
    __shared__ __align__(128) uint16_t s_k[k_score_pf_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[2][k_score_pf_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_pf_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_pf_bm;
    const int m_end = m_base + k_score_pf_bm < m ? (m_base + k_score_pf_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (p0 + m_end) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    if (b_base >= n_blocks_max) return;

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + wm * 16 + gid + r * 8;
        if (mi < m) {
            const int64_t nv = (p0 + mi + 1) / compress_ratio;
            n_blocks_r[r] = nv < max_blocks ? static_cast<int>(nv) : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

    stage_qsa_q_head_64(s_q[0], q_idx, m_base, m, q_heads, 0, tid);

#pragma unroll
    for (int u = 0; u < (k_score_pf_bn * (k_qsa_head_dim / 16)) / k_score_pf_nt; ++u) {
        const int id = tid + u * k_score_pf_nt;
        const int r = id >> 3;
        const int c = id & 7;
        const int b = b_base + r;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_blocks_max) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
        }
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
    }

    cp_async_wait<0>();
    __syncthreads();

    float total[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) {
            stage_qsa_q_head_64(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
        }
        float dot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(wm * 16 + (lane & 15),
                                                                     kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t kb[4];
                ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                          wn * 32 + nt2 * 16 + (lane & 7) + ((lane >> 4) << 3),
                                          kk * 2 + ((lane >> 3) & 1)));
                mma_m16n8k16_bf16(dot[nt2 * 2 + 0], qa, kb[0], kb[1]);
                mma_m16n8k16_bf16(dot[nt2 * 2 + 1], qa, kb[2], kb[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
        }
        if (h + 1 < q_heads) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            const int mi = m_base + wm * 16 + gid + r * 8;
            const int b = b_base + wn * 32 + nt * 8 + t4 * 2 + (e & 1);
            if (b < n_blocks_r[r]) {
                scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                    fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
    }
}

__device__ __forceinline__ void bitonic_sort_desc(uint64_t* items, int pad_k, int tid) {
    for (int size = 2; size <= pad_k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < pad_k; i += k_topk_nt) {
                const int j = i ^ stride;
                if (j > i) {
                    const uint64_t a = items[i];
                    const uint64_t b = items[j];
                    const bool desc = ((i & size) == 0);
                    if ((desc && a < b) || (!desc && a > b)) {
                        items[i] = b;
                        items[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void radix_select_row_exact(const float* __restrict__ score_row,
                                                       int n_blocks, int k, int pad_k,
                                                       int top_blocks, uint32_t* hist,
                                                       uint64_t* top_items, uint32_t* warp_counts,
                                                       uint32_t* meta, int32_t* __restrict__ out_row,
                                                       int tid, int warp, int lane) {
    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k);
        meta[3] = 0u;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (int b = tid; b < n_blocks; b += k_topk_nt) {
            const uint32_t key = __float_as_uint(score_row[b]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = meta[2];
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t c = hist[bin];
                if (acc + c >= rem) {
                    chosen = static_cast<uint32_t>(bin);
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            meta[0] = prefix | (chosen << shift);
            meta[1] = mask | (0xFFu << shift);
            meta[2] = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = meta[0];
    for (int b = tid; b < n_blocks; b += k_topk_nt) {
        const uint32_t key = __float_as_uint(score_row[b]);
        if (key > thresh) {
            const uint32_t slot = atomicAdd(&meta[3], 1u);
            if (slot < static_cast<uint32_t>(k)) {
                top_items[slot] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
            }
        }
    }
    __syncthreads();

    const uint32_t n_gt = meta[3];
    const uint32_t need_eq = static_cast<uint32_t>(k) - n_gt;
    uint32_t eq_done = 0u;
    for (int base = 0; base < n_blocks && eq_done < need_eq; base += k_topk_nt) {
        const int b = base + tid;
        const bool is_eq = (b < n_blocks && __float_as_uint(score_row[b]) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) warp_counts[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wc = warp_counts[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        const uint32_t eq_rank = eq_done + w_off + lane_rank;
        if (is_eq && eq_rank < need_eq) {
            top_items[n_gt + eq_rank] =
                (static_cast<uint64_t>(thresh) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
        }
        eq_done += chunk_total;
        __syncthreads();
    }

    for (int i = k + tid; i < pad_k; i += k_topk_nt) top_items[i] = 0ULL;
    __syncthreads();

    bitonic_sort_desc(top_items, pad_k, tid);
    for (int i = tid; i < top_blocks; i += k_topk_nt) {
        out_row[i] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i]));
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_select_topk_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_counts[8];
    __shared__ uint32_t meta[8];

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    if (k <= 0) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) out_row[i] = -1;
        return;
    }

    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;

    if (n_blocks <= top_blocks) {
        for (int i = tid; i < pad_k; i += k_topk_nt) {
            if (i < n_blocks) {
                const uint32_t key = __float_as_uint(score_row[i]);
                top_items[i] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(i));
            } else {
                top_items[i] = 0ULL;
            }
        }
        __syncthreads();
        bitonic_sort_desc(top_items, pad_k, tid);
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] =
                (i < k) ? static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i])) : -1;
        }
        return;
    }

    for (int i = tid; i < k_topk_hist_bins; i += k_topk_nt) hist[i] = 0u;
    __syncthreads();

    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int vec_n = aligned4 ? (n_blocks & ~3) : 0;
    const auto* const row4 = reinterpret_cast<const float4*>(score_row);
    for (int i = tid; i < (vec_n >> 2); i += k_topk_nt) {
        const float4 v = __ldg(row4 + i);
        atomicAdd(&hist[(__float_as_uint(v.x) >> 20) & 0x7FFu], 1u);
        atomicAdd(&hist[(__float_as_uint(v.y) >> 20) & 0x7FFu], 1u);
        atomicAdd(&hist[(__float_as_uint(v.z) >> 20) & 0x7FFu], 1u);
        atomicAdd(&hist[(__float_as_uint(v.w) >> 20) & 0x7FFu], 1u);
    }
    for (int b = vec_n + tid; b < n_blocks; b += k_topk_nt) {
        atomicAdd(&hist[(__float_as_uint(__ldg(score_row + b)) >> 20) & 0x7FFu], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t tb = 0u;
        uint32_t eq_cnt = 0u;
        for (int bin = k_topk_hist_bins - 1; bin >= 0; --bin) {
            const uint32_t c = hist[bin];
            if (acc + c >= static_cast<uint32_t>(k)) {
                tb = static_cast<uint32_t>(bin);
                eq_cnt = c;
                break;
            }
            acc += c;
        }
        meta[0] = tb;
        meta[1] = acc;
        meta[2] = eq_cnt;
        meta[3] = 0u;
        meta[4] = 0u;
    }
    __syncthreads();

    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_row_exact(score_row, n_blocks, k, pad_k, top_blocks, hist, top_items,
                               warp_counts, meta, out_row, tid, warp, lane);
        return;
    }

    auto emit_cand = [&](uint32_t key, int b) {
        const uint32_t bin = (key >> 20) & 0x7FFu;
        if (bin > tb) {
            const uint32_t slot = atomicAdd(&meta[3], 1u);
            if (slot < static_cast<uint32_t>(k)) {
                top_items[slot] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
            }
        } else if (bin == tb) {
            const uint32_t slot = atomicAdd(&meta[4], 1u);
            if (slot < static_cast<uint32_t>(k_topk_smem_eq_cap)) {
                cand_eq[slot] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
            }
        }
    };

    for (int i = tid; i < (vec_n >> 2); i += k_topk_nt) {
        const float4 v = __ldg(row4 + i);
        const int b0 = i << 2;
        emit_cand(__float_as_uint(v.x), b0);
        emit_cand(__float_as_uint(v.y), b0 + 1);
        emit_cand(__float_as_uint(v.z), b0 + 2);
        emit_cand(__float_as_uint(v.w), b0 + 3);
    }
    for (int b = vec_n + tid; b < n_blocks; b += k_topk_nt) {
        emit_cand(__float_as_uint(__ldg(score_row + b)), b);
    }
    __syncthreads();

    const uint32_t n_gt = meta[3];
    const uint32_t n_eq = meta[4];
    const uint32_t need = static_cast<uint32_t>(k) - n_gt;

    if (n_eq <= need) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            meta[0] = tb << 20;
            meta[1] = 0xFFF00000u;
            meta[2] = need;
            meta[3] = n_gt;
        }
        __syncthreads();

        constexpr int k_shifts[3] = {12, 4, 0};
        constexpr uint32_t k_masks[3] = {0xFFu, 0xFFu, 0x0Fu};
        constexpr int k_max_bins[3] = {255, 255, 15};

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = k_shifts[pass];
            const uint32_t bmask = k_masks[pass];
            hist[tid] = 0u;
            __syncthreads();

            const uint32_t prefix = meta[0];
            const uint32_t mask = meta[1];
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                const uint32_t key = static_cast<uint32_t>(cand_eq[i] >> 32);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & bmask], 1u);
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t rem = meta[2];
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                for (int bin = k_max_bins[pass]; bin >= 0; --bin) {
                    const uint32_t c = hist[bin];
                    if (acc + c >= rem) {
                        chosen = static_cast<uint32_t>(bin);
                        rem -= acc;
                        break;
                    }
                    acc += c;
                }
                meta[0] = prefix | (chosen << shift);
                meta[1] = mask | (bmask << shift);
                meta[2] = rem;
            }
            __syncthreads();
        }

        const uint32_t thresh_key = meta[0];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
            const uint64_t item = cand_eq[i];
            if (static_cast<uint32_t>(item >> 32) > thresh_key) {
                const uint32_t slot = atomicAdd(&meta[3], 1u);
                if (slot < static_cast<uint32_t>(k)) top_items[slot] = item;
            }
        }
        __syncthreads();

        const uint32_t filled = meta[3];
        if (filled < static_cast<uint32_t>(k)) {
            const uint32_t rem_tie = static_cast<uint32_t>(k) - filled;
            if (tid == 0) {
                meta[0] = 0u;
                meta[1] = 0u;
                meta[2] = rem_tie;
            }
            __syncthreads();

            for (int pass = 3; pass >= 0; --pass) {
                const int shift = pass * 8;
                hist[tid] = 0u;
                __syncthreads();

                const uint32_t prefix = meta[0];
                const uint32_t mask = meta[1];
                for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                    const uint64_t item = cand_eq[i];
                    if (static_cast<uint32_t>(item >> 32) == thresh_key) {
                        const uint32_t lo = static_cast<uint32_t>(item);
                        if ((lo & mask) == prefix) atomicAdd(&hist[(lo >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t rem = meta[2];
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (int bin = 255; bin >= 0; --bin) {
                        const uint32_t c = hist[bin];
                        if (acc + c >= rem) {
                            chosen = static_cast<uint32_t>(bin);
                            rem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    meta[0] = prefix | (chosen << shift);
                    meta[1] = mask | (0xFFu << shift);
                    meta[2] = rem;
                }
                __syncthreads();
            }

            const uint32_t thresh_lo = meta[0];
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                const uint64_t item = cand_eq[i];
                if (static_cast<uint32_t>(item >> 32) == thresh_key &&
                    static_cast<uint32_t>(item) >= thresh_lo) {
                    const uint32_t slot = atomicAdd(&meta[3], 1u);
                    if (slot < static_cast<uint32_t>(k)) top_items[slot] = item;
                }
            }
            __syncthreads();
        }
    }

    for (int i = k + tid; i < pad_k; i += k_topk_nt) top_items[i] = 0ULL;
    __syncthreads();

    bitonic_sort_desc(top_items, pad_k, tid);
    for (int i = tid; i < top_blocks; i += k_topk_nt) {
        out_row[i] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i]));
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_topk_init_kernel(char* __restrict__ aux_base) {
    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    char* const row_aux = aux_base + static_cast<std::size_t>(mi) * k_topk_aux_bytes_per_row;
    auto* const g_hist = reinterpret_cast<uint32_t*>(row_aux + k_topk_aux_hist_off);
    auto* const g_meta = reinterpret_cast<uint32_t*>(row_aux + k_topk_aux_meta_off);
#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_topk_nt; ++i) {
        g_hist[tid + i * k_topk_nt] = 0u;
    }
    if (tid < 8) g_meta[tid] = 0u;
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_topk_hist_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                     int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                     char* __restrict__ aux_base) {
    __shared__ uint32_t s_hist[k_topk_hist_bins];

    const int mi = static_cast<int>(blockIdx.y);
    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    if (n_blocks <= top_blocks) return;

    const int chunk = (n_blocks + parts - 1) / parts;
    const int lo = p * chunk;
    if (lo >= n_blocks) return;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;

#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_topk_nt; ++i) {
        s_hist[tid + i * k_topk_nt] = 0u;
    }
    __syncthreads();

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    for (int b = lo + tid; b < hi; b += k_topk_nt) {
        const uint32_t key = __float_as_uint(__ldg(score_row + b));
        const uint32_t bin = (key >> 20) & 0x7FFu;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    auto* const g_hist = reinterpret_cast<uint32_t*>(
        aux_base + static_cast<std::size_t>(mi) * k_topk_aux_bytes_per_row + k_topk_aux_hist_off);
#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_topk_nt; ++i) {
        const int idx = tid + i * k_topk_nt;
        const uint32_t c = s_hist[idx];
        if (c != 0u) atomicAdd(&g_hist[idx], c);
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_topk_thresh_kernel(int compress_ratio, int top_blocks, int64_t pos0_val,
                       const int64_t* __restrict__ pos_dev, int max_blocks,
                       char* __restrict__ aux_base) {
    __shared__ uint32_t s_grp[k_topk_nt];

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    if (n_blocks <= top_blocks) return;

    char* const row_aux = aux_base + static_cast<std::size_t>(mi) * k_topk_aux_bytes_per_row;
    const auto* const g_hist = reinterpret_cast<const uint32_t*>(row_aux + k_topk_aux_hist_off);
    auto* const g_meta = reinterpret_cast<uint32_t*>(row_aux + k_topk_aux_meta_off);

    uint32_t sum = 0u;
    const int base = tid * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) sum += g_hist[base + e];
    s_grp[tid] = sum;
    __syncthreads();

    if (tid == 0) {
        const uint32_t k = static_cast<uint32_t>(top_blocks);
        uint32_t acc = 0u;
        int chosen_grp = 0;
        for (int g = k_topk_nt - 1; g >= 0; --g) {
            const uint32_t c = s_grp[g];
            if (acc + c >= k) {
                chosen_grp = g;
                break;
            }
            acc += c;
        }
        uint32_t chosen_bin = 0u;
        uint32_t bin_cnt = 0u;
        for (int e = 7; e >= 0; --e) {
            const int b = chosen_grp * 8 + e;
            const uint32_t c = g_hist[b];
            if (acc + c >= k) {
                chosen_bin = static_cast<uint32_t>(b);
                bin_cnt = c;
                break;
            }
            acc += c;
        }
        g_meta[0] = chosen_bin;
        g_meta[1] = acc;
        g_meta[2] = bin_cnt;
        g_meta[5] = (bin_cnt > static_cast<uint32_t>(k_topk_cand_eq_cap)) ? 1u : 0u;
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_topk_gather_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       char* __restrict__ aux_base) {
    const int mi = static_cast<int>(blockIdx.y);
    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    if (n_blocks <= top_blocks) return;

    char* const row_aux = aux_base + static_cast<std::size_t>(mi) * k_topk_aux_bytes_per_row;
    auto* const g_meta = reinterpret_cast<uint32_t*>(row_aux + k_topk_aux_meta_off);
    if (g_meta[5] != 0u) return;

    const int chunk = (n_blocks + parts - 1) / parts;
    const int lo = p * chunk;
    if (lo >= n_blocks) return;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;

    const uint32_t tbin = g_meta[0];
    auto* const cand_gt = reinterpret_cast<uint64_t*>(row_aux + k_topk_aux_gt_off);
    auto* const cand_eq = reinterpret_cast<uint64_t*>(row_aux + k_topk_aux_eq_off);
    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;

    for (int base = lo; base < hi; base += k_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < hi);
        const uint32_t key = valid ? __float_as_uint(__ldg(score_row + b)) : 0u;
        const uint32_t bin = (key >> 20) & 0x7FFu;
        const bool is_gt = valid && (bin > tbin);
        const bool is_eq = valid && (bin == tbin);

        const uint32_t b_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        if (b_gt != 0u) {
            const int leader = __ffs(b_gt) - 1;
            uint32_t pos = 0u;
            if (lane == leader) pos = atomicAdd(&g_meta[3], static_cast<uint32_t>(__popc(b_gt)));
            pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
            if (is_gt) {
                const uint32_t idx =
                    pos + static_cast<uint32_t>(__popc(b_gt & ((1u << lane) - 1u)));
                if (idx < static_cast<uint32_t>(k_qsa_max_top_blocks)) {
                    cand_gt[idx] =
                        (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
                }
            }
        }

        const uint32_t b_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (b_eq != 0u) {
            const int leader = __ffs(b_eq) - 1;
            uint32_t pos = 0u;
            if (lane == leader) pos = atomicAdd(&g_meta[4], static_cast<uint32_t>(__popc(b_eq)));
            pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
            if (is_eq) {
                const uint32_t idx =
                    pos + static_cast<uint32_t>(__popc(b_eq & ((1u << lane) - 1u)));
                if (idx < static_cast<uint32_t>(k_topk_cand_eq_cap)) {
                    cand_eq[idx] =
                        (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_topk_finalize_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                         char* __restrict__ aux_base, int32_t* __restrict__ selected_blocks,
                         int32_t* __restrict__ selected_counts) {
    __shared__ uint32_t hist[256];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint32_t warp_counts[8];
    __shared__ uint32_t meta[4];

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    if (k <= 0) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) out_row[i] = -1;
        return;
    }

    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;

    if (n_blocks <= top_blocks) {
        for (int i = tid; i < pad_k; i += k_topk_nt) {
            if (i < n_blocks) {
                const uint32_t key = __float_as_uint(score_row[i]);
                top_items[i] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(i));
            } else {
                top_items[i] = 0ULL;
            }
        }
        __syncthreads();
        bitonic_sort_desc(top_items, pad_k, tid);
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] =
                (i < k) ? static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i])) : -1;
        }
        return;
    }

    char* const row_aux = aux_base + static_cast<std::size_t>(mi) * k_topk_aux_bytes_per_row;
    const auto* const g_meta = reinterpret_cast<const uint32_t*>(row_aux + k_topk_aux_meta_off);
    if (g_meta[5] != 0u) {
        radix_select_row_exact(score_row, n_blocks, k, pad_k, top_blocks, hist, top_items,
                               warp_counts, meta, out_row, tid, warp, lane);
        return;
    }

    const auto* const cand_gt = reinterpret_cast<const uint64_t*>(row_aux + k_topk_aux_gt_off);
    const auto* const cand_eq = reinterpret_cast<const uint64_t*>(row_aux + k_topk_aux_eq_off);
    const uint32_t n_gt = g_meta[3];
    const uint32_t n_eq = g_meta[4];

    for (uint32_t i = static_cast<uint32_t>(tid); i < n_gt; i += k_topk_nt) {
        top_items[i] = cand_gt[i];
    }
    const uint32_t need = static_cast<uint32_t>(k) - n_gt;

    if (n_eq <= need) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            meta[0] = g_meta[0] << 20;
            meta[1] = 0xFFF00000u;
            meta[2] = need;
            meta[3] = n_gt;
        }
        __syncthreads();

        constexpr int k_shifts[3] = {12, 4, 0};
        constexpr uint32_t k_masks[3] = {0xFFu, 0xFFu, 0x0Fu};
        constexpr int k_max_bins[3] = {255, 255, 15};

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = k_shifts[pass];
            const uint32_t bmask = k_masks[pass];
            hist[tid] = 0u;
            __syncthreads();

            const uint32_t prefix = meta[0];
            const uint32_t mask = meta[1];
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                const uint32_t key = static_cast<uint32_t>(cand_eq[i] >> 32);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & bmask], 1u);
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t rem = meta[2];
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                for (int bin = k_max_bins[pass]; bin >= 0; --bin) {
                    const uint32_t c = hist[bin];
                    if (acc + c >= rem) {
                        chosen = static_cast<uint32_t>(bin);
                        rem -= acc;
                        break;
                    }
                    acc += c;
                }
                meta[0] = prefix | (chosen << shift);
                meta[1] = mask | (bmask << shift);
                meta[2] = rem;
            }
            __syncthreads();
        }

        const uint32_t thresh_key = meta[0];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
            const uint64_t item = cand_eq[i];
            if (static_cast<uint32_t>(item >> 32) > thresh_key) {
                const uint32_t slot = atomicAdd(&meta[3], 1u);
                if (slot < static_cast<uint32_t>(k)) top_items[slot] = item;
            }
        }
        __syncthreads();

        const uint32_t filled = meta[3];
        if (filled < static_cast<uint32_t>(k)) {
            const uint32_t rem_tie = static_cast<uint32_t>(k) - filled;
            if (tid == 0) {
                meta[0] = 0u;
                meta[1] = 0u;
                meta[2] = rem_tie;
            }
            __syncthreads();

            for (int pass = 3; pass >= 0; --pass) {
                const int shift = pass * 8;
                hist[tid] = 0u;
                __syncthreads();

                const uint32_t prefix = meta[0];
                const uint32_t mask = meta[1];
                for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                    const uint64_t item = cand_eq[i];
                    if (static_cast<uint32_t>(item >> 32) == thresh_key) {
                        const uint32_t lo = static_cast<uint32_t>(item);
                        if ((lo & mask) == prefix) atomicAdd(&hist[(lo >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t rem = meta[2];
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (int bin = 255; bin >= 0; --bin) {
                        const uint32_t c = hist[bin];
                        if (acc + c >= rem) {
                            chosen = static_cast<uint32_t>(bin);
                            rem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    meta[0] = prefix | (chosen << shift);
                    meta[1] = mask | (0xFFu << shift);
                    meta[2] = rem;
                }
                __syncthreads();
            }

            const uint32_t thresh_lo = meta[0];
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_topk_nt) {
                const uint64_t item = cand_eq[i];
                if (static_cast<uint32_t>(item >> 32) == thresh_key &&
                    static_cast<uint32_t>(item) >= thresh_lo) {
                    const uint32_t slot = atomicAdd(&meta[3], 1u);
                    if (slot < static_cast<uint32_t>(k)) top_items[slot] = item;
                }
            }
            __syncthreads();
        }
    }

    for (int i = k + tid; i < pad_k; i += k_topk_nt) top_items[i] = 0ULL;
    __syncthreads();

    bitonic_sort_desc(top_items, pad_k, tid);
    for (int i = tid; i < top_blocks; i += k_topk_nt) {
        out_row[i] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i]));
    }
}

}  // namespace

void qsa_index_append(const QsaIndexAppend& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_append: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append: invalid rope_theta");
    SEPPIA_CHECK(args.k_raw != nullptr && args.k_raw_tail != nullptr && args.k_pool_fp8 != nullptr,
                 "qsa_index_append: null pointer");

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        args.pos_dev != nullptr
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (max_new_blocks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_kernel<<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.norm_eps,
            args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.tokens, args.pos0,
            args.pos_dev, args.k_raw_tail, args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }

    qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                          args.compress_ratio, args.tokens, args.pos0, args.pos_dev,
                                          args.k_raw_tail);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept {
    if (max_m <= 0 || max_blocks <= 0) return 0;
    const std::size_t score_b =
        static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    if (max_blocks <= k_topk_multi_min_blocks) return score_b;
    const std::size_t aligned_score_b = (score_b + 127u) & ~std::size_t{127};
    return aligned_score_b + static_cast<std::size_t>(max_m) * k_topk_aux_bytes_per_row;
}

void qsa_index_select(const QsaIndexSelect& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_index_select: invalid m");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_select: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select: top_blocks exceeds limit");
    SEPPIA_CHECK(args.q_idx != nullptr && args.k_pool_fp8 != nullptr &&
                     args.selected_blocks != nullptr,
                 "qsa_index_select: null pointer");

    const int max_blocks =
        args.max_blocks > 0
            ? args.max_blocks
            : static_cast<int>((args.pos0 + args.m) / args.compress_ratio);
    const std::size_t score_bytes =
        static_cast<std::size_t>(args.m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    const std::size_t need = qsa_index_select_scratch_bytes(args.m, max_blocks);
    SEPPIA_CHECK(max_blocks == 0 || (args.scratch != nullptr && args.scratch_bytes >= score_bytes),
                 "qsa_index_select: insufficient scratch");

    auto s = static_cast<cudaStream_t>(stream);
    auto* const scores = static_cast<float*>(args.scratch);
    const int grid_blocks =
        args.pos_dev != nullptr
            ? max_blocks
            : std::min<int>(max_blocks,
                            static_cast<int>((args.pos0 + args.m) / args.compress_ratio));

    if (grid_blocks > 0) {
        if (args.m >= k_score_pf_min_m) {
            const int grid_y = (args.m + k_score_pf_bm - 1) / k_score_pf_bm;
            const int raw_x = (grid_blocks + k_score_pf_bn - 1) / k_score_pf_bn;
            const dim3 grid(static_cast<unsigned>(raw_x), static_cast<unsigned>(grid_y));
            qsa_score_blocks_tc_prefill_kernel<<<grid, k_score_pf_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
        } else if (args.m >= k_score_tc_min_m) {
            const int grid_y = (args.m + k_score_tc_bm - 1) / k_score_tc_bm;
            const int raw_x = (grid_blocks + k_score_tc_bn - 1) / k_score_tc_bn;
            const int x_blocks =
                (grid_y == 1) ? std::min(raw_x, k_score_tc_max_x_decode) : raw_x;
            const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(grid_y));
            qsa_score_blocks_tc_kernel<<<grid, k_score_tc_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
        } else {
            const int raw_x = (grid_blocks + k_score_blocks_per_cta - 1) / k_score_blocks_per_cta;
            const dim3 grid(static_cast<unsigned>(std::min(raw_x, k_score_max_x_ctas)),
                            static_cast<unsigned>(args.m));
            qsa_score_blocks_kernel<<<grid, k_score_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const bool use_multi_topk =
        (grid_blocks > k_topk_multi_min_blocks && args.m <= k_topk_multi_max_m &&
         args.scratch_bytes >= need);
    if (use_multi_topk) {
        const std::size_t aux_off = (score_bytes + 127u) & ~std::size_t{127};
        char* const aux_base = static_cast<char*>(args.scratch) + aux_off;
        const int parts = std::clamp(128 / args.m, 4, 64);
        const dim3 pgrid(static_cast<unsigned>(parts), static_cast<unsigned>(args.m));

        qsa_topk_init_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(aux_base);
        CUDA_CHECK(cudaGetLastError());

        qsa_topk_hist_kernel<<<pgrid, k_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, aux_base);
        CUDA_CHECK(cudaGetLastError());

        qsa_topk_thresh_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
            args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, aux_base);
        CUDA_CHECK(cudaGetLastError());

        qsa_topk_gather_kernel<<<pgrid, k_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, aux_base);
        CUDA_CHECK(cudaGetLastError());

        qsa_topk_finalize_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, aux_base,
            args.selected_blocks, args.selected_counts);
        CUDA_CHECK(cudaGetLastError());
    } else {
        qsa_select_topk_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks,
            args.selected_blocks, args.selected_counts);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace seppia::kernels::attn
