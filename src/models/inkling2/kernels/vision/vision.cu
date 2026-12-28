#include "cuda/check.h"
#include "core/check.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"
#include "vision/kernels/device.cuh"
#include "models/inkling2/kernels/vision/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {
namespace {

using namespace seppia::kernels;
namespace vc = seppia::vision::kernels::detail;

constexpr int k_hidden = k_vis_hidden;
constexpr int k_heads = k_vis_heads;
constexpr int k_head_dim = k_vis_head_dim;
constexpr int k_patch_px = k_vis_patch_px;
constexpr int k_patch_dim = k_vis_patch_dim;
constexpr int k_pos_grid = k_vis_pos_grid;
constexpr int k_merged = k_vis_merged;
constexpr int k_rope_freqs = k_vis_rope_freqs;
constexpr int k_token_chunk = k_vis_token_chunk;
constexpr int k_merge_n_chunk = k_vis_merge_n_chunk;
constexpr int k_weight_group = k_vis_weight_group;
constexpr float k_ln_eps = k_vis_ln_eps;

constexpr int k_row_threads = 256;

struct InklingFaTraits {
    static constexpr int k_fa_bc = 64;
    static constexpr int k_head_dim = k_vis_head_dim;
    static constexpr int k_head_dim_pad = k_vis_head_dim;
    static constexpr int k_hidden = k_vis_hidden;
    static constexpr int k_fa_stride = k_vis_head_dim;
    static constexpr float k_scale_log2 = 0.125f * 1.4426950408889634f;

    __device__ __forceinline__ static int smem_off(int row, int ch) {
        return swizzle_chunk<k_head_dim / 8>(row, ch);
    }
};
static_assert((InklingFaTraits::k_fa_bc * (InklingFaTraits::k_head_dim_pad / 8)) % vc::k_fa_nt ==
              0);

__device__ __forceinline__ uint32_t rotate_pack_bf16x2(float a, float b, float cs, float sn) {
    return pack_bf16x2(__fadd_rn(__fmul_rn(a, cs), __fmul_rn(-b, sn)),
                       __fadd_rn(__fmul_rn(b, cs), __fmul_rn(a, sn)));
}

__global__ void __launch_bounds__(k_row_threads)
patchify_kernel(const uint8_t* __restrict__ rgb, int height, int width, int cols, int patches,
                uint16_t* __restrict__ out) {
    const int p = blockIdx.x;
    uint16_t* dst = out + static_cast<std::size_t>(p) * k_patch_dim;
    if (p >= patches) {
        for (int e = threadIdx.x; e < k_patch_dim; e += k_row_threads) dst[e] = 0;
        return;
    }
    int row = 0;
    int col = 0;
    vc::patch_position(p, cols, row, col);
    const int y0 = row * k_patch_px;
    const int x0 = col * k_patch_px;
    for (int e = threadIdx.x; e < k_patch_dim; e += k_row_threads) {
        const int py = e / (k_patch_px * 3);
        const int rem = e - py * (k_patch_px * 3);
        const int px = rem / 3;
        const int c = rem - px * 3;
        const int y = y0 + py;
        const int x = x0 + px;
        const float v = (y < height && x < width)
                            ? static_cast<float>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c])
                            : -1.0f;
        dst[e] = f32_to_bf16_bits(__fdiv_rn(__fsub_rn(v, 127.5f), 127.5f));
    }
}

__device__ __forceinline__ void axis_taps(int index, int size, int& t0, int& t1, float& w1) {
    const float src = __fsub_rn(
        __fdiv_rn(__fmul_rn(__fadd_rn(static_cast<float>(index), 0.5f), static_cast<float>(k_pos_grid)),
                  static_cast<float>(size)),
        0.5f);
    const float low = floorf(src);
    w1 = __fsub_rn(src, low);
    const int l = static_cast<int>(low);
    t0 = min(max(l, 0), k_pos_grid - 1);
    t1 = min(max(l + 1, 0), k_pos_grid - 1);
}

__global__ void __launch_bounds__(k_row_threads)
embed_kernel(const float* __restrict__ patches, const float* __restrict__ pos_table,
             const float* __restrict__ cls, int rows, int cols, float* __restrict__ h) {
    const int token = blockIdx.x;
    const int c = threadIdx.x * 4;
    const int seq = 1 + 4 * rows * cols;
    auto* out = reinterpret_cast<float4*>(h + static_cast<std::size_t>(token) * k_hidden + c);
    if (token >= seq) {
        *out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (token == 0) {
        *out = *reinterpret_cast<const float4*>(cls + c);
        return;
    }
    const int p = token - 1;
    int row = 0;
    int col = 0;
    vc::patch_position(p, cols, row, col);
    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    float wr = 0.0f, wc = 0.0f;
    axis_taps(row, rows * 2, r0, r1, wr);
    axis_taps(col, cols * 2, c0, c1, wc);
    const float w00 = __fmul_rn(1.0f - wr, 1.0f - wc);
    const float w01 = __fmul_rn(1.0f - wr, wc);
    const float w10 = __fmul_rn(wr, 1.0f - wc);
    const float w11 = __fmul_rn(wr, wc);
    auto entry = [&](int r, int cc) {
        return *reinterpret_cast<const float4*>(
            pos_table + static_cast<std::size_t>(r * k_pos_grid + cc) * k_hidden + c);
    };
    const float4 a = entry(r0, c0);
    const float4 b = entry(r0, c1);
    const float4 d = entry(r1, c0);
    const float4 e = entry(r1, c1);
    const float4 x = *reinterpret_cast<const float4*>(patches + static_cast<std::size_t>(p) * k_hidden + c);
    auto blend = [&](float xa, float pa, float pb, float pd, float pe) {
        return xa + (((pa * w00 + pb * w01) + pd * w10) + pe * w11);
    };
    *out = make_float4(blend(x.x, a.x, b.x, d.x, e.x), blend(x.y, a.y, b.y, d.y, e.y),
                       blend(x.z, a.z, b.z, d.z, e.z), blend(x.w, a.w, b.w, d.w, e.w));
}

__global__ void __launch_bounds__(k_row_threads)
qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                const float* __restrict__ inv_freq, int cols, int seq_valid, int token_base,
                int seq_padded, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                uint16_t* __restrict__ v) {
    const int local_t = blockIdx.x;
    const int token = token_base + local_t;
    const bool valid = token < seq_valid;
    float pos_row = 0.0f;
    float pos_col = 0.0f;
    if (valid && token > 0) {
        int row = 0;
        int col = 0;
        vc::patch_position(token - 1, cols, row, col);
        pos_row = static_cast<float>(row + 1);
        pos_col = static_cast<float>(col + 1);
    }
    const float* x = qkv + static_cast<std::size_t>(local_t) * (3 * k_hidden);
    for (int pair = threadIdx.x; pair < k_hidden / 2; pair += k_row_threads) {
        const int head = pair >> 5;
        const int j = pair & 31;
        const int c = head * k_head_dim + 2 * j;
        const std::size_t dst =
            (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim + 2 * j;
        if (!valid) {
            *reinterpret_cast<uint32_t*>(q + dst) = 0u;
            *reinterpret_cast<uint32_t*>(k + dst) = 0u;
            *reinterpret_cast<uint32_t*>(v + dst) = 0u;
            continue;
        }
        const float angle =
            __fmul_rn(j < k_rope_freqs ? pos_col : pos_row, inv_freq[j & (k_rope_freqs - 1)]);
        float sn = 0.0f;
        float cs = 0.0f;
        sincosf(angle, &sn, &cs);
        const float qa = x[c] + bias[c];
        const float qb = x[c + 1] + bias[c + 1];
        const float ka = x[k_hidden + c] + bias[k_hidden + c];
        const float kb = x[k_hidden + c + 1] + bias[k_hidden + c + 1];
        const float va = x[2 * k_hidden + c] + bias[2 * k_hidden + c];
        const float vb = x[2 * k_hidden + c + 1] + bias[2 * k_hidden + c + 1];
        *reinterpret_cast<uint32_t*>(q + dst) = rotate_pack_bf16x2(qa, qb, cs, sn);
        *reinterpret_cast<uint32_t*>(k + dst) = rotate_pack_bf16x2(ka, kb, cs, sn);
        *reinterpret_cast<uint32_t*>(v + dst) = pack_bf16x2(va, vb);
    }
}

__global__ void __launch_bounds__(k_row_threads)
bias_act_kernel(const float* __restrict__ x, const float* __restrict__ bias, int cols, bool gelu,
                uint16_t* __restrict__ out_bf16) {
    const int row = blockIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    for (int c = threadIdx.x * 4; c < cols; c += k_row_threads * 4) {
        float4 v = *reinterpret_cast<const float4*>(x + base + c);
        if (bias != nullptr) {
            const float4 b = *reinterpret_cast<const float4*>(bias + c);
            v.x += b.x;
            v.y += b.y;
            v.z += b.z;
            v.w += b.w;
        }
        auto act = [&](float val) { return gelu ? gelu_exact_f32(val) : val; };
        *reinterpret_cast<uint2*>(out_bf16 + base + c) =
            make_uint2(pack_bf16x2(act(v.x), act(v.y)), pack_bf16x2(act(v.z), act(v.w)));
    }
}

__global__ void __launch_bounds__(k_row_threads)
residual_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                const float* __restrict__ gamma, float* __restrict__ h) {
    const int c = threadIdx.x * 4;
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_hidden + c;
    const float4 v = *reinterpret_cast<const float4*>(y + off);
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    const float4 g = *reinterpret_cast<const float4*>(gamma + c);
    auto* out = reinterpret_cast<float4*>(h + off);
    const float4 r = *out;
    *out = make_float4(fmaf(g.x, v.x + b.x, r.x), fmaf(g.y, v.y + b.y, r.y),
                       fmaf(g.z, v.z + b.z, r.z), fmaf(g.w, v.w + b.w, r.w));
}

__global__ void __launch_bounds__(k_row_threads)
merge_kernel(const float* __restrict__ h, int tiles, int tile_base,
             uint16_t* __restrict__ out_bf16) {
    const int local_t = blockIdx.x;
    const int t = tile_base + local_t;
    uint16_t* dst = out_bf16 + static_cast<std::size_t>(local_t) * k_merged;
    const float* src = h + static_cast<std::size_t>(1 + 4 * t) * k_hidden;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = (threadIdx.x + u * k_row_threads) * 4;
        if (t < tiles) {
            const float4 v = *reinterpret_cast<const float4*>(src + c);
            *reinterpret_cast<uint2*>(dst + c) =
                make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
        } else {
            *reinterpret_cast<uint2*>(dst + c) = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void axis_taps_dyn(int index, int size, int pos_grid, int& t0, int& t1,
                                              float& w1) {
    const float src = __fsub_rn(
        __fdiv_rn(__fmul_rn(__fadd_rn(static_cast<float>(index), 0.5f), static_cast<float>(pos_grid)),
                  static_cast<float>(size)),
        0.5f);
    const float low = floorf(src);
    w1 = __fsub_rn(src, low);
    const int l = static_cast<int>(low);
    t0 = min(max(l, 0), pos_grid - 1);
    t1 = min(max(l + 1, 0), pos_grid - 1);
}

__global__ void __launch_bounds__(k_row_threads)
embed_dyn_kernel(const float* __restrict__ patches, const float* __restrict__ pos_table,
                 const float* __restrict__ cls, int rows, int cols, int hidden, int pos_grid,
                 float* __restrict__ h) {
    const int token = blockIdx.x;
    const int seq = 1 + 4 * rows * cols;
    float* out = h + static_cast<std::size_t>(token) * hidden;
    if (token >= seq) {
        for (int c = threadIdx.x; c < hidden; c += k_row_threads) out[c] = 0.0f;
        return;
    }
    if (token == 0) {
        for (int c = threadIdx.x; c < hidden; c += k_row_threads) out[c] = cls[c];
        return;
    }
    const int p = token - 1;
    int row = 0;
    int col = 0;
    vc::patch_position(p, cols, row, col);
    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    float wr = 0.0f, wc = 0.0f;
    axis_taps_dyn(row, rows * 2, pos_grid, r0, r1, wr);
    axis_taps_dyn(col, cols * 2, pos_grid, c0, c1, wc);
    const float w00 = __fmul_rn(1.0f - wr, 1.0f - wc);
    const float w01 = __fmul_rn(1.0f - wr, wc);
    const float w10 = __fmul_rn(wr, 1.0f - wc);
    const float w11 = __fmul_rn(wr, wc);
    const float* p00 = pos_table + static_cast<std::size_t>(r0 * pos_grid + c0) * hidden;
    const float* p01 = pos_table + static_cast<std::size_t>(r0 * pos_grid + c1) * hidden;
    const float* p10 = pos_table + static_cast<std::size_t>(r1 * pos_grid + c0) * hidden;
    const float* p11 = pos_table + static_cast<std::size_t>(r1 * pos_grid + c1) * hidden;
    const float* xp = patches + static_cast<std::size_t>(p) * hidden;
    for (int c = threadIdx.x; c < hidden; c += k_row_threads) {
        out[c] = xp[c] + (((p00[c] * w00 + p01[c] * w01) + p10[c] * w10) + p11[c] * w11);
    }
}

__global__ void __launch_bounds__(k_row_threads)
layernorm_dyn_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     const float* __restrict__ b, int hidden, float eps, void* __restrict__ out,
                     bool out_fp32) {
    __shared__ float sm[k_row_threads / 32];
    const int row = blockIdx.x;
    const float* xr = x + static_cast<std::size_t>(row) * hidden;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += k_row_threads) sum += xr[c];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (k_row_threads / 32)) ? sm[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) sm[0] = v / static_cast<float>(hidden);
    }
    __syncthreads();
    const float mean = sm[0];
    __syncthreads();
    float var = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += k_row_threads) {
        const float d = xr[c] - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xFFFFFFFFu, var, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (k_row_threads / 32)) ? sm[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) sm[0] = rsqrtf(v / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    if (out_fp32) {
        auto* dst = static_cast<float*>(out) + static_cast<std::size_t>(row) * hidden;
        for (int c = threadIdx.x; c < hidden; c += k_row_threads) {
            dst[c] = (xr[c] - mean) * inv * w[c] + b[c];
        }
    } else {
        auto* dst = static_cast<uint16_t*>(out) + static_cast<std::size_t>(row) * hidden;
        for (int c = threadIdx.x; c < hidden; c += k_row_threads) {
            dst[c] = f32_to_bf16_bits((xr[c] - mean) * inv * w[c] + b[c]);
        }
    }
}

__global__ void __launch_bounds__(k_row_threads)
qkv_post_dyn_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                    const float* __restrict__ inv_freq, int cols, int seq_valid, int token_base,
                    int seq_padded, int hidden, int head_dim, int rope_freqs,
                    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int local_t = blockIdx.x;
    const int token = token_base + local_t;
    const bool valid = token < seq_valid;
    float pos_row = 0.0f;
    float pos_col = 0.0f;
    if (valid && token > 0) {
        int row = 0;
        int col = 0;
        vc::patch_position(token - 1, cols, row, col);
        pos_row = static_cast<float>(row + 1);
        pos_col = static_cast<float>(col + 1);
    }
    const float* x = qkv + static_cast<std::size_t>(local_t) * (3 * hidden);
    const int pairs_per_head = head_dim / 2;
    for (int pair = threadIdx.x; pair < hidden / 2; pair += k_row_threads) {
        const int head = pair / pairs_per_head;
        const int j = pair - head * pairs_per_head;
        const int c = head * head_dim + 2 * j;
        const std::size_t dst =
            (static_cast<std::size_t>(head) * seq_padded + token) * head_dim + 2 * j;
        if (!valid) {
            *reinterpret_cast<uint32_t*>(q + dst) = 0u;
            *reinterpret_cast<uint32_t*>(k + dst) = 0u;
            *reinterpret_cast<uint32_t*>(v + dst) = 0u;
            continue;
        }
        const float angle =
            __fmul_rn(j < rope_freqs ? pos_col : pos_row, inv_freq[j % rope_freqs]);
        float sn = 0.0f;
        float cs = 0.0f;
        sincosf(angle, &sn, &cs);
        const float qa = x[c] + bias[c];
        const float qb = x[c + 1] + bias[c + 1];
        const float ka = x[hidden + c] + bias[hidden + c];
        const float kb = x[hidden + c + 1] + bias[hidden + c + 1];
        const float va = x[2 * hidden + c] + bias[2 * hidden + c];
        const float vb = x[2 * hidden + c + 1] + bias[2 * hidden + c + 1];
        *reinterpret_cast<uint32_t*>(q + dst) = rotate_pack_bf16x2(qa, qb, cs, sn);
        *reinterpret_cast<uint32_t*>(k + dst) = rotate_pack_bf16x2(ka, kb, cs, sn);
        *reinterpret_cast<uint32_t*>(v + dst) = pack_bf16x2(va, vb);
    }
}

__global__ void __launch_bounds__(32)
flash_attn_dyn_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                      const uint16_t* __restrict__ v, int seq_valid, int seq_padded, int heads,
                      int head_dim, uint16_t* __restrict__ out) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= seq_padded || h >= heads) return;
    const int hidden = heads * head_dim;
    uint16_t* dst = out + static_cast<std::size_t>(t) * hidden + h * head_dim;
    if (t >= seq_valid) {
        for (int d = lane; d < head_dim; d += 32) dst[d] = 0u;
        return;
    }
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const uint16_t* qr = q + (static_cast<std::size_t>(h) * seq_padded + t) * head_dim;
    const uint16_t* kh = k + static_cast<std::size_t>(h) * seq_padded * head_dim;
    const uint16_t* vh = v + static_cast<std::size_t>(h) * seq_padded * head_dim;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const float q0 = lane < head_dim ? bf16_bits_to_f32(qr[lane]) : 0.0f;
    const float q1 = (lane + 32) < head_dim ? bf16_bits_to_f32(qr[lane + 32]) : 0.0f;
    const float q2 = (lane + 64) < head_dim ? bf16_bits_to_f32(qr[lane + 64]) : 0.0f;
    const float q3 = (lane + 96) < head_dim ? bf16_bits_to_f32(qr[lane + 96]) : 0.0f;

    for (int s = 0; s < seq_valid; ++s) {
        const uint16_t* kr = kh + static_cast<std::size_t>(s) * head_dim;
        const uint16_t* vr = vh + static_cast<std::size_t>(s) * head_dim;
        float dot = 0.0f;
        const float v0 = lane < head_dim ? bf16_bits_to_f32(vr[lane]) : 0.0f;
        const float v1 = (lane + 32) < head_dim ? bf16_bits_to_f32(vr[lane + 32]) : 0.0f;
        const float v2 = (lane + 64) < head_dim ? bf16_bits_to_f32(vr[lane + 64]) : 0.0f;
        const float v3 = (lane + 96) < head_dim ? bf16_bits_to_f32(vr[lane + 96]) : 0.0f;
        if (lane < head_dim) dot += q0 * bf16_bits_to_f32(kr[lane]);
        if (lane + 32 < head_dim) dot += q1 * bf16_bits_to_f32(kr[lane + 32]);
        if (lane + 64 < head_dim) dot += q2 * bf16_bits_to_f32(kr[lane + 64]);
        if (lane + 96 < head_dim) dot += q3 * bf16_bits_to_f32(kr[lane + 96]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float score = dot * scale;
        const float nm = fmaxf(m_max, score);
        const float alpha = expf(m_max - nm);
        const float wt = expf(score - nm);
        l_sum = l_sum * alpha + wt;
        acc0 = acc0 * alpha + wt * v0;
        acc1 = acc1 * alpha + wt * v1;
        acc2 = acc2 * alpha + wt * v2;
        acc3 = acc3 * alpha + wt * v3;
        m_max = nm;
    }
    const float inv_l = 1.0f / l_sum;
    if (lane < head_dim) dst[lane] = f32_to_bf16_bits(acc0 * inv_l);
    if (lane + 32 < head_dim) dst[lane + 32] = f32_to_bf16_bits(acc1 * inv_l);
    if (lane + 64 < head_dim) dst[lane + 64] = f32_to_bf16_bits(acc2 * inv_l);
    if (lane + 96 < head_dim) dst[lane + 96] = f32_to_bf16_bits(acc3 * inv_l);
}

__global__ void __launch_bounds__(k_row_threads)
residual_dyn_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                    const float* __restrict__ gamma, int hidden, float* __restrict__ h) {
    const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * hidden;
    for (int c = threadIdx.x; c < hidden; c += k_row_threads) {
        h[row_off + c] = fmaf(gamma[c], y[row_off + c] + bias[c], h[row_off + c]);
    }
}

__global__ void __launch_bounds__(k_row_threads)
merge_dyn_kernel(const float* __restrict__ h, int tiles, int tile_base, int hidden, int merged,
                 uint16_t* __restrict__ out_bf16) {
    const int local_t = blockIdx.x;
    const int t = tile_base + local_t;
    uint16_t* dst = out_bf16 + static_cast<std::size_t>(local_t) * merged;
    const float* src = h + static_cast<std::size_t>(1 + 4 * t) * hidden;
    for (int c = threadIdx.x; c < merged; c += k_row_threads) {
        dst[c] = (t < tiles) ? f32_to_bf16_bits(src[c]) : 0u;
    }
}

const uint16_t* resolve_weight(const void* w, const float* scales, int rows, int cols,
                               weights::QuantFormat fmt, uint16_t* scratch_bf16, Stream stream) {
    if (fmt == weights::QuantFormat::bf16) return static_cast<const uint16_t*>(w);
    dequant_weights(w, scales, rows, cols, fmt, scratch_bf16, stream);
    return scratch_bf16;
}

void gemm_n_chunked(const uint16_t* x_bf16, const void* w, const float* scales,
                    weights::QuantFormat fmt, uint16_t* w_scratch, void* y, int ldy, bool y_f32, int m,
                    int n_total, int k, const BlasScratch& blas, Stream stream) {
    const std::size_t elem_bytes = fmt == weights::QuantFormat::bf16 ? sizeof(uint16_t) : sizeof(uint8_t);
    const std::size_t y_elem_bytes = y_f32 ? sizeof(float) : sizeof(uint16_t);
    for (int n0 = 0; n0 < n_total; n0 += k_merge_n_chunk) {
        const int cn = std::min(k_merge_n_chunk, n_total - n0);
        const auto* w_ptr = static_cast<const std::byte*>(w) +
                            static_cast<std::size_t>(n0) * k * elem_bytes;
        const float* s_ptr =
            scales ? scales + static_cast<std::size_t>(n0) * (k / k_weight_group) : nullptr;
        const uint16_t* w_bf16 = resolve_weight(w_ptr, s_ptr, cn, k, fmt, w_scratch, stream);
        auto* y_ptr = static_cast<std::byte*>(y) + static_cast<std::size_t>(n0) * y_elem_bytes;
        gemm_bf16(x_bf16, k, w_bf16, k, y_ptr, ldy, y_f32, m, cn, k, blas, stream);
    }
}

}  // namespace

void patchify(const uint8_t* rgb, int height, int width, int rows, int cols, uint16_t* out_bf16,
              int out_rows, Stream stream) {
    SEPPIA_CHECK(height > 0 && width > 0 && rows > 0 && cols > 0 && out_rows >= 4 * rows * cols,
                 "vision::patchify: invalid dimensions");
    SEPPIA_CHECK(rgb != nullptr && out_bf16 != nullptr, "vision::patchify: null pointer");
    patchify_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
        rgb, height, width, cols, 4 * rows * cols, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void embed_assemble(const float* patches_f32, const float* pos_table_f32, const float* cls_f32,
                    int rows, int cols, float* h_f32, int out_rows, Stream stream,
                    const models::inkling2::VisionArch& arch) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && out_rows >= 1 + 4 * rows * cols,
                 "vision::embed_assemble: invalid dimensions");
    SEPPIA_CHECK(patches_f32 != nullptr && pos_table_f32 != nullptr && cls_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::embed_assemble: null pointer");
    if (arch.is_prod()) {
        embed_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
            patches_f32, pos_table_f32, cls_f32, rows, cols, h_f32);
    } else {
        embed_dyn_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
            patches_f32, pos_table_f32, cls_f32, rows, cols, arch.hidden, arch.pos_grid, h_f32);
    }
    CUDA_CHECK(cudaGetLastError());
}

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream, const models::inkling2::VisionArch& arch) {
    SEPPIA_CHECK(rows >= 0, "vision::layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out != nullptr,
                 "vision::layernorm: null pointer");
    if (arch.is_prod()) {
        vc::layernorm_kernel<k_hidden, k_row_threads>
            <<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(x_f32, w_f32, b_f32,
                                                                        k_ln_eps, out, out_fp32);
    } else {
        layernorm_dyn_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
            x_f32, w_f32, b_f32, arch.hidden, k_ln_eps, out, out_fp32);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     weights::QuantFormat fmt, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_weight_group) == 0,
                 "vision::dequant_weights: invalid dimensions");
    SEPPIA_CHECK(fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int8,
                 "vision::dequant_weights: format must be fp8 or int8");
    SEPPIA_CHECK(w_q != nullptr && scales != nullptr && out_bf16 != nullptr,
                 "vision::dequant_weights: null pointer");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::size_t>((total_vecs + k_row_threads - 1) / k_row_threads,
                                                    1024));
    if (fmt == weights::QuantFormat::fp8) {
        vc::dequant_8bit_kernel<true, k_weight_group, k_row_threads><<<blocks, k_row_threads, 0, stream>>>(w_q, scales, rows, cols,
                                                                           out_bf16);
    } else {
        vc::dequant_8bit_kernel<false, k_weight_group, k_row_threads><<<blocks, k_row_threads, 0, stream>>>(w_q, scales, rows, cols,
                                                                            out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* inv_freq_f32, int rows,
              int cols, int token_base, int token_count, int seq_padded, uint16_t* q_bf16,
              uint16_t* k_bf16, uint16_t* v_bf16, Stream stream,
              const models::inkling2::VisionArch& arch) {
    const int seq_valid = 1 + 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && token_base >= 0 && token_count >= 0 &&
                     token_base + token_count <= seq_padded && seq_padded >= seq_valid,
                 "vision::qkv_post: invalid dimensions");
    if (token_count == 0) return;
    SEPPIA_CHECK(qkv_f32 != nullptr && bias_f32 != nullptr && inv_freq_f32 != nullptr &&
                     q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr,
                 "vision::qkv_post: null pointer");
    if (arch.is_prod()) {
        qkv_post_kernel<<<static_cast<unsigned>(token_count), k_row_threads, 0, stream>>>(
            qkv_f32, bias_f32, inv_freq_f32, cols, seq_valid, token_base, seq_padded, q_bf16,
            k_bf16, v_bf16);
    } else {
        qkv_post_dyn_kernel<<<static_cast<unsigned>(token_count), k_row_threads, 0, stream>>>(
            qkv_f32, bias_f32, inv_freq_f32, cols, seq_valid, token_base, seq_padded, arch.hidden,
            arch.head_dim, arch.rope_freqs, q_bf16, k_bf16, v_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void flash_attention(const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                     int seq_valid, int seq_padded, uint16_t* out_bf16, Stream stream,
                     const models::inkling2::VisionArch& arch) {
    SEPPIA_CHECK(seq_valid > 0 && seq_padded >= seq_valid && (seq_padded % 64) == 0,
                 "vision::flash_attention: invalid dimensions");
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr && out_bf16 != nullptr,
                 "vision::flash_attention: null pointer");
    if (arch.is_prod()) {
        const dim3 grid(static_cast<unsigned>(seq_padded / vc::k_fa_br),
                        static_cast<unsigned>(k_heads));
        vc::flash_attention_kernel<InklingFaTraits>
            <<<grid, vc::k_fa_nt, 0, stream>>>(q_bf16, k_bf16, v_bf16, seq_valid, seq_padded,
                                               out_bf16);
    } else {
        SEPPIA_CHECK(arch.heads > 0 && arch.head_dim > 0 && arch.head_dim <= 128,
                     "vision::flash_attention: dynamic head_dim exceeds kernel bounds");
        const dim3 grid(static_cast<unsigned>(seq_padded), static_cast<unsigned>(arch.heads));
        flash_attn_dyn_kernel<<<grid, 32, 0, stream>>>(q_bf16, k_bf16, v_bf16, seq_valid,
                                                       seq_padded, arch.heads, arch.head_dim,
                                                       out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void bias_act(const float* x_f32, const float* bias_f32, int rows, int cols, bool gelu,
              uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0, "vision::bias_act: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_bf16 != nullptr, "vision::bias_act: null pointer");
    bias_act_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, bias_f32, cols, gelu, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_scale_residual(const float* y_f32, const float* bias_f32, const float* gamma_f32,
                         int rows, float* h_f32, Stream stream,
                         const models::inkling2::VisionArch& arch) {
    SEPPIA_CHECK(rows >= 0, "vision::bias_scale_residual: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && gamma_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::bias_scale_residual: null pointer");
    if (arch.is_prod()) {
        residual_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
            y_f32, bias_f32, gamma_f32, h_f32);
    } else {
        residual_dyn_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
            y_f32, bias_f32, gamma_f32, arch.hidden, h_f32);
    }
    CUDA_CHECK(cudaGetLastError());
}

void merge_rows(const float* h_f32, int tiles, int tile_base, int count, uint16_t* out_bf16,
                Stream stream, const models::inkling2::VisionArch& arch) {
    SEPPIA_CHECK(tiles >= 0 && tile_base >= 0 && count >= 0,
                 "vision::merge_rows: invalid dimensions");
    if (count == 0) return;
    SEPPIA_CHECK(h_f32 != nullptr && out_bf16 != nullptr, "vision::merge_rows: null pointer");
    if (arch.is_prod()) {
        merge_kernel<<<static_cast<unsigned>(count), k_row_threads, 0, stream>>>(
            h_f32, tiles, tile_base, out_bf16);
    } else {
        merge_dyn_kernel<<<static_cast<unsigned>(count), k_row_threads, 0, stream>>>(
            h_f32, tiles, tile_base, arch.hidden, arch.merged, out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void attention_block(float* h_f32, int rows, int cols, int seq_padded, weights::QuantFormat fmt,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream,
                     const models::inkling2::VisionArch& arch) {
    const int seq_valid = 1 + 4 * rows * cols;
    const int vh = arch.hidden;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid && (seq_padded % 64) == 0,
                 "vision::attention_block: invalid dimensions");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.wqkv != nullptr && weights.bqkv != nullptr && weights.wo != nullptr &&
                     weights.bo != nullptr && weights.ls_gamma != nullptr &&
                     weights.inv_freq != nullptr && scratch.xb_bf16 != nullptr &&
                     scratch.gemm_f32 != nullptr && scratch.q_bf16 != nullptr &&
                     scratch.k_bf16 != nullptr && scratch.v_bf16 != nullptr,
                 "vision::attention_block: null pointer");

    const uint16_t* wqkv_bf16 =
        resolve_weight(weights.wqkv, weights.wqkv_scale, 3 * vh, vh, fmt, scratch.w_bf16, stream);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * vh;
        layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream, arch);
        gemm_bf16(scratch.xb_bf16, vh, wqkv_bf16, vh, scratch.gemm_f32, 3 * vh, true, c, 3 * vh,
                  vh, blas, stream);
        qkv_post(scratch.gemm_f32, weights.bqkv, weights.inv_freq, rows, cols, t0, c, seq_padded,
                 scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, stream, arch);
    }

    auto* attn_bf16 = reinterpret_cast<uint16_t*>(scratch.gemm_f32);
    flash_attention(scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, seq_valid, seq_padded,
                    attn_bf16, stream, arch);

    const uint16_t* wo_bf16 =
        resolve_weight(weights.wo, weights.wo_scale, vh, vh, fmt, scratch.w_bf16, stream);
    auto* y_f32 = reinterpret_cast<float*>(scratch.q_bf16);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const uint16_t* attn_slice = attn_bf16 + static_cast<std::size_t>(t0) * vh;
        gemm_bf16(attn_slice, vh, wo_bf16, vh, y_f32, vh, true, c, vh, vh, blas, stream);
        bias_scale_residual(y_f32, weights.bo, weights.ls_gamma, c,
                            h_f32 + static_cast<std::size_t>(t0) * vh, stream, arch);
    }
}

void mlp_block(float* h_f32, int seq_padded, weights::QuantFormat fmt, const MlpWeights& weights,
               const MlpScratch& scratch, const BlasScratch& blas, Stream stream,
               const models::inkling2::VisionArch& arch) {
    const int vh = arch.hidden;
    const int vm = arch.mlp_dim;
    SEPPIA_CHECK(seq_padded > 0 && (seq_padded % 64) == 0, "vision::mlp_block: invalid seq_padded");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.fc != nullptr && weights.bfc != nullptr && weights.proj != nullptr &&
                     weights.bproj != nullptr && weights.ls_gamma != nullptr &&
                     scratch.xb_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.act_bf16 != nullptr,
                 "vision::mlp_block: null pointer");

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * vh;
        layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream, arch);
        const uint16_t* fc_bf16 =
            resolve_weight(weights.fc, weights.fc_scale, vm, vh, fmt, scratch.w_bf16, stream);
        gemm_bf16(scratch.xb_bf16, vh, fc_bf16, vh, scratch.gemm_f32, vm, true, c, vm, vh, blas,
                  stream);
        bias_act(scratch.gemm_f32, weights.bfc, c, vm, true, scratch.act_bf16, stream);
        const uint16_t* proj_bf16 =
            resolve_weight(weights.proj, weights.proj_scale, vh, vm, fmt, scratch.w_bf16, stream);
        gemm_bf16(scratch.act_bf16, vm, proj_bf16, vm, scratch.gemm_f32, vh, true, c, vh, vm, blas,
                  stream);
        bias_scale_residual(scratch.gemm_f32, weights.bproj, weights.ls_gamma, c, h_slice, stream,
                            arch);
    }
}

void merge_project(const float* h_f32, int tiles, int tiles_padded, weights::QuantFormat fmt,
                   const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
                   const BlasScratch& blas, Stream stream,
                   const models::inkling2::VisionArch& arch) {
    const int vm = arch.merged;
    const int out_h = arch.llm_hidden;
    SEPPIA_CHECK(tiles > 0 && tiles_padded >= tiles && (tiles_padded % 16) == 0,
                 "vision::merge_project: invalid tile counts");
    SEPPIA_CHECK(h_f32 != nullptr && weights.proj_in != nullptr && weights.proj_out != nullptr &&
                     scratch.in_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.mid_bf16 != nullptr && out_bf16 != nullptr,
                 "vision::merge_project: null pointer");

    for (int t0 = 0; t0 < tiles_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, tiles_padded - t0);
        merge_rows(h_f32, tiles, t0, c, scratch.in_bf16, stream, arch);
        gemm_n_chunked(scratch.in_bf16, weights.proj_in, weights.proj_in_scale, fmt,
                       scratch.w_bf16, scratch.gemm_f32, vm, true, c, vm, vm, blas, stream);
        bias_act(scratch.gemm_f32, nullptr, c, vm, true, scratch.mid_bf16, stream);
        uint16_t* out_slice = out_bf16 + static_cast<std::size_t>(t0) * out_h;
        gemm_n_chunked(scratch.mid_bf16, weights.proj_out, weights.proj_out_scale, fmt,
                       scratch.w_bf16, out_slice, out_h, false, c, out_h, vm, blas, stream);
    }
}

}  // namespace seppia::models::inkling2::kernels
