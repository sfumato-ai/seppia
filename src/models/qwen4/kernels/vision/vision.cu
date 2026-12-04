#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"
#include "models/qwen4/kernels/vision/vision.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::vk {
namespace {

using namespace seppia::kernels;

constexpr int k_row_threads = 288;
constexpr int k_row_warps = k_row_threads / 32;
constexpr int k_vec_threads = 256;
constexpr int k_vec_warps = k_vec_threads / 32;
constexpr int k_fa_nw = 4;
constexpr int k_fa_nt = k_fa_nw * 32;
constexpr int k_fa_br = k_fa_nw * 16;
constexpr int k_fa_bc = 64;
constexpr int k_dch = k_head_dim_pad / 8;
constexpr int k_fa_stride = k_head_dim_pad + 8;
constexpr int k_merge_tile_chunk = k_token_chunk / 4;
constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
constexpr float k_sqrt_2_over_pi = 0.79788456080286535588f;
constexpr float k_gelu_tanh_c = 0.044715f;
constexpr float k_fa_scale_log2 = 0.11785113019775793f * 1.4426950408889634f;
constexpr float k_fp8_max = 448.0f;

struct FaSmem {
    uint16_t k[2][k_fa_bc * k_fa_stride];
    uint16_t v[2][k_fa_bc * k_fa_stride];
};
static_assert(sizeof(FaSmem) <= 49152);
static_assert(k_row_threads * 4 == k_hidden);
static_assert((k_fa_bc * k_dch) % k_fa_nt == 0);
static_assert((k_fa_stride * sizeof(uint16_t)) % 16 == 0);

struct FloatDD {
    float hi;
    float lo;
};

__device__ __forceinline__ FloatDD dd_add(FloatDD a, FloatDD b) {
    const float s = __fadd_rn(a.hi, b.hi);
    const float v = __fsub_rn(s, a.hi);
    const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v));
    const float t = __fadd_rn(__fadd_rn(e, a.lo), b.lo);
    const float hi = __fadd_rn(s, t);
    return {hi, __fsub_rn(t, __fsub_rn(hi, s))};
}

__device__ __forceinline__ FloatDD dd_sum4(float a, float b, float c, float d) {
    return dd_add(dd_add(FloatDD{a, 0.0f}, FloatDD{b, 0.0f}),
                  dd_add(FloatDD{c, 0.0f}, FloatDD{d, 0.0f}));
}

__device__ __forceinline__ FloatDD block_sum_dd(FloatDD v, float2* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        FloatDD other{__shfl_xor_sync(0xFFFFFFFFu, v.hi, o),
                      __shfl_xor_sync(0xFFFFFFFFu, v.lo, o)};
        v = dd_add(v, other);
    }
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = make_float2(v.hi, v.lo);
    __syncthreads();
    FloatDD total{0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < k_row_warps; ++w) {
        const float2 p = smem[w];
        total = dd_add(total, FloatDD{p.x, p.y});
    }
    __syncthreads();
    return total;
}

template <int k_warps>
__device__ __forceinline__ float block_max_f32(float v, float* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.0f;
#pragma unroll
    for (int w = 0; w < k_warps; ++w) m = fmaxf(m, smem[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ void patch_position(int p, int cols, int& row, int& col) {
    const int tile = p >> 2;
    const int in = p & 3;
    row = (tile / cols) * 2 + (in >> 1);
    col = (tile % cols) * 2 + (in & 1);
}

__device__ __forceinline__ float sample_bilinear(const uint8_t* rgb, int height_px, int width_px,
                                                 int dst_h, int dst_w, int y, int x, int c) {
    if (height_px == dst_h && width_px == dst_w) {
        return static_cast<float>(rgb[(static_cast<std::size_t>(y) * width_px + x) * 3 + c]);
    }
    const float sy =
        __fsub_rn(__fdiv_rn(__fmul_rn(static_cast<float>(y) + 0.5f, static_cast<float>(height_px)),
                            static_cast<float>(dst_h)),
                  0.5f);
    const float sx =
        __fsub_rn(__fdiv_rn(__fmul_rn(static_cast<float>(x) + 0.5f, static_cast<float>(width_px)),
                            static_cast<float>(dst_w)),
                  0.5f);
    const float ly = floorf(sy);
    const float lx = floorf(sx);
    const float wy = sy - ly;
    const float wx = sx - lx;
    const int iy = static_cast<int>(ly);
    const int ix = static_cast<int>(lx);
    const int y0 = min(max(iy, 0), height_px - 1);
    const int y1 = min(max(iy + 1, 0), height_px - 1);
    const int x0 = min(max(ix, 0), width_px - 1);
    const int x1 = min(max(ix + 1, 0), width_px - 1);
    const float p00 = static_cast<float>(rgb[(static_cast<std::size_t>(y0) * width_px + x0) * 3 + c]);
    const float p01 = static_cast<float>(rgb[(static_cast<std::size_t>(y0) * width_px + x1) * 3 + c]);
    const float p10 = static_cast<float>(rgb[(static_cast<std::size_t>(y1) * width_px + x0) * 3 + c]);
    const float p11 = static_cast<float>(rgb[(static_cast<std::size_t>(y1) * width_px + x1) * 3 + c]);
    const float top = fmaf(p01 - p00, wx, p00);
    const float bot = fmaf(p11 - p10, wx, p10);
    return fmaf(bot - top, wy, top);
}

__global__ void __launch_bounds__(k_vec_threads)
patchify_kernel(const uint8_t* __restrict__ rgb, int height_px, int width_px, int rows, int cols,
                int patches, uint16_t* __restrict__ out) {
    const int p = static_cast<int>(blockIdx.x);
    uint16_t* dst = out + static_cast<std::size_t>(p) * k_patch_dim;
    if (p >= patches) {
        for (int e = static_cast<int>(threadIdx.x); e < k_patch_dim; e += k_vec_threads) dst[e] = 0;
        return;
    }
    int row = 0;
    int col = 0;
    patch_position(p, cols, row, col);
    const int y0 = row * k_patch;
    const int x0 = col * k_patch;
    const int dst_h = rows * k_tile;
    const int dst_w = cols * k_tile;
    for (int e = static_cast<int>(threadIdx.x); e < k_patch_dim; e += k_vec_threads) {
        const int c = e >> 8;
        const int rem = e & 255;
        const int py = rem >> 4;
        const int px = rem & 15;
        const float v =
            sample_bilinear(rgb, height_px, width_px, dst_h, dst_w, y0 + py, x0 + px, c);
        dst[e] = f32_to_bf16_bits(__fdiv_rn(__fsub_rn(v, 127.5f), 127.5f));
    }
}

__device__ __forceinline__ void axis_taps_align_corners(int index, int size, int& t0, int& t1,
                                                        float& w1) {
    if (size <= 1) {
        t0 = 0;
        t1 = 0;
        w1 = 0.0f;
        return;
    }
    const float src = __fdiv_rn(__fmul_rn(static_cast<float>(index), static_cast<float>(k_pos_grid - 1)),
                                static_cast<float>(size - 1));
    const float low = floorf(src);
    w1 = __fsub_rn(src, low);
    const int l = static_cast<int>(low);
    t0 = min(max(l, 0), k_pos_grid - 1);
    t1 = min(max(l + 1, 0), k_pos_grid - 1);
}

__global__ void __launch_bounds__(k_row_threads)
embed_kernel(const float* __restrict__ patches, const float* __restrict__ patch_bias,
             const float* __restrict__ pos_table, int rows, int cols, float* __restrict__ h) {
    const int p = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const int seq = 4 * rows * cols;
    auto* out = reinterpret_cast<float4*>(h + static_cast<std::size_t>(p) * k_hidden + c);
    if (p >= seq) {
        *out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    int row = 0;
    int col = 0;
    patch_position(p, cols, row, col);
    int r0 = 0;
    int r1 = 0;
    int c0 = 0;
    int c1 = 0;
    float wr = 0.0f;
    float wc = 0.0f;
    axis_taps_align_corners(row, rows * 2, r0, r1, wr);
    axis_taps_align_corners(col, cols * 2, c0, c1, wc);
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
    const float4 pb = *reinterpret_cast<const float4*>(patch_bias + c);
    auto blend = [&](float xa, float bias_v, float pa, float p_b, float pd, float pe) {
        return (xa + bias_v) + (((pa * w00 + p_b * w01) + pd * w10) + pe * w11);
    };
    *out = make_float4(blend(x.x, pb.x, a.x, b.x, d.x, e.x),
                       blend(x.y, pb.y, a.y, b.y, d.y, e.y),
                       blend(x.z, pb.z, a.z, b.z, d.z, e.z),
                       blend(x.w, pb.w, a.w, b.w, d.w, e.w));
}

__global__ void __launch_bounds__(k_row_threads)
layernorm_kernel(const float* x, const float* __restrict__ w, const float* __restrict__ b,
                 void* out, bool out_fp32) {
    __shared__ float2 smem[k_row_warps];
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_hidden + c;
    const float4 v = *reinterpret_cast<const float4*>(x + off);
    const FloatDD sum = block_sum_dd(dd_sum4(v.x, v.y, v.z, v.w), smem);
    const float inv_n = 1.0f / static_cast<float>(k_hidden);
    const float mean_hi = __fmul_rn(sum.hi, inv_n);
    const float mean_lo = __fmul_rn(sum.lo, inv_n);
    const float d0 = __fsub_rn(__fsub_rn(v.x, mean_hi), mean_lo);
    const float d1 = __fsub_rn(__fsub_rn(v.y, mean_hi), mean_lo);
    const float d2 = __fsub_rn(__fsub_rn(v.z, mean_hi), mean_lo);
    const float d3 = __fsub_rn(__fsub_rn(v.w, mean_hi), mean_lo);
    const FloatDD vsum = block_sum_dd(dd_sum4(d0 * d0, d1 * d1, d2 * d2, d3 * d3), smem);
    const float var = __fadd_rn(__fmul_rn(vsum.hi, inv_n), __fmul_rn(vsum.lo, inv_n));
    const float r = rsqrtf(var + k_ln_eps);
    const float4 w4 = *reinterpret_cast<const float4*>(w + c);
    const float4 b4 = *reinterpret_cast<const float4*>(b + c);
    const float y0 = fmaf(d0 * r, w4.x, b4.x);
    const float y1 = fmaf(d1 * r, w4.y, b4.y);
    const float y2 = fmaf(d2 * r, w4.z, b4.z);
    const float y3 = fmaf(d3 * r, w4.w, b4.w);
    if (out_fp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + off) = make_float4(y0, y1, y2, y3);
    } else {
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + off) =
            make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
    }
}

__global__ void __launch_bounds__(k_row_threads)
layernorm_fp8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     const float* __restrict__ b, uint8_t* __restrict__ out_fp8,
                     float* __restrict__ out_scales) {
    __shared__ float2 smem_dd[k_row_warps];
    __shared__ float smem_max[k_row_warps];
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(row) * k_hidden + c;
    const float4 v = *reinterpret_cast<const float4*>(x + off);
    const FloatDD sum = block_sum_dd(dd_sum4(v.x, v.y, v.z, v.w), smem_dd);
    const float inv_n = 1.0f / static_cast<float>(k_hidden);
    const float mean_hi = __fmul_rn(sum.hi, inv_n);
    const float mean_lo = __fmul_rn(sum.lo, inv_n);
    const float d0 = __fsub_rn(__fsub_rn(v.x, mean_hi), mean_lo);
    const float d1 = __fsub_rn(__fsub_rn(v.y, mean_hi), mean_lo);
    const float d2 = __fsub_rn(__fsub_rn(v.z, mean_hi), mean_lo);
    const float d3 = __fsub_rn(__fsub_rn(v.w, mean_hi), mean_lo);
    const FloatDD vsum = block_sum_dd(dd_sum4(d0 * d0, d1 * d1, d2 * d2, d3 * d3), smem_dd);
    const float var = __fadd_rn(__fmul_rn(vsum.hi, inv_n), __fmul_rn(vsum.lo, inv_n));
    const float r = rsqrtf(var + k_ln_eps);
    const float4 w4 = *reinterpret_cast<const float4*>(w + c);
    const float4 b4 = *reinterpret_cast<const float4*>(b + c);
    const float y0 = fmaf(d0 * r, w4.x, b4.x);
    const float y1 = fmaf(d1 * r, w4.y, b4.y);
    const float y2 = fmaf(d2 * r, w4.z, b4.z);
    const float y3 = fmaf(d3 * r, w4.w, b4.w);
    const float local_max = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    const float amax = block_max_f32<k_row_warps>(local_max, smem_max);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    *reinterpret_cast<uint32_t*>(out_fp8 + off) =
        fp8x::f32x4_to_e4m3x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
}

__global__ void __launch_bounds__(k_vec_threads)
quantize_bf16_to_fp8_kernel(const uint16_t* __restrict__ x_bf16, int cols,
                            uint8_t* __restrict__ out_fp8, float* __restrict__ out_scales) {
    __shared__ float smem[k_vec_warps];
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    float local_max = 0.0f;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + base + c);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                           fmaxf(fabsf(p1.x), fabsf(p1.y))));
    }
    const float amax = block_max_f32<k_vec_warps>(local_max, smem);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + base + c);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
            fp8x::f32x4_to_e4m3x4(p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv);
    }
}

template <bool IsFp8>
__global__ void __launch_bounds__(k_vec_threads)
dequant_8bit_kernel(const void* __restrict__ w_q, const float* __restrict__ scales, int rows,
                    int cols, uint16_t* __restrict__ out_bf16) {
    const int vecs_per_group = k_weight_group >> 4;
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float s = scales[idx / static_cast<std::size_t>(vecs_per_group)];
        const uint4 raw = src[idx];
        float f[16];
        if constexpr (IsFp8) {
            fp8x::unpack_e4m3x16(raw, f);
        } else {
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t u = words[w];
                f[w * 4 + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
                f[w * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
                f[w * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
                f[w * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
            }
        }
        uint4 o0;
        o0.x = pack_bf16x2(f[0] * s, f[1] * s);
        o0.y = pack_bf16x2(f[2] * s, f[3] * s);
        o0.z = pack_bf16x2(f[4] * s, f[5] * s);
        o0.w = pack_bf16x2(f[6] * s, f[7] * s);
        uint4 o1;
        o1.x = pack_bf16x2(f[8] * s, f[9] * s);
        o1.y = pack_bf16x2(f[10] * s, f[11] * s);
        o1.z = pack_bf16x2(f[12] * s, f[13] * s);
        o1.w = pack_bf16x2(f[14] * s, f[15] * s);
        dst[idx * 2 + 0] = o0;
        dst[idx * 2 + 1] = o1;
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_int4_to_bf16_kernel(const void* __restrict__ w_q4, const float* __restrict__ group_scales,
                            int rows, int cols, uint16_t* __restrict__ out_bf16) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 5);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q4);
    const auto* sm_ptr = reinterpret_cast<const __half2*>(group_scales);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float2 sm = __half22float2(sm_ptr[idx]);
        const float s = sm.x;
        const float m = sm.y;
        const uint4 raw = src[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            uint4 o;
            o.x = pack_bf16x2(fmaf(static_cast<float>(u & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 4) & 0xFu), s, m));
            o.y = pack_bf16x2(fmaf(static_cast<float>((u >> 8) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 12) & 0xFu), s, m));
            o.z = pack_bf16x2(fmaf(static_cast<float>((u >> 16) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 20) & 0xFu), s, m));
            o.w = pack_bf16x2(fmaf(static_cast<float>((u >> 24) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 28) & 0xFu), s, m));
            dst[idx * 4 + w] = o;
        }
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_int4_to_fp8_kernel(const void* __restrict__ w_q4, const float* __restrict__ group_scales,
                           const float* __restrict__ inv_row_scales, int rows, int cols,
                           uint8_t* __restrict__ out_fp8) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 5);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q4);
    const auto* sm_ptr = reinterpret_cast<const __half2*>(group_scales);
    auto* dst = reinterpret_cast<uint4*>(out_fp8);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const std::size_t row = idx / vecs_per_row;
        const float irs = inv_row_scales[row];
        const float2 sm = __half22float2(sm_ptr[idx]);
        const float s = sm.x * irs;
        const float m = sm.y * irs;
        const uint4 raw = src[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t packed[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            packed[w * 2 + 0] = fp8x::f32x4_to_e4m3x4(
                fmaf(static_cast<float>(u & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 4) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 8) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 12) & 0xFu), s, m));
            packed[w * 2 + 1] = fp8x::f32x4_to_e4m3x4(
                fmaf(static_cast<float>((u >> 16) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 20) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 24) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 28) & 0xFu), s, m));
        }
        dst[idx * 2 + 0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        dst[idx * 2 + 1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

__global__ void __launch_bounds__(k_row_threads)
qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                const float* __restrict__ inv_freq, int cols, int seq_valid, int token_base,
                int seq_padded, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                uint16_t* __restrict__ v) {
    const int local_t = static_cast<int>(blockIdx.x);
    const int token = token_base + local_t;
    const bool valid = token < seq_valid;
    float pos_row = 0.0f;
    float pos_col = 0.0f;
    if (valid) {
        int row = 0;
        int col = 0;
        patch_position(token, cols, row, col);
        pos_row = static_cast<float>(row);
        pos_col = static_cast<float>(col);
    }
    const float xs = x_scale ? x_scale[local_t] : 1.0f;
    const float* x = qkv + static_cast<std::size_t>(local_t) * (3 * k_hidden);
    const int half_d = k_head_dim / 2;

    for (int pair = static_cast<int>(threadIdx.x); pair < k_hidden / 2; pair += k_row_threads) {
        const int head = pair / half_d;
        const int j = pair - head * half_d;
        const int c0 = head * k_head_dim + j;
        const int c1 = c0 + half_d;
        const std::size_t dst0 =
            (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim_pad + j;
        const std::size_t dst1 = dst0 + half_d;
        if (!valid) {
            q[dst0] = 0;
            q[dst1] = 0;
            k[dst0] = 0;
            k[dst1] = 0;
            v[dst0] = 0;
            v[dst1] = 0;
            continue;
        }
        // Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
        constexpr float k_inv_two_pi = 0.15915494309189533577f;
        constexpr float k_two_pi_hi = 6.28318500518798828125f;
        constexpr float k_two_pi_lo = 3.019915982909033e-7f;
        const float angle = __fmul_rn(j < k_rope_freqs ? pos_row : pos_col,
                                      inv_freq[j < k_rope_freqs ? j : (j - k_rope_freqs)]);
        const float turns = rintf(angle * k_inv_two_pi);
        const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
        float sn = 0.0f;
        float cs = 0.0f;
        __sincosf(rem, &sn, &cs);

        const float sq0 = w_scale ? (xs * w_scale[c0]) : 1.0f;
        const float sq1 = w_scale ? (xs * w_scale[c1]) : 1.0f;
        const float sk0 = w_scale ? (xs * w_scale[k_hidden + c0]) : 1.0f;
        const float sk1 = w_scale ? (xs * w_scale[k_hidden + c1]) : 1.0f;
        const float sv0 = w_scale ? (xs * w_scale[2 * k_hidden + c0]) : 1.0f;
        const float sv1 = w_scale ? (xs * w_scale[2 * k_hidden + c1]) : 1.0f;

        const float qa = fmaf(x[c0], sq0, bias[c0]);
        const float qb = fmaf(x[c1], sq1, bias[c1]);
        const float ka = fmaf(x[k_hidden + c0], sk0, bias[k_hidden + c0]);
        const float kb = fmaf(x[k_hidden + c1], sk1, bias[k_hidden + c1]);
        const float va = fmaf(x[2 * k_hidden + c0], sv0, bias[2 * k_hidden + c0]);
        const float vb = fmaf(x[2 * k_hidden + c1], sv1, bias[2 * k_hidden + c1]);

        q[dst0] = f32_to_bf16_bits(fmaf(qa, cs, -qb * sn));
        q[dst1] = f32_to_bf16_bits(fmaf(qa, sn, qb * cs));
        k[dst0] = f32_to_bf16_bits(fmaf(ka, cs, -kb * sn));
        k[dst1] = f32_to_bf16_bits(fmaf(ka, sn, kb * cs));
        v[dst0] = f32_to_bf16_bits(va);
        v[dst1] = f32_to_bf16_bits(vb);
    }

    const int pad_elems = k_heads * (k_head_dim_pad - k_head_dim);
    if (static_cast<int>(threadIdx.x) < pad_elems) {
        const int head = static_cast<int>(threadIdx.x) >> 3;
        const int col_pad = k_head_dim + (static_cast<int>(threadIdx.x) & 7);
        const std::size_t dst =
            (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim_pad + col_pad;
        q[dst] = 0;
        k[dst] = 0;
        v[dst] = 0;
    }
}

__device__ __forceinline__ int fa_smem_off(int row, int ch) {
    // 88 BF16 row stride (44 banks = 12 mod 32) keeps 8-row ldmatrix loads conflict-free.
    return row * k_fa_stride + (ch << 3);
}

__device__ __forceinline__ void issue_tile(uint16_t* dst, const uint16_t* src_head, int seq_valid,
                                           int j0, int tid) {
#pragma unroll
    for (int u = 0; u < (k_fa_bc * k_dch) / k_fa_nt; ++u) {
        const int id = tid + u * k_fa_nt;
        const int row = id / k_dch;
        const int ch = id - row * k_dch;
        const int j = j0 + row;
        const int bytes = (j < seq_valid) ? 16 : 0;
        const uint16_t* src =
            src_head + static_cast<std::size_t>(min(j, seq_valid - 1)) * k_head_dim_pad + ch * 8;
        cp_async16(dst + fa_smem_off(row, ch), src, bytes);
    }
}

__global__ void __launch_bounds__(k_fa_nt, 2)
flash_attention_kernel(const uint16_t* __restrict__ q_all, const uint16_t* __restrict__ k_all,
                       const uint16_t* __restrict__ v_all, int seq_valid, int seq_padded,
                       uint16_t* __restrict__ out) {
    __shared__ FaSmem s;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * k_fa_br;

    const std::size_t head_off = static_cast<std::size_t>(head) * seq_padded * k_head_dim_pad;
    const uint16_t* q_head = q_all + head_off;
    const uint16_t* k_head = k_all + head_off;
    const uint16_t* v_head = v_all + head_off;

    issue_tile(s.k[0], q_head, seq_valid, q0, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[k_dch / 2][4];
    const int q_r = warp * 16 + (lane & 15);
#pragma unroll
    for (int kk = 0; kk < k_dch / 2; ++kk) {
        ldmatrix_x4(qf[kk], &s.k[0][fa_smem_off(q_r, kk * 2 + (lane >> 4))]);
    }
    __syncthreads();

    constexpr int k_o_tiles = k_head_dim / 8;
    float o[k_o_tiles][4];
#pragma unroll
    for (int di = 0; di < k_o_tiles; ++di) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;
    float row_m[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    const int ntiles = (seq_valid + k_fa_bc - 1) / k_fa_bc;
    issue_tile(s.k[0], k_head, seq_valid, 0, tid);
    issue_tile(s.v[0], v_head, seq_valid, 0, tid);
    cp_async_commit();

    const int t4 = lane & 3;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile & 1;
        const int next = stage ^ 1;
        if (tile + 1 < ntiles) {
            const int j_next = (tile + 1) * k_fa_bc;
            issue_tile(s.k[next], k_head, seq_valid, j_next, tid);
            issue_tile(s.v[next], v_head, seq_valid, j_next, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float sc[k_fa_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_fa_bc / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;

#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
#pragma unroll
            for (int np = 0; np < k_fa_bc / 16; ++np) {
                uint32_t kb[4];
                // Maps lanes 0..31 to two 8x16 K tiles matching mma.m16n8k16.row.col B operand layout.
                ldmatrix_x4(kb, &s.k[stage][fa_smem_off(
                                    np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                    kk * 2 + ((lane >> 3) & 1))]);
                mma_m16n8k16_bf16(sc[2 * np], qf[kk], kb[0], kb[1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qf[kk], kb[2], kb[3]);
            }
        }

        const int j0 = tile * k_fa_bc;
        const bool partial = (j0 + k_fa_bc > seq_valid);
        float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < k_fa_bc / 8; ++nt) {
            sc[nt][0] *= k_fa_scale_log2;
            sc[nt][1] *= k_fa_scale_log2;
            sc[nt][2] *= k_fa_scale_log2;
            sc[nt][3] *= k_fa_scale_log2;
            if (partial) {
                const int col0 = j0 + nt * 8 + t4 * 2;
                if (col0 >= seq_valid) {
                    sc[nt][0] = -INFINITY;
                    sc[nt][2] = -INFINITY;
                }
                if (col0 + 1 >= seq_valid) {
                    sc[nt][1] = -INFINITY;
                    sc[nt][3] = -INFINITY;
                }
            }
            m_tile[0] = fmaxf(m_tile[0], fmaxf(sc[nt][0], sc[nt][1]));
            m_tile[1] = fmaxf(m_tile[1], fmaxf(sc[nt][2], sc[nt][3]));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 2));
        }

        const float m_new0 = tile == 0 ? m_tile[0] : fmaxf(row_m[0], m_tile[0]);
        const float m_new1 = tile == 0 ? m_tile[1] : fmaxf(row_m[1], m_tile[1]);
        if (tile > 0) {
            const float a0 = exp2f(row_m[0] - m_new0);
            const float a1 = exp2f(row_m[1] - m_new1);
            row_l[0] *= a0;
            row_l[1] *= a1;
#pragma unroll
            for (int di = 0; di < k_o_tiles; ++di) {
                o[di][0] *= a0;
                o[di][1] *= a0;
                o[di][2] *= a1;
                o[di][3] *= a1;
            }
        }
        row_m[0] = m_new0;
        row_m[1] = m_new1;

        uint32_t pa[k_fa_bc / 16][4];
        float l_tile[2] = {0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
            const float p00 = exp2f(sc[2 * kk][0] - m_new0);
            const float p01 = exp2f(sc[2 * kk][1] - m_new0);
            const float p02 = exp2f(sc[2 * kk][2] - m_new1);
            const float p03 = exp2f(sc[2 * kk][3] - m_new1);
            const float p10 = exp2f(sc[2 * kk + 1][0] - m_new0);
            const float p11 = exp2f(sc[2 * kk + 1][1] - m_new0);
            const float p12 = exp2f(sc[2 * kk + 1][2] - m_new1);
            const float p13 = exp2f(sc[2 * kk + 1][3] - m_new1);
            l_tile[0] += (p00 + p01) + (p10 + p11);
            l_tile[1] += (p02 + p03) + (p12 + p13);
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 1);
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 2);
            row_l[r] += l_tile[r];
        }

#pragma unroll
        for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_dch / 2; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, &s.v[stage][fa_smem_off(kk * 16 + (lane & 15), dp * 2 + (lane >> 4))]);
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                if (2 * dp + 1 < k_o_tiles) {
                    mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / row_l[0];
    const float inv1 = 1.0f / row_l[1];
    const int gr0 = q0 + warp * 16 + (lane >> 2);
    const int gr1 = gr0 + 8;
    const int h_col = head * k_head_dim + t4 * 2;
#pragma unroll
    for (int di = 0; di < k_o_tiles; ++di) {
        const int col = h_col + di * 8;
        if (gr0 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr0) * k_hidden + col) =
                gr0 < seq_valid ? pack_bf16x2(o[di][0] * inv0, o[di][1] * inv0) : 0u;
        }
        if (gr1 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr1) * k_hidden + col) =
                gr1 < seq_valid ? pack_bf16x2(o[di][2] * inv1, o[di][3] * inv1) : 0u;
        }
    }
}

__device__ __forceinline__ float apply_act(float v, ActKind act) {
    if (act == ActKind::gelu_tanh) {
        const float u = k_sqrt_2_over_pi * fmaf(k_gelu_tanh_c, v * v * v, v);
        return 0.5f * v * (1.0f + tanhf(u));
    }
    if (act == ActKind::gelu_exact) {
        return 0.5f * v * (1.0f + erff(v * k_inv_sqrt2));
    }
    return v;
}

__global__ void __launch_bounds__(k_vec_threads)
bias_act_bf16_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                     const float* __restrict__ x_scale, const float* __restrict__ w_scale, int cols,
                     int valid_cols, ActKind act, uint16_t* __restrict__ out_bf16) {
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const float xs = x_scale ? x_scale[row] : 1.0f;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        if (c >= valid_cols) {
            *reinterpret_cast<uint2*>(out_bf16 + base + c) = make_uint2(0u, 0u);
            continue;
        }
        float4 v = *reinterpret_cast<const float4*>(x + base + c);
        if (w_scale != nullptr) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
            v.x *= xs * ws.x;
            v.y *= xs * ws.y;
            v.z *= xs * ws.z;
            v.w *= xs * ws.w;
        }
        if (bias != nullptr) {
            const float4 b = *reinterpret_cast<const float4*>(bias + c);
            v.x += b.x;
            v.y += b.y;
            v.z += b.z;
            v.w += b.w;
        }
        const float y0 = c + 0 < valid_cols ? apply_act(v.x, act) : 0.0f;
        const float y1 = c + 1 < valid_cols ? apply_act(v.y, act) : 0.0f;
        const float y2 = c + 2 < valid_cols ? apply_act(v.z, act) : 0.0f;
        const float y3 = c + 3 < valid_cols ? apply_act(v.w, act) : 0.0f;
        *reinterpret_cast<uint2*>(out_bf16 + base + c) =
            make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
bias_act_fp8_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                    const float* x_scale, const float* __restrict__ w_scale, int cols,
                    int valid_cols, ActKind act, uint8_t* __restrict__ out_fp8,
                    float* out_scales) {
    __shared__ float smem[k_vec_warps];
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const float xs = x_scale ? x_scale[row] : 1.0f;
    float local_max = 0.0f;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        if (c >= valid_cols) continue;
        float4 v = *reinterpret_cast<const float4*>(x + base + c);
        if (w_scale != nullptr) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
            v.x *= xs * ws.x;
            v.y *= xs * ws.y;
            v.z *= xs * ws.z;
            v.w *= xs * ws.w;
        }
        if (bias != nullptr) {
            const float4 b = *reinterpret_cast<const float4*>(bias + c);
            v.x += b.x;
            v.y += b.y;
            v.z += b.z;
            v.w += b.w;
        }
        const float y0 = c + 0 < valid_cols ? apply_act(v.x, act) : 0.0f;
        const float y1 = c + 1 < valid_cols ? apply_act(v.y, act) : 0.0f;
        const float y2 = c + 2 < valid_cols ? apply_act(v.z, act) : 0.0f;
        const float y3 = c + 3 < valid_cols ? apply_act(v.w, act) : 0.0f;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(y0), fabsf(y1)),
                                           fmaxf(fabsf(y2), fabsf(y3))));
    }
    const float amax = block_max_f32<k_vec_warps>(local_max, smem);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        if (c >= valid_cols) {
            *reinterpret_cast<uint32_t*>(out_fp8 + base + c) = 0u;
            continue;
        }
        float4 v = *reinterpret_cast<const float4*>(x + base + c);
        if (w_scale != nullptr) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
            v.x *= xs * ws.x;
            v.y *= xs * ws.y;
            v.z *= xs * ws.z;
            v.w *= xs * ws.w;
        }
        if (bias != nullptr) {
            const float4 b = *reinterpret_cast<const float4*>(bias + c);
            v.x += b.x;
            v.y += b.y;
            v.z += b.z;
            v.w += b.w;
        }
        const float y0 = c + 0 < valid_cols ? apply_act(v.x, act) : 0.0f;
        const float y1 = c + 1 < valid_cols ? apply_act(v.y, act) : 0.0f;
        const float y2 = c + 2 < valid_cols ? apply_act(v.z, act) : 0.0f;
        const float y3 = c + 3 < valid_cols ? apply_act(v.w, act) : 0.0f;
        *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
            fp8x::f32x4_to_e4m3x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
    }
}

__global__ void __launch_bounds__(k_row_threads)
residual_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                float* __restrict__ h) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(row) * k_hidden + c;
    float4 v = *reinterpret_cast<const float4*>(y + off);
    if (w_scale != nullptr) {
        const float xs = x_scale[row];
        const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
        v.x *= xs * ws.x;
        v.y *= xs * ws.y;
        v.z *= xs * ws.z;
        v.w *= xs * ws.w;
    }
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    auto* out = reinterpret_cast<float4*>(h + off);
    const float4 r = *out;
    *out = make_float4(r.x + v.x + b.x, r.y + v.y + b.y, r.z + v.z + b.z, r.w + v.w + b.w);
}

bool use_w4a8(gpu::VisionFormat fmt, const BlasScratch& blas, const float* inv_row_scale) noexcept {
    return fmt == gpu::VisionFormat::int4 && blas.has_fp8 && inv_row_scale != nullptr;
}

const uint16_t* resolve_weight_bf16(const void* w, const float* scales, int rows, int cols,
                                    gpu::VisionFormat fmt, uint16_t* scratch_bf16, Stream stream) {
    if (fmt == gpu::VisionFormat::bf16) return static_cast<const uint16_t*>(w);
    dequant_weights(w, scales, rows, cols, fmt, scratch_bf16, stream);
    return scratch_bf16;
}

void gemm_n_chunked(const uint16_t* x_bf16, const uint8_t* x_fp8, const void* w,
                    const float* group_scales, const float* inv_row_scales, gpu::VisionFormat fmt,
                    uint16_t* w_scratch, float* y_f32, int ldy, int m, int n_total, int k,
                    const BlasScratch& blas, Stream stream) {
    const bool w4a8 = use_w4a8(fmt, blas, inv_row_scales) && x_fp8 != nullptr;
    const std::size_t row_bytes =
        fmt == gpu::VisionFormat::bf16
            ? static_cast<std::size_t>(k) * sizeof(uint16_t)
            : (fmt == gpu::VisionFormat::int4 ? static_cast<std::size_t>(k / 2)
                                              : static_cast<std::size_t>(k));
    const int grp = fmt == gpu::VisionFormat::int4 ? k_int4_group : k_weight_group;

    for (int n0 = 0; n0 < n_total; n0 += k_merge_n_chunk) {
        const int cn = std::min(k_merge_n_chunk, n_total - n0);
        const auto* w_ptr = static_cast<const std::byte*>(w) + static_cast<std::size_t>(n0) * row_bytes;
        const float* s_ptr =
            group_scales ? group_scales + static_cast<std::size_t>(n0) * (k / grp) : nullptr;
        float* y_ptr = y_f32 + n0;
        if (w4a8) {
            auto* w_fp8 = reinterpret_cast<uint8_t*>(w_scratch);
            dequant_int4_to_fp8(w_ptr, s_ptr, inv_row_scales + n0, cn, k, w_fp8, stream);
            const bool ok = kernels::blas::fp8_gemm(
                x_fp8, k, w_fp8, k, y_ptr, ldy, true, m, cn, k, false, blas.workspace,
                blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen4::vk::gemm_n_chunked: fp8_gemm failed");
        } else {
            const uint16_t* w_bf16 =
                resolve_weight_bf16(w_ptr, s_ptr, cn, k, fmt, w_scratch, stream);
            gemm_bf16(x_bf16, k, w_bf16, k, y_ptr, ldy, true, m, cn, k, blas, stream);
        }
    }
}

}  // namespace

void patchify(const uint8_t* rgb, int height_px, int width_px, int rows, int cols,
              uint16_t* out_bf16, int out_rows, Stream stream) {
    SEPPIA_CHECK(height_px > 0 && width_px > 0 && rows > 0 && cols > 0 &&
                     out_rows >= 4 * rows * cols,
                 "qwen4::vk::patchify: invalid dimensions");
    SEPPIA_CHECK(rgb != nullptr && out_bf16 != nullptr, "qwen4::vk::patchify: null pointer");
    patchify_kernel<<<static_cast<unsigned>(out_rows), k_vec_threads, 0, stream>>>(
        rgb, height_px, width_px, rows, cols, 4 * rows * cols, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void embed_assemble(const float* patches_f32, const float* patch_bias_f32,
                    const float* pos_table_f32, int rows, int cols, float* h_f32, int out_rows,
                    Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && out_rows >= 4 * rows * cols,
                 "qwen4::vk::embed_assemble: invalid dimensions");
    SEPPIA_CHECK(patches_f32 != nullptr && patch_bias_f32 != nullptr && pos_table_f32 != nullptr &&
                     h_f32 != nullptr,
                 "qwen4::vk::embed_assemble: null pointer");
    embed_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
        patches_f32, patch_bias_f32, pos_table_f32, rows, cols, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen4::vk::layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out != nullptr,
                 "qwen4::vk::layernorm: null pointer");
    layernorm_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, out, out_fp32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm_fp8(const float* x_f32, const float* w_f32, const float* b_f32, int rows,
                   uint8_t* out_fp8, float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen4::vk::layernorm_fp8: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out_fp8 != nullptr &&
                     out_scales != nullptr,
                 "qwen4::vk::layernorm_fp8: null pointer");
    layernorm_fp8_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                          float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0,
                 "qwen4::vk::quantize_bf16_to_fp8: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_fp8 != nullptr && out_scales != nullptr,
                 "qwen4::vk::quantize_bf16_to_fp8: null pointer");
    quantize_bf16_to_fp8_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_bf16, cols, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     gpu::VisionFormat fmt, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "qwen4::vk::dequant_weights: invalid dimensions");
    SEPPIA_CHECK(w_q != nullptr && scales != nullptr && out_bf16 != nullptr,
                 "qwen4::vk::dequant_weights: null pointer");
    if (fmt == gpu::VisionFormat::int4) {
        SEPPIA_CHECK((cols % k_int4_group) == 0,
                     "qwen4::vk::dequant_weights: cols not multiple of int4 group");
        const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 5);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
        dequant_int4_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(fmt == gpu::VisionFormat::fp8 || fmt == gpu::VisionFormat::int8,
                 "qwen4::vk::dequant_weights: unsupported format");
    SEPPIA_CHECK((cols % k_weight_group) == 0,
                 "qwen4::vk::dequant_weights: cols not multiple of group");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
    if (fmt == gpu::VisionFormat::fp8) {
        dequant_8bit_kernel<true><<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
    } else {
        dequant_8bit_kernel<false><<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_int4_to_fp8(const void* w_q4, const float* group_scales, const float* inv_row_scales,
                         int rows, int cols, uint8_t* out_fp8, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_int4_group) == 0,
                 "qwen4::vk::dequant_int4_to_fp8: invalid dimensions");
    SEPPIA_CHECK(w_q4 != nullptr && group_scales != nullptr && inv_row_scales != nullptr &&
                     out_fp8 != nullptr,
                 "qwen4::vk::dequant_int4_to_fp8: null pointer");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 5);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
    dequant_int4_to_fp8_kernel<<<grid, k_vec_threads, 0, stream>>>(
        w_q4, group_scales, inv_row_scales, rows, cols, out_fp8);
    CUDA_CHECK(cudaGetLastError());
}

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* x_scale,
              const float* w_scale, const float* inv_freq_f32, int rows, int cols, int token_base,
              int token_count, int seq_padded, uint16_t* q_bf16, uint16_t* k_bf16,
              uint16_t* v_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && token_base >= 0 && token_count >= 0 &&
                     token_base + token_count <= seq_padded,
                 "qwen4::vk::qkv_post: invalid dimensions");
    if (token_count == 0) return;
    SEPPIA_CHECK(qkv_f32 != nullptr && bias_f32 != nullptr && inv_freq_f32 != nullptr &&
                     q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr,
                 "qwen4::vk::qkv_post: null pointer");
    qkv_post_kernel<<<static_cast<unsigned>(token_count), k_row_threads, 0, stream>>>(
        qkv_f32, bias_f32, x_scale, w_scale, inv_freq_f32, cols, 4 * rows * cols, token_base,
        seq_padded, q_bf16, k_bf16, v_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void flash_attention(const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                     int seq_valid, int seq_padded, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(seq_valid > 0 && seq_padded >= seq_valid && (seq_padded % k_fa_br) == 0,
                 "qwen4::vk::flash_attention: invalid dimensions");
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr && out_bf16 != nullptr,
                 "qwen4::vk::flash_attention: null pointer");
    const dim3 grid(static_cast<unsigned>(seq_padded / k_fa_br), static_cast<unsigned>(k_heads));
    flash_attention_kernel<<<grid, k_fa_nt, 0, stream>>>(
        q_bf16, k_bf16, v_bf16, seq_valid, seq_padded, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_act(const float* x_f32, const float* bias_f32, const float* x_scale, const float* w_scale,
              int rows, int cols, int valid_cols, ActKind act, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0 && valid_cols >= 0 && valid_cols <= cols,
                 "qwen4::vk::bias_act: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_bf16 != nullptr, "qwen4::vk::bias_act: null pointer");
    bias_act_bf16_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_f32, bias_f32, x_scale, w_scale, cols, valid_cols, act, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_act_fp8(const float* x_f32, const float* bias_f32, const float* x_scale,
                  const float* w_scale, int rows, int cols, int valid_cols, ActKind act,
                  uint8_t* out_fp8, float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0 && valid_cols >= 0 && valid_cols <= cols,
                 "qwen4::vk::bias_act_fp8: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_fp8 != nullptr && out_scales != nullptr,
                 "qwen4::vk::bias_act_fp8: null pointer");
    bias_act_fp8_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_f32, bias_f32, x_scale, w_scale, cols, valid_cols, act, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual(const float* y_f32, const float* bias_f32, const float* x_scale,
                   const float* w_scale, int rows, float* h_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen4::vk::bias_residual: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && h_f32 != nullptr,
                 "qwen4::vk::bias_residual: null pointer");
    residual_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, x_scale, w_scale, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream) {
    kernels::blas::bf16_gemm(x_bf16, ldx, w_bf16, ldw, y, ldy, y_f32, m, n, k, blas.workspace,
                             blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
}

void attention_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream) {
    const int seq_valid = 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid && (seq_padded % k_fa_br) == 0,
                 "qwen4::vk::attention_block: invalid dimensions");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.wqkv != nullptr && weights.bqkv != nullptr && weights.wo != nullptr &&
                     weights.bo != nullptr && weights.inv_freq != nullptr &&
                     scratch.xb_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.q_bf16 != nullptr && scratch.k_bf16 != nullptr &&
                     scratch.v_bf16 != nullptr,
                 "qwen4::vk::attention_block: null pointer");

    const bool w4a8_qkv = use_w4a8(fmt, blas, weights.wqkv_inv_row_scale) &&
                          scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const uint16_t* wqkv_bf16 = nullptr;
    uint8_t* wqkv_fp8 = nullptr;
    if (w4a8_qkv) {
        wqkv_fp8 = reinterpret_cast<uint8_t*>(scratch.w_bf16);
        dequant_int4_to_fp8(weights.wqkv, weights.wqkv_scale, weights.wqkv_inv_row_scale,
                            3 * k_hidden, k_hidden, wqkv_fp8, stream);
    } else {
        wqkv_bf16 = resolve_weight_bf16(weights.wqkv, weights.wqkv_scale, 3 * k_hidden, k_hidden,
                                        fmt, scratch.w_bf16, stream);
    }

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (w4a8_qkv) {
            layernorm_fp8(h_slice, weights.ln_w, weights.ln_b, c, scratch.x_fp8, scratch.x_scale,
                          stream);
            const bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, wqkv_fp8, k_hidden, scratch.gemm_f32, 3 * k_hidden, true,
                c, 3 * k_hidden, k_hidden, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen4::vk::attention_block: qkv fp8_gemm failed");
            qkv_post(scratch.gemm_f32, weights.bqkv, scratch.x_scale, weights.wqkv_row_scale,
                     weights.inv_freq, rows, cols, t0, c, seq_padded, scratch.q_bf16,
                     scratch.k_bf16, scratch.v_bf16, stream);
        } else {
            layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
            gemm_bf16(scratch.xb_bf16, k_hidden, wqkv_bf16, k_hidden, scratch.gemm_f32,
                      3 * k_hidden, true, c, 3 * k_hidden, k_hidden, blas, stream);
            qkv_post(scratch.gemm_f32, weights.bqkv, nullptr, nullptr, weights.inv_freq, rows, cols,
                     t0, c, seq_padded, scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, stream);
        }
    }

    auto* attn_bf16 = reinterpret_cast<uint16_t*>(scratch.gemm_f32);
    flash_attention(scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, seq_valid, seq_padded,
                    attn_bf16, stream);

    const bool w4a8_o = use_w4a8(fmt, blas, weights.wo_inv_row_scale) &&
                        scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const uint16_t* wo_bf16 = nullptr;
    uint8_t* wo_fp8 = nullptr;
    if (w4a8_o) {
        wo_fp8 = reinterpret_cast<uint8_t*>(scratch.w_bf16);
        dequant_int4_to_fp8(weights.wo, weights.wo_scale, weights.wo_inv_row_scale, k_hidden,
                            k_hidden, wo_fp8, stream);
    } else {
        wo_bf16 = resolve_weight_bf16(weights.wo, weights.wo_scale, k_hidden, k_hidden, fmt,
                                      scratch.w_bf16, stream);
    }

    auto* y_f32 = reinterpret_cast<float*>(scratch.q_bf16);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const uint16_t* attn_slice = attn_bf16 + static_cast<std::size_t>(t0) * k_hidden;
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (w4a8_o) {
            quantize_bf16_to_fp8(attn_slice, c, k_hidden, scratch.x_fp8, scratch.x_scale, stream);
            const bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, wo_fp8, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                k_hidden, false, blas.workspace, blas.workspace_bytes, stream, blas.gemm_path,
                blas.sms);
            SEPPIA_CHECK(ok, "qwen4::vk::attention_block: out fp8_gemm failed");
            bias_residual(y_f32, weights.bo, scratch.x_scale, weights.wo_row_scale, c, h_slice,
                          stream);
        } else {
            gemm_bf16(attn_slice, k_hidden, wo_bf16, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                      k_hidden, blas, stream);
            bias_residual(y_f32, weights.bo, nullptr, nullptr, c, h_slice, stream);
        }
    }
}

void mlp_block(float* h_f32, int seq_padded, gpu::VisionFormat fmt, const MlpWeights& weights,
               const MlpScratch& scratch, const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(seq_padded > 0 && (seq_padded % k_fa_br) == 0,
                 "qwen4::vk::mlp_block: invalid seq_padded");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.fc != nullptr && weights.bfc != nullptr && weights.proj != nullptr &&
                     weights.bproj != nullptr && scratch.xb_bf16 != nullptr &&
                     scratch.gemm_f32 != nullptr && scratch.act_bf16 != nullptr,
                 "qwen4::vk::mlp_block: null pointer");

    const bool w4a8 = use_w4a8(fmt, blas, weights.fc_inv_row_scale) &&
                      use_w4a8(fmt, blas, weights.proj_inv_row_scale) &&
                      scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (w4a8) {
            auto* w_fp8 = reinterpret_cast<uint8_t*>(scratch.w_bf16);
            layernorm_fp8(h_slice, weights.ln_w, weights.ln_b, c, scratch.x_fp8, scratch.x_scale,
                          stream);
            dequant_int4_to_fp8(weights.fc, weights.fc_scale, weights.fc_inv_row_scale,
                                k_mlp_dim_pad, k_hidden, w_fp8, stream);
            bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, w_fp8, k_hidden, scratch.gemm_f32, k_mlp_dim_pad, true, c,
                k_mlp_dim_pad, k_hidden, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen4::vk::mlp_block: fc fp8_gemm failed");
            auto* act_fp8 = reinterpret_cast<uint8_t*>(scratch.act_bf16);
            bias_act_fp8(scratch.gemm_f32, weights.bfc, scratch.x_scale, weights.fc_row_scale, c,
                         k_mlp_dim_pad, k_mlp_dim, ActKind::gelu_tanh, act_fp8, scratch.x_scale,
                         stream);
            dequant_int4_to_fp8(weights.proj, weights.proj_scale, weights.proj_inv_row_scale,
                                k_hidden, k_mlp_dim_pad, w_fp8, stream);
            ok = kernels::blas::fp8_gemm(
                act_fp8, k_mlp_dim_pad, w_fp8, k_mlp_dim_pad, scratch.gemm_f32, k_hidden, true, c,
                k_hidden, k_mlp_dim_pad, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen4::vk::mlp_block: proj fp8_gemm failed");
            bias_residual(scratch.gemm_f32, weights.bproj, scratch.x_scale, weights.proj_row_scale,
                          c, h_slice, stream);
        } else {
            layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
            const uint16_t* fc_bf16 = resolve_weight_bf16(
                weights.fc, weights.fc_scale, k_mlp_dim_pad, k_hidden, fmt, scratch.w_bf16, stream);
            gemm_bf16(scratch.xb_bf16, k_hidden, fc_bf16, k_hidden, scratch.gemm_f32, k_mlp_dim_pad,
                      true, c, k_mlp_dim_pad, k_hidden, blas, stream);
            bias_act(scratch.gemm_f32, weights.bfc, nullptr, nullptr, c, k_mlp_dim_pad, k_mlp_dim,
                     ActKind::gelu_tanh, scratch.act_bf16, stream);
            const uint16_t* proj_bf16 = resolve_weight_bf16(
                weights.proj, weights.proj_scale, k_hidden, k_mlp_dim_pad, fmt, scratch.w_bf16,
                stream);
            gemm_bf16(scratch.act_bf16, k_mlp_dim_pad, proj_bf16, k_mlp_dim_pad, scratch.gemm_f32,
                      k_hidden, true, c, k_hidden, k_mlp_dim_pad, blas, stream);
            bias_residual(scratch.gemm_f32, weights.bproj, nullptr, nullptr, c, h_slice, stream);
        }
    }
}

void merge_project(const float* h_f32, int tiles, int tiles_padded, gpu::VisionFormat fmt,
                   const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
                   const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(tiles > 0 && tiles_padded >= tiles && (tiles_padded % 16) == 0,
                 "qwen4::vk::merge_project: invalid tile counts");
    SEPPIA_CHECK(h_f32 != nullptr && weights.post_ln_w != nullptr && weights.post_ln_b != nullptr &&
                     weights.proj_in != nullptr && weights.proj_in_bias != nullptr &&
                     weights.proj_out != nullptr && weights.proj_out_bias != nullptr &&
                     scratch.in_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.mid_bf16 != nullptr && out_bf16 != nullptr,
                 "qwen4::vk::merge_project: null pointer");

    const bool w4a8_in = use_w4a8(fmt, blas, weights.proj_in_inv_row_scale) &&
                         scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const bool w4a8_out = use_w4a8(fmt, blas, weights.proj_out_inv_row_scale) &&
                          scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;

    for (int t0 = 0; t0 < tiles_padded; t0 += k_merge_tile_chunk) {
        const int c = std::min(k_merge_tile_chunk, tiles_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * 4 * k_hidden;
        layernorm(h_slice, weights.post_ln_w, weights.post_ln_b, 4 * c, scratch.in_bf16, false,
                  stream);

        if (w4a8_in) {
            quantize_bf16_to_fp8(scratch.in_bf16, c, k_merged, scratch.x_fp8, scratch.x_scale,
                                 stream);
        }
        gemm_n_chunked(scratch.in_bf16, w4a8_in ? scratch.x_fp8 : nullptr, weights.proj_in,
                       weights.proj_in_scale, weights.proj_in_inv_row_scale, fmt, scratch.w_bf16,
                       scratch.gemm_f32, k_merged, c, k_merged, k_merged, blas, stream);

        if (w4a8_out) {
            auto* mid_fp8 = reinterpret_cast<uint8_t*>(scratch.mid_bf16);
            bias_act_fp8(scratch.gemm_f32, weights.proj_in_bias,
                         w4a8_in ? scratch.x_scale : nullptr,
                         w4a8_in ? weights.proj_in_row_scale : nullptr, c, k_merged, k_merged,
                         ActKind::gelu_exact, mid_fp8, scratch.x_scale, stream);
            gemm_n_chunked(nullptr, mid_fp8, weights.proj_out, weights.proj_out_scale,
                           weights.proj_out_inv_row_scale, fmt, scratch.w_bf16, scratch.gemm_f32,
                           k_llm_hidden, c, k_llm_hidden, k_merged, blas, stream);
        } else {
            bias_act(scratch.gemm_f32, weights.proj_in_bias, w4a8_in ? scratch.x_scale : nullptr,
                     w4a8_in ? weights.proj_in_row_scale : nullptr, c, k_merged, k_merged,
                     ActKind::gelu_exact, scratch.mid_bf16, stream);
            gemm_n_chunked(scratch.mid_bf16, nullptr, weights.proj_out, weights.proj_out_scale,
                           nullptr, fmt, scratch.w_bf16, scratch.gemm_f32, k_llm_hidden, c,
                           k_llm_hidden, k_merged, blas, stream);
        }

        uint16_t* out_slice = out_bf16 + static_cast<std::size_t>(t0) * k_llm_hidden;
        bias_act(scratch.gemm_f32, weights.proj_out_bias, w4a8_out ? scratch.x_scale : nullptr,
                 w4a8_out ? weights.proj_out_row_scale : nullptr, c, k_llm_hidden, k_llm_hidden,
                 ActKind::none, out_slice, stream);
    }
}

}  // namespace seppia::models::qwen4::vk
