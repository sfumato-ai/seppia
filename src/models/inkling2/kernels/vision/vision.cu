#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"
#include "models/inkling2/kernels/vision/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::vision {
namespace {

constexpr int k_row_threads = 256;
constexpr int k_fa_nw = 4;
constexpr int k_fa_nt = k_fa_nw * 32;
constexpr int k_fa_br = k_fa_nw * 16;
constexpr int k_fa_bc = 64;
constexpr int k_dch = k_head_dim / 8;
constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
constexpr float k_fa_scale_log2 = 0.125f * 1.4426950408889634f;

struct FaSmem {
    uint16_t k[2][k_fa_bc * k_head_dim];
    uint16_t v[2][k_fa_bc * k_head_dim];
};
static_assert(sizeof(FaSmem) <= 49152);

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

__device__ __forceinline__ uint32_t rotate_pack_bf16x2(float a, float b, float cs, float sn) {
    return pack_bf16x2(__fadd_rn(__fmul_rn(a, cs), __fmul_rn(-b, sn)),
                       __fadd_rn(__fmul_rn(b, cs), __fmul_rn(a, sn)));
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
    for (int w = 0; w < k_row_threads / 32; ++w) {
        const float2 p = smem[w];
        total = dd_add(total, FloatDD{p.x, p.y});
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void patch_position(int p, int cols, int& row, int& col) {
    const int tile = p >> 2;
    const int in = p & 3;
    row = (tile / cols) * 2 + (in >> 1);
    col = (tile % cols) * 2 + (in & 1);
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
    patch_position(p, cols, row, col);
    const int y0 = row * k_patch;
    const int x0 = col * k_patch;
    for (int e = threadIdx.x; e < k_patch_dim; e += k_row_threads) {
        const int py = e / (k_patch * 3);
        const int rem = e - py * (k_patch * 3);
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
    patch_position(p, cols, row, col);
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
layernorm_kernel(const float* x, const float* __restrict__ w, const float* __restrict__ b,
                 void* out, bool out_fp32) {
    __shared__ float2 smem[k_row_threads / 32];
    const int c = threadIdx.x * 4;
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

template <bool IsFp8>
__global__ void __launch_bounds__(k_row_threads)
dequant_weights_kernel(const void* __restrict__ w_q, const float* __restrict__ scales, int rows,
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
        dst[idx * 2 + 0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s),
                                      pack_bf16x2(f[2] * s, f[3] * s),
                                      pack_bf16x2(f[4] * s, f[5] * s),
                                      pack_bf16x2(f[6] * s, f[7] * s));
        dst[idx * 2 + 1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s),
                                      pack_bf16x2(f[10] * s, f[11] * s),
                                      pack_bf16x2(f[12] * s, f[13] * s),
                                      pack_bf16x2(f[14] * s, f[15] * s));
    }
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
        patch_position(token - 1, cols, row, col);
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

__device__ __forceinline__ void issue_tile(uint16_t* dst, const uint16_t* src_head, int seq_valid,
                                           int j0, int tid) {
#pragma unroll
    for (int u = 0; u < (k_fa_bc * k_dch) / k_fa_nt; ++u) {
        const int id = tid + u * k_fa_nt;
        const int row = id >> 3;
        const int ch = id & 7;
        const int j = j0 + row;
        const int bytes = (j < seq_valid) ? 16 : 0;
        const uint16_t* src =
            src_head + static_cast<std::size_t>(min(j, seq_valid - 1)) * k_head_dim + ch * 8;
        cp_async16(dst + swizzle_chunk<k_dch>(row, ch), src, bytes);
    }
}

__global__ void __launch_bounds__(k_fa_nt, 2)
flash_attention_kernel(const uint16_t* __restrict__ q_all, const uint16_t* __restrict__ k_all,
                       const uint16_t* __restrict__ v_all, int seq_valid, int seq_padded,
                       uint16_t* __restrict__ out) {
    __shared__ FaSmem s;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * k_fa_br;

    const std::size_t head_off = static_cast<std::size_t>(head) * seq_padded * k_head_dim;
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
        ldmatrix_x4(qf[kk], &s.k[0][swizzle_chunk<k_dch>(q_r, kk * 2 + (lane >> 4))]);
    }
    __syncthreads();

    float o[k_head_dim / 8][4];
#pragma unroll
    for (int di = 0; di < k_head_dim / 8; ++di) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;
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
                ldmatrix_x4(kb, &s.k[stage][swizzle_chunk<k_dch>(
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
            for (int di = 0; di < k_head_dim / 8; ++di) {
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
            for (int dp = 0; dp < k_head_dim / 16; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, &s.v[stage][swizzle_chunk<k_dch>(kk * 16 + (lane & 15), dp * 2 + (lane >> 4))]);
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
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
    for (int di = 0; di < k_head_dim / 8; ++di) {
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

__device__ __forceinline__ float apply_act(float v, bool gelu) {
    return gelu ? (0.5f * v * (1.0f + erff(v * k_inv_sqrt2))) : v;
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
        *reinterpret_cast<uint2*>(out_bf16 + base + c) =
            make_uint2(pack_bf16x2(apply_act(v.x, gelu), apply_act(v.y, gelu)),
                       pack_bf16x2(apply_act(v.z, gelu), apply_act(v.w, gelu)));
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

const uint16_t* resolve_weight(const void* w, const float* scales, int rows, int cols,
                               gpu::VisionFormat fmt, uint16_t* scratch_bf16, Stream stream) {
    if (fmt == gpu::VisionFormat::bf16) return static_cast<const uint16_t*>(w);
    dequant_weights(w, scales, rows, cols, fmt, scratch_bf16, stream);
    return scratch_bf16;
}

void gemm_n_chunked(const uint16_t* x_bf16, const void* w, const float* scales,
                    gpu::VisionFormat fmt, uint16_t* w_scratch, void* y, int ldy, bool y_f32, int m,
                    int n_total, int k, const BlasScratch& blas, Stream stream) {
    const std::size_t elem_bytes = fmt == gpu::VisionFormat::bf16 ? sizeof(uint16_t) : sizeof(uint8_t);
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
                    int rows, int cols, float* h_f32, int out_rows, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && out_rows >= 1 + 4 * rows * cols,
                 "vision::embed_assemble: invalid dimensions");
    SEPPIA_CHECK(patches_f32 != nullptr && pos_table_f32 != nullptr && cls_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::embed_assemble: null pointer");
    embed_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
        patches_f32, pos_table_f32, cls_f32, rows, cols, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "vision::layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out != nullptr,
                 "vision::layernorm: null pointer");
    layernorm_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, out, out_fp32);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     gpu::VisionFormat fmt, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_weight_group) == 0,
                 "vision::dequant_weights: invalid dimensions");
    SEPPIA_CHECK(fmt == gpu::VisionFormat::fp8 || fmt == gpu::VisionFormat::int8,
                 "vision::dequant_weights: format must be fp8 or int8");
    SEPPIA_CHECK(w_q != nullptr && scales != nullptr && out_bf16 != nullptr,
                 "vision::dequant_weights: null pointer");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::size_t>((total_vecs + k_row_threads - 1) / k_row_threads,
                                                    1024));
    if (fmt == gpu::VisionFormat::fp8) {
        dequant_weights_kernel<true><<<blocks, k_row_threads, 0, stream>>>(w_q, scales, rows, cols,
                                                                           out_bf16);
    } else {
        dequant_weights_kernel<false><<<blocks, k_row_threads, 0, stream>>>(w_q, scales, rows, cols,
                                                                            out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* inv_freq_f32, int rows,
              int cols, int token_base, int token_count, int seq_padded, uint16_t* q_bf16,
              uint16_t* k_bf16, uint16_t* v_bf16, Stream stream) {
    const int seq_valid = 1 + 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && token_base >= 0 && token_count >= 0 &&
                     token_base + token_count <= seq_padded && seq_padded >= seq_valid,
                 "vision::qkv_post: invalid dimensions");
    if (token_count == 0) return;
    SEPPIA_CHECK(qkv_f32 != nullptr && bias_f32 != nullptr && inv_freq_f32 != nullptr &&
                     q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr,
                 "vision::qkv_post: null pointer");
    qkv_post_kernel<<<static_cast<unsigned>(token_count), k_row_threads, 0, stream>>>(
        qkv_f32, bias_f32, inv_freq_f32, cols, seq_valid, token_base, seq_padded, q_bf16, k_bf16,
        v_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void flash_attention(const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                     int seq_valid, int seq_padded, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(seq_valid > 0 && seq_padded >= seq_valid && (seq_padded % 64) == 0,
                 "vision::flash_attention: invalid dimensions");
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr && out_bf16 != nullptr,
                 "vision::flash_attention: null pointer");
    const dim3 grid(static_cast<unsigned>(seq_padded / k_fa_br), static_cast<unsigned>(k_heads));
    flash_attention_kernel<<<grid, k_fa_nt, 0, stream>>>(q_bf16, k_bf16, v_bf16, seq_valid,
                                                         seq_padded, out_bf16);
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
                         int rows, float* h_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "vision::bias_scale_residual: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && gamma_f32 != nullptr &&
                     h_f32 != nullptr,
                 "vision::bias_scale_residual: null pointer");
    residual_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, gamma_f32, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void merge_rows(const float* h_f32, int tiles, int tile_base, int count, uint16_t* out_bf16,
                Stream stream) {
    SEPPIA_CHECK(tiles >= 0 && tile_base >= 0 && count >= 0,
                 "vision::merge_rows: invalid dimensions");
    if (count == 0) return;
    SEPPIA_CHECK(h_f32 != nullptr && out_bf16 != nullptr, "vision::merge_rows: null pointer");
    merge_kernel<<<static_cast<unsigned>(count), k_row_threads, 0, stream>>>(
        h_f32, tiles, tile_base, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream) {
    blas::bf16_gemm(x_bf16, ldx, w_bf16, ldw, y, ldy, y_f32, m, n, k, blas.workspace,
                    blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
}

void attention_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream) {
    const int seq_valid = 1 + 4 * rows * cols;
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
        resolve_weight(weights.wqkv, weights.wqkv_scale, 3 * k_hidden, k_hidden, fmt,
                       scratch.w_bf16, stream);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
        gemm_bf16(scratch.xb_bf16, k_hidden, wqkv_bf16, k_hidden, scratch.gemm_f32, 3 * k_hidden,
                  true, c, 3 * k_hidden, k_hidden, blas, stream);
        qkv_post(scratch.gemm_f32, weights.bqkv, weights.inv_freq, rows, cols, t0, c, seq_padded,
                 scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, stream);
    }

    auto* attn_bf16 = reinterpret_cast<uint16_t*>(scratch.gemm_f32);
    flash_attention(scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, seq_valid, seq_padded,
                    attn_bf16, stream);

    const uint16_t* wo_bf16 =
        resolve_weight(weights.wo, weights.wo_scale, k_hidden, k_hidden, fmt, scratch.w_bf16,
                       stream);
    auto* y_f32 = reinterpret_cast<float*>(scratch.q_bf16);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const uint16_t* attn_slice = attn_bf16 + static_cast<std::size_t>(t0) * k_hidden;
        gemm_bf16(attn_slice, k_hidden, wo_bf16, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                  k_hidden, blas, stream);
        bias_scale_residual(y_f32, weights.bo, weights.ls_gamma, c,
                            h_f32 + static_cast<std::size_t>(t0) * k_hidden, stream);
    }
}

void mlp_block(float* h_f32, int seq_padded, gpu::VisionFormat fmt, const MlpWeights& weights,
               const MlpScratch& scratch, const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(seq_padded > 0 && (seq_padded % 64) == 0, "vision::mlp_block: invalid seq_padded");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.fc != nullptr && weights.bfc != nullptr && weights.proj != nullptr &&
                     weights.bproj != nullptr && weights.ls_gamma != nullptr &&
                     scratch.xb_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.act_bf16 != nullptr,
                 "vision::mlp_block: null pointer");

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
        const uint16_t* fc_bf16 =
            resolve_weight(weights.fc, weights.fc_scale, k_mlp_dim, k_hidden, fmt, scratch.w_bf16,
                           stream);
        gemm_bf16(scratch.xb_bf16, k_hidden, fc_bf16, k_hidden, scratch.gemm_f32, k_mlp_dim, true,
                  c, k_mlp_dim, k_hidden, blas, stream);
        bias_act(scratch.gemm_f32, weights.bfc, c, k_mlp_dim, true, scratch.act_bf16, stream);
        const uint16_t* proj_bf16 =
            resolve_weight(weights.proj, weights.proj_scale, k_hidden, k_mlp_dim, fmt,
                           scratch.w_bf16, stream);
        gemm_bf16(scratch.act_bf16, k_mlp_dim, proj_bf16, k_mlp_dim, scratch.gemm_f32, k_hidden,
                  true, c, k_hidden, k_mlp_dim, blas, stream);
        bias_scale_residual(scratch.gemm_f32, weights.bproj, weights.ls_gamma, c, h_slice, stream);
    }
}

void merge_project(const float* h_f32, int tiles, int tiles_padded, gpu::VisionFormat fmt,
                   const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
                   const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(tiles > 0 && tiles_padded >= tiles && (tiles_padded % 16) == 0,
                 "vision::merge_project: invalid tile counts");
    SEPPIA_CHECK(h_f32 != nullptr && weights.proj_in != nullptr && weights.proj_out != nullptr &&
                     scratch.in_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.mid_bf16 != nullptr && out_bf16 != nullptr,
                 "vision::merge_project: null pointer");

    for (int t0 = 0; t0 < tiles_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, tiles_padded - t0);
        merge_rows(h_f32, tiles, t0, c, scratch.in_bf16, stream);
        gemm_n_chunked(scratch.in_bf16, weights.proj_in, weights.proj_in_scale, fmt,
                       scratch.w_bf16, scratch.gemm_f32, k_merged, true, c, k_merged, k_merged,
                       blas, stream);
        bias_act(scratch.gemm_f32, nullptr, c, k_merged, true, scratch.mid_bf16, stream);
        uint16_t* out_slice = out_bf16 + static_cast<std::size_t>(t0) * seppia::models::inkling2::k_hidden;
        gemm_n_chunked(scratch.mid_bf16, weights.proj_out, weights.proj_out_scale, fmt,
                       scratch.w_bf16, out_slice, seppia::models::inkling2::k_hidden, false, c, seppia::models::inkling2::k_hidden,
                       k_merged, blas, stream);
    }
}

}  // namespace seppia::kernels::vision
