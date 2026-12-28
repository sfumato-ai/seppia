#pragma once

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/numerics.cuh"
#include "models/inkling2/kernels/draft/draft.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {
namespace dyn_detail {

using namespace seppia::kernels;

constexpr int k_nt = 256;
constexpr int k_nw = k_nt / 32;

__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = (threadIdx.x < k_nw) ? sm[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xFFFFFFFFu, x, off);
        if (threadIdx.x == 0) sm[0] = x;
    }
    __syncthreads();
    const float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_max(float v, float* sm) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = (threadIdx.x < k_nw) ? sm[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_down_sync(0xFFFFFFFFu, x, off));
        if (threadIdx.x == 0) sm[0] = x;
    }
    __syncthreads();
    const float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void apply_rope_head_warp(const float* src, const uint16_t* norm_w,
                                                     int head_dim, int pos, int lane, float* dst) {
    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) ss += src[d] * src[d];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const float rs = rsqrtf(ss / static_cast<float>(head_dim) + k_eps);
    const int half = head_dim / 2;
    constexpr double k_log2_10000 = 13.2877123795494493914813792882487178;
    const double neg_2_log2_theta_over_d = -2.0 * k_log2_10000 / static_cast<double>(head_dim);
    for (int i = lane; i < half; i += 32) {
        const float y0 = round_bf16(src[i] * rs * bf16_bits_to_f32(norm_w[i]));
        const float y1 = round_bf16(src[i + half] * rs * bf16_bits_to_f32(norm_w[i + half]));
        const double inv_freq =
            seppia::kernels::rope_base_inv_freq_f64(i, neg_2_log2_theta_over_d);
        float sn = 0.0f;
        float cs = 0.0f;
        seppia::kernels::rope_sincos_exact(static_cast<double>(pos) * inv_freq, sn, cs);
        dst[i] = round_bf16(y0 * cs - y1 * sn);
        dst[i + half] = round_bf16(y1 * cs + y0 * sn);
    }
}

__global__ void __launch_bounds__(k_nt)
mix_rmsnorm_kernel(const uint16_t* __restrict__ taps, const uint16_t* __restrict__ alpha,
                   const uint16_t* __restrict__ weight, int hidden, uint16_t* __restrict__ out) {
    __shared__ float sm[k_nw];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* tr = taps + static_cast<std::size_t>(row) * 4u * hidden;
    const float a0 = bf16_bits_to_f32(alpha[0]);
    const float a1 = bf16_bits_to_f32(alpha[1]);
    const float a2 = bf16_bits_to_f32(alpha[2]);
    const float a3 = bf16_bits_to_f32(alpha[3]);

    float ss = 0.0f;
    for (int c = tid; c < hidden; c += k_nt) {
        const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                        bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                        bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
    uint16_t* dst = out + static_cast<std::size_t>(row) * hidden;
    for (int c = tid; c < hidden; c += k_nt) {
        const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                        bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                        bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
        dst[c] = f32_to_bf16_bits(v * rs * bf16_bits_to_f32(weight[c]));
    }
}

__global__ void __launch_bounds__(32)
ctx_kv_store_kernel(const uint16_t* __restrict__ kv_bf16, int rows, const Params* __restrict__ p,
                    int row0, int keep_from, const uint16_t* __restrict__ k_norm, void* k_cache,
                    void* v_cache, bool is_fp8, int ring_slots, int32_t* ctx_pos, int kv_heads,
                    int head_dim) {
    const int r = keep_from + static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (r >= rows || g >= kv_heads) return;

    const int pos = p->start + row0 + r;
    const int slot = pos % ring_slots;
    const int kv_dim = kv_heads * head_dim;
    const uint16_t* kr = kv_bf16 + static_cast<std::size_t>(r) * 2u * kv_dim + g * head_dim;
    const uint16_t* vr = kr + kv_dim;

    __shared__ float s_in[256];
    __shared__ float s_out[256];
    for (int d = lane; d < head_dim; d += 32) s_in[d] = bf16_bits_to_f32(kr[d]);
    __syncwarp();
    apply_rope_head_warp(s_in, k_norm, head_dim, pos, lane, s_out);
    __syncwarp();

    if (is_fp8) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache) + static_cast<std::size_t>(slot) * kv_dim +
                      g * head_dim;
        uint8_t* vd = static_cast<uint8_t*>(v_cache) + static_cast<std::size_t>(slot) * kv_dim +
                      g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = __nv_fp8_e4m3(s_out[d]).__x;
            vd[d] = __nv_fp8_e4m3(bf16_bits_to_f32(vr[d])).__x;
        }
    } else {
        auto* kd = static_cast<uint16_t*>(k_cache) + static_cast<std::size_t>(slot) * kv_dim +
                   g * head_dim;
        auto* vd = static_cast<uint16_t*>(v_cache) + static_cast<std::size_t>(slot) * kv_dim +
                   g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = f32_to_bf16_bits(s_out[d]);
            vd[d] = vr[d];
        }
    }
    if (ctx_pos != nullptr && g == 0 && lane == 0) ctx_pos[slot] = pos;
}

__global__ void __launch_bounds__(k_nt)
commit_mix_kernel(const Params* __restrict__ p, const uint16_t* __restrict__ alpha,
                  CtxLayers layers, const uint16_t* __restrict__ f_norm, int hidden,
                  uint16_t* __restrict__ xin, uint16_t* __restrict__ f_rnn) {
    __shared__ float sm[k_nw];
    const int part = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int rows = p->commit_rows;
    if (part < k_layers) {
        uint16_t* dst =
            xin + (static_cast<std::size_t>(part) * k_block_tokens + row) * hidden;
        if (row >= rows || p->commit_taps_bf16 == nullptr) {
            for (int c = tid; c < hidden; c += k_nt) dst[c] = 0u;
            return;
        }
        const uint16_t* tr = p->commit_taps_bf16 + static_cast<std::size_t>(row) * 4u * hidden;
        const uint16_t* al = alpha + 4 * part;
        const float a0 = bf16_bits_to_f32(al[0]);
        const float a1 = bf16_bits_to_f32(al[1]);
        const float a2 = bf16_bits_to_f32(al[2]);
        const float a3 = bf16_bits_to_f32(al[3]);
        float ss = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                            bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                            bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
            ss += v * v;
        }
        const float rs = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
        const uint16_t* w = layers.ctx_norm_bf16[part];
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                            bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                            bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
            dst[c] = f32_to_bf16_bits(v * rs * bf16_bits_to_f32(w[c]));
        }
        return;
    }

    if (row > 0 || rows <= 0 || p->commit_taps_bf16 == nullptr) return;
    const uint16_t* tr = p->commit_taps_bf16 + static_cast<std::size_t>(rows - 1) * 4u * hidden;
    const uint16_t* al = alpha + 12;
    const float a0 = bf16_bits_to_f32(al[0]);
    const float a1 = bf16_bits_to_f32(al[1]);
    const float a2 = bf16_bits_to_f32(al[2]);
    const float a3 = bf16_bits_to_f32(al[3]);
    float ss = 0.0f;
    for (int c = tid; c < hidden; c += k_nt) {
        const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                        bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                        bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
    for (int c = tid; c < hidden; c += k_nt) {
        const float v = bf16_bits_to_f32(tr[c]) * a0 + bf16_bits_to_f32(tr[hidden + c]) * a1 +
                        bf16_bits_to_f32(tr[2 * hidden + c]) * a2 +
                        bf16_bits_to_f32(tr[3 * hidden + c]) * a3;
        f_rnn[c] = f32_to_bf16_bits(v * rs * bf16_bits_to_f32(f_norm[c]));
    }
}

__global__ void __launch_bounds__(32)
commit_store_kernel(const float* __restrict__ kv_f32, const Params* __restrict__ p,
                    CtxLayers layers, int kv_heads, int head_dim) {
    const int l = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int g = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    if (l >= k_layers || r >= p->commit_rows || g >= kv_heads) return;

    const int pos = p->start + r;
    const int ring_slots = (l == 0) ? layers.ring_slots[0]
                                    : (l == 1 ? layers.ring_slots[1] : layers.ring_slots[2]);
    const uint16_t* k_norm_ptr =
        (l == 0) ? layers.k_norm_ctx_bf16[0]
                 : (l == 1 ? layers.k_norm_ctx_bf16[1] : layers.k_norm_ctx_bf16[2]);
    const bool layer_fp8 =
        (l == 0) ? layers.is_fp8[0] : (l == 1 ? layers.is_fp8[1] : layers.is_fp8[2]);
    void* k_cache_ptr =
        (l == 0) ? layers.k_cache[0] : (l == 1 ? layers.k_cache[1] : layers.k_cache[2]);
    void* v_cache_ptr =
        (l == 0) ? layers.v_cache[0] : (l == 1 ? layers.v_cache[1] : layers.v_cache[2]);
    int32_t* ctx_pos_ptr =
        (l == 0) ? layers.ctx_pos[0] : (l == 1 ? layers.ctx_pos[1] : layers.ctx_pos[2]);
    const int slot = pos % ring_slots;
    const int kv_dim = kv_heads * head_dim;
    const int row_stride = k_layers * 2 * kv_dim;
    const float* kr = kv_f32 + static_cast<std::size_t>(r) * row_stride +
                      static_cast<std::size_t>(l) * 2u * kv_dim + g * head_dim;
    const float* vr = kr + kv_dim;

    __shared__ float s_in[256];
    __shared__ float s_out[256];
    for (int d = lane; d < head_dim; d += 32) s_in[d] = kr[d];
    __syncwarp();
    apply_rope_head_warp(s_in, k_norm_ptr, head_dim, pos, lane, s_out);
    __syncwarp();

    if (layer_fp8) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache_ptr) +
                      static_cast<std::size_t>(slot) * kv_dim + g * head_dim;
        uint8_t* vd = static_cast<uint8_t*>(v_cache_ptr) +
                      static_cast<std::size_t>(slot) * kv_dim + g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = __nv_fp8_e4m3(s_out[d]).__x;
            vd[d] = __nv_fp8_e4m3(vr[d]).__x;
        }
    } else {
        auto* kd = static_cast<uint16_t*>(k_cache_ptr) +
                   static_cast<std::size_t>(slot) * kv_dim + g * head_dim;
        auto* vd = static_cast<uint16_t*>(v_cache_ptr) +
                   static_cast<std::size_t>(slot) * kv_dim + g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = f32_to_bf16_bits(s_out[d]);
            vd[d] = f32_to_bf16_bits(vr[d]);
        }
    }
    if (ctx_pos_ptr != nullptr && g == 0 && lane == 0) ctx_pos_ptr[slot] = pos;
}

__global__ void __launch_bounds__(k_nt)
embed_block_kernel(const uint16_t* __restrict__ embed_bf16, const float* __restrict__ embed_norm,
                   const uint16_t* __restrict__ mask_embed, const uint16_t* __restrict__ in_norm,
                   const Params* __restrict__ p, int hidden, uint16_t* __restrict__ res,
                   uint16_t* __restrict__ xn, uint64_t* __restrict__ picks) {
    __shared__ float sm[k_nw];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row == 0 && tid < k_gamma) {
        uint64_t x = p->seed ^ (static_cast<uint64_t>(p->draws + tid + 1) * 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        picks[tid] = x ^ (x >> 31);
    }
    uint16_t* r_dst = res + static_cast<std::size_t>(row) * hidden;
    uint16_t* x_dst = xn + static_cast<std::size_t>(row) * hidden;
    if (row == 0) {
        const uint16_t* er = embed_bf16 + static_cast<std::size_t>(p->anchor) * hidden;
        float ss = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = bf16_bits_to_f32(er[c]);
            ss += v * v;
        }
        const float rs_e = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
        float ss2 = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = bf16_bits_to_f32(er[c]) * rs_e * embed_norm[c];
            r_dst[c] = f32_to_bf16_bits(v);
            ss2 += v * v;
        }
        const float rs_in = rsqrtf(block_sum(ss2, sm) / static_cast<float>(hidden) + k_eps);
        for (int c = tid; c < hidden; c += k_nt) {
            x_dst[c] = f32_to_bf16_bits(bf16_bits_to_f32(r_dst[c]) * rs_in *
                                        bf16_bits_to_f32(in_norm[c]));
        }
    } else {
        float ss = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = bf16_bits_to_f32(mask_embed[c]);
            r_dst[c] = mask_embed[c];
            ss += v * v;
        }
        const float rs_in = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
        for (int c = tid; c < hidden; c += k_nt) {
            x_dst[c] = f32_to_bf16_bits(bf16_bits_to_f32(mask_embed[c]) * rs_in *
                                        bf16_bits_to_f32(in_norm[c]));
        }
    }
}

__global__ void __launch_bounds__(1)
round_begin_params_kernel(Params* p, RoundInputs in) {
    const int w = *in.width_dev;
    const int acc = *in.accepted_dev;
    const uint16_t* taps = in.taps_bf16[0];
    if (in.num_widths > 1 && in.widths[1] == w) taps = in.taps_bf16[1];
    if (in.num_widths > 2 && in.widths[2] == w) taps = in.taps_bf16[2];
    if (in.num_widths > 3 && in.widths[3] == w) taps = in.taps_bf16[3];
    const int rows = acc + 1;
    p->commit_taps_bf16 = taps;
    p->commit_rows = rows;
    p->start = p->round_start;
    p->pos = p->round_start + rows;
    p->round_start = p->pos;
    p->anchor = *in.next_greedy_dev;
}

__global__ void __launch_bounds__(32)
qkv_rope_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ q_norm,
                const uint16_t* __restrict__ k_norm, const Params* __restrict__ p,
                uint16_t* __restrict__ q_out, void* k_cache, void* v_cache, bool is_fp8,
                bool is_local, int ctx_slots, int q_heads, int kv_heads, int head_dim, int window) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int qkv_rows = q_dim + 2 * kv_dim;
    const float* row = qkv + static_cast<std::size_t>(t) * qkv_rows;
    const int pos = p->pos + t;

    __shared__ float s_in[256];
    __shared__ float s_out[256];

    if (h < q_heads) {
        const float* qr = row + h * head_dim;
        for (int d = lane; d < head_dim; d += 32) s_in[d] = qr[d];
        __syncwarp();
        apply_rope_head_warp(s_in, q_norm, head_dim, pos, lane, s_out);
        __syncwarp();
        uint16_t* qd = q_out + (static_cast<std::size_t>(t) * q_heads + h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) qd[d] = f32_to_bf16_bits(s_out[d]);
        return;
    }

    const int g = h - q_heads;
    if (g >= kv_heads) return;
    const float* kr = row + q_dim + g * head_dim;
    const float* vr = row + q_dim + kv_dim + g * head_dim;
    for (int d = lane; d < head_dim; d += 32) s_in[d] = kr[d];
    __syncwarp();
    apply_rope_head_warp(s_in, k_norm, head_dim, pos, lane, s_out);
    __syncwarp();

    const int slot = is_local ? (window + t) : (pos % ctx_slots);
    if (is_fp8) {
        uint8_t* kd = static_cast<uint8_t*>(k_cache) + static_cast<std::size_t>(slot) * kv_dim +
                      g * head_dim;
        uint8_t* vd = static_cast<uint8_t*>(v_cache) + static_cast<std::size_t>(slot) * kv_dim +
                      g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = __nv_fp8_e4m3(s_out[d]).__x;
            vd[d] = __nv_fp8_e4m3(vr[d]).__x;
        }
    } else {
        auto* kd = static_cast<uint16_t*>(k_cache) + static_cast<std::size_t>(slot) * kv_dim +
                   g * head_dim;
        auto* vd = static_cast<uint16_t*>(v_cache) + static_cast<std::size_t>(slot) * kv_dim +
                   g * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            kd[d] = f32_to_bf16_bits(s_out[d]);
            vd[d] = f32_to_bf16_bits(vr[d]);
        }
    }
}

__global__ void __launch_bounds__(32)
block_attention_kernel(const uint16_t* __restrict__ q, const void* k_cache, const void* v_cache,
                       int num_keys, const int32_t* __restrict__ ctx_pos, bool is_fp8,
                       const Params* __restrict__ p, uint16_t* __restrict__ out, int q_heads,
                       int kv_heads, int head_dim, int window) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= k_block_tokens || h >= q_heads) return;

    const int gqa = q_heads / kv_heads;
    const int g = h / gqa;
    const int kv_dim = kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int pos0 = p->pos;
    const int min_local = max(0, pos0 - window);

    const uint16_t* qr = q + (static_cast<std::size_t>(t) * q_heads + h) * head_dim;
    const float q0 = lane < head_dim ? bf16_bits_to_f32(qr[lane]) : 0.0f;
    const float q1 = (lane + 32) < head_dim ? bf16_bits_to_f32(qr[lane + 32]) : 0.0f;
    const float q2 = (lane + 64) < head_dim ? bf16_bits_to_f32(qr[lane + 64]) : 0.0f;
    const float q3 = (lane + 96) < head_dim ? bf16_bits_to_f32(qr[lane + 96]) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const int n_valid = ctx_pos != nullptr ? num_keys : min(num_keys, pos0 + k_block_tokens);
    for (int s = 0; s < n_valid; ++s) {
        if (ctx_pos != nullptr && s < window) {
            const int cp = ctx_pos[s];
            if (cp < min_local || cp >= pos0) continue;
        }
        float dot = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (is_fp8) {
            const uint8_t* kr =
                static_cast<const uint8_t*>(k_cache) + static_cast<std::size_t>(s) * kv_dim + g * head_dim;
            const uint8_t* vr =
                static_cast<const uint8_t*>(v_cache) + static_cast<std::size_t>(s) * kv_dim + g * head_dim;
            if (lane < head_dim) {
                dot += q0 * fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(kr[lane])).x;
                v0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(vr[lane])).x;
            }
            if (lane + 32 < head_dim) {
                dot += q1 * fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(kr[lane + 32])).x;
                v1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(vr[lane + 32])).x;
            }
            if (lane + 64 < head_dim) {
                dot += q2 * fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(kr[lane + 64])).x;
                v2 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(vr[lane + 64])).x;
            }
            if (lane + 96 < head_dim) {
                dot += q3 * fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(kr[lane + 96])).x;
                v3 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(vr[lane + 96])).x;
            }
        } else {
            const auto* kr =
                static_cast<const uint16_t*>(k_cache) + static_cast<std::size_t>(s) * kv_dim + g * head_dim;
            const auto* vr =
                static_cast<const uint16_t*>(v_cache) + static_cast<std::size_t>(s) * kv_dim + g * head_dim;
            if (lane < head_dim) {
                dot += q0 * bf16_bits_to_f32(kr[lane]);
                v0 = bf16_bits_to_f32(vr[lane]);
            }
            if (lane + 32 < head_dim) {
                dot += q1 * bf16_bits_to_f32(kr[lane + 32]);
                v1 = bf16_bits_to_f32(vr[lane + 32]);
            }
            if (lane + 64 < head_dim) {
                dot += q2 * bf16_bits_to_f32(kr[lane + 64]);
                v2 = bf16_bits_to_f32(vr[lane + 64]);
            }
            if (lane + 96 < head_dim) {
                dot += q3 * bf16_bits_to_f32(kr[lane + 96]);
                v3 = bf16_bits_to_f32(vr[lane + 96]);
            }
        }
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

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = out + (static_cast<std::size_t>(t) * q_heads + h) * head_dim;
    if (lane < head_dim) dst[lane] = f32_to_bf16_bits(acc0 * inv_l);
    if (lane + 32 < head_dim) dst[lane + 32] = f32_to_bf16_bits(acc1 * inv_l);
    if (lane + 64 < head_dim) dst[lane + 64] = f32_to_bf16_bits(acc2 * inv_l);
    if (lane + 96 < head_dim) dst[lane + 96] = f32_to_bf16_bits(acc3 * inv_l);
}

__global__ void __launch_bounds__(k_nt)
add_rmsnorm_kernel(uint16_t* __restrict__ res, const float* __restrict__ delta,
                   const uint16_t* __restrict__ weight, uint16_t* __restrict__ xn, int hidden) {
    __shared__ float sm[k_nw];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    uint16_t* rr = res + static_cast<std::size_t>(row) * hidden;
    const float* dr = delta + static_cast<std::size_t>(row) * hidden;
    float ss = 0.0f;
    for (int c = tid; c < hidden; c += k_nt) {
        const float v = bf16_bits_to_f32(rr[c]) + dr[c];
        rr[c] = f32_to_bf16_bits(v);
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, sm) / static_cast<float>(hidden) + k_eps);
    uint16_t* xd = xn + static_cast<std::size_t>(row) * hidden;
    for (int c = tid; c < hidden; c += k_nt) {
        xd[c] = f32_to_bf16_bits(bf16_bits_to_f32(rr[c]) * rs * bf16_bits_to_f32(weight[c]));
    }
}

__global__ void __launch_bounds__(k_nt)
fold_head_kernel(const uint16_t* __restrict__ unembed_bf16, int rows,
                 const uint16_t* __restrict__ hw_bf16, const uint16_t* __restrict__ hb_bf16,
                 uint16_t* __restrict__ fold_w_bf16, uint16_t* __restrict__ fold_b_bf16, int hidden,
                 int rank) {
    __shared__ float sm[k_nw];
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const uint16_t* u = unembed_bf16 + static_cast<std::size_t>(r) * hidden;
    for (int k = tid; k < rank; k += k_nt) {
        float acc = 0.0f;
        for (int d = 0; d < hidden; ++d) {
            acc += bf16_bits_to_f32(u[d]) * bf16_bits_to_f32(hw_bf16[static_cast<std::size_t>(d) * rank + k]);
        }
        fold_w_bf16[static_cast<std::size_t>(r) * rank + k] = f32_to_bf16_bits(acc);
    }
    float bsum = 0.0f;
    for (int d = tid; d < hidden; d += k_nt) {
        bsum += bf16_bits_to_f32(u[d]) * bf16_bits_to_f32(hb_bf16[d]);
    }
    const float btot = block_sum(bsum, sm);
    if (tid == 0) fold_b_bf16[r] = f32_to_bf16_bits(btot);
}

__global__ void __launch_bounds__(k_nt)
markov_pre_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* __restrict__ h,
                  const uint16_t* __restrict__ f_rnn, float* __restrict__ part, int hidden,
                  int rank) {
    const int step = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int rnn_in = 2 * rank + 2 * hidden;
    const int rnn_out = 3 * rank;
    const uint16_t* hr = h + static_cast<std::size_t>(step) * hidden;
    float* dst = part + static_cast<std::size_t>(step) * rnn_out;
    for (int o = tid; o < rnn_out; o += k_nt) {
        const uint16_t* wr = rnn_w + static_cast<std::size_t>(o) * rnn_in + 2 * rank;
        float acc = 0.0f;
        for (int d = 0; d < hidden; ++d) {
            acc += bf16_bits_to_f32(wr[d]) * bf16_bits_to_f32(hr[d]);
            acc += bf16_bits_to_f32(wr[hidden + d]) * bf16_bits_to_f32(f_rnn[d]);
        }
        dst[o] = acc;
    }
}

__global__ void __launch_bounds__(k_nt)
markov_decode_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* __restrict__ rnn_b,
                     const uint16_t* __restrict__ w1_rows, const uint16_t* __restrict__ w1_anchor,
                     const int32_t* __restrict__ tok_to_row, const float* __restrict__ part,
                     const uint16_t* __restrict__ fold_w, const uint16_t* __restrict__ fold_b,
                     const float* __restrict__ cand_val, const int32_t* __restrict__ cand_idx,
                     const int32_t* __restrict__ cand_row, uint16_t* __restrict__ state_bf16,
                     float* __restrict__ cand_logits, const uint64_t* __restrict__ picks,
                     int32_t* __restrict__ prev_cand, float* __restrict__ draft_logits,
                     int logits_stride, int32_t* __restrict__ tokens, float* __restrict__ conf,
                     Params* __restrict__ p, TreeProposal* tree_out, int hidden, int rank) {
    __shared__ float sm[k_nw];
    __shared__ float s_state[256];
    __shared__ float s_w1[256];
    __shared__ float s_next_state[256];
    __shared__ int32_t s_cur_tok;
    __shared__ float s_temp;

    const int tid = static_cast<int>(threadIdx.x);
    const int rnn_in = 2 * rank + 2 * hidden;
    const int rnn_out = 3 * rank;

    if (tid == 0) {
        s_cur_tok = p->anchor;
        s_temp = p->temperature;
    }
    for (int k = tid; k < rank; k += k_nt) {
        s_state[k] = 0.0f;
        state_bf16[k] = 0u;
    }
    __syncthreads();

    for (int step = 0; step < k_gamma; ++step) {
        const int32_t cur_tok = s_cur_tok;
        const int32_t cur_row = tok_to_row[cur_tok];
        const uint16_t* w1_src = cur_row >= 0
                                     ? (w1_rows + static_cast<std::size_t>(cur_row) * rank)
                                     : (w1_anchor + static_cast<std::size_t>(cur_tok) * rank);
        for (int k = tid; k < rank; k += k_nt) s_w1[k] = bf16_bits_to_f32(w1_src[k]);
        __syncthreads();

        const float* pr = part + static_cast<std::size_t>(step) * rnn_out;
        for (int k = tid; k < rank; k += k_nt) {
            auto gate_val = [&](int o) {
                const uint16_t* wr = rnn_w + static_cast<std::size_t>(o) * rnn_in;
                float v = pr[o] + bf16_bits_to_f32(rnn_b[o]);
                for (int j = 0; j < rank; ++j) {
                    v += bf16_bits_to_f32(wr[j]) * s_state[j];
                    v += bf16_bits_to_f32(wr[rank + j]) * s_w1[j];
                }
                return v;
            };
            const float z = 1.0f / (1.0f + expf(-gate_val(k)));
            const float r_g = 1.0f / (1.0f + expf(-gate_val(rank + k)));
            const float n = tanhf(gate_val(2 * rank + k) * r_g);
            const float ns = (1.0f - z) * s_state[k] + z * n;
            s_next_state[k] = ns;
            state_bf16[static_cast<std::size_t>(step + 1) * rank + k] = f32_to_bf16_bits(ns);
        }
        __syncthreads();
        for (int k = tid; k < rank; k += k_nt) s_state[k] = s_next_state[k];
        __syncthreads();

        float* dl = draft_logits + static_cast<std::size_t>(step) * logits_stride;
        int32_t* pc = prev_cand + static_cast<std::size_t>(step) * k_candidates;
        for (int c = tid; c < k_candidates; c += k_nt) {
            const int32_t prev_t = pc[c];
            if (prev_t >= 0 && prev_t < logits_stride) dl[prev_t] = -INFINITY;
        }
        __syncthreads();

        const float* cv = cand_val + static_cast<std::size_t>(step) * k_candidates;
        const int32_t* ci = cand_idx + static_cast<std::size_t>(step) * k_candidates;
        const int32_t* cr = cand_row + static_cast<std::size_t>(step) * k_candidates;
        float* cl = cand_logits + static_cast<std::size_t>(step) * k_candidates;

        float local_max = -1e30f;
        for (int c = tid; c < k_candidates; c += k_nt) {
            const int32_t row = cr[c];
            const int32_t tok = ci[c];
            pc[c] = tok;
            float lg = cv[c];
            if (row >= 0 && isfinite(lg)) {
                const uint16_t* fw = fold_w + static_cast<std::size_t>(row) * rank;
                float dot = bf16_bits_to_f32(fold_b[row]);
                for (int k = 0; k < rank; ++k) dot += bf16_bits_to_f32(fw[k]) * s_state[k];
                lg += dot;
            }
            cl[c] = lg;
            if (tok >= 0 && tok < logits_stride) dl[tok] = lg;
            local_max = fmaxf(local_max, lg);
        }
        const float max_lg = block_max(local_max, sm);

        const float inv_t = s_temp > 0.0f ? (1.0f / s_temp) : 1.0f;
        float local_sum = 0.0f;
        for (int c = tid; c < k_candidates; c += k_nt) {
            const float lg = cl[c];
            local_sum += isfinite(lg) ? expf((lg - max_lg) * inv_t) : 0.0f;
        }
        const float sum_exp = block_sum(local_sum, sm);

        if (tid == 0) {
            int best_c = 0;
            if (s_temp <= 0.0f) {
                float bv = -INFINITY;
                for (int c = 0; c < k_candidates; ++c) {
                    if (cl[c] > bv) {
                        bv = cl[c];
                        best_c = c;
                    }
                }
            } else {
                const float u = static_cast<float>((picks[step] >> 40) & 0xFFFFFFu) / 16777216.0f;
                const float target = u * sum_exp;
                float acc = 0.0f;
                for (int c = 0; c < k_candidates; ++c) {
                    const float lg = cl[c];
                    acc += isfinite(lg) ? expf((lg - max_lg) * inv_t) : 0.0f;
                    if (acc >= target) {
                        best_c = c;
                        break;
                    }
                }
            }
            const int32_t chosen_tok = ci[best_c];
            const float prob =
                (sum_exp > 0.0f && isfinite(cl[best_c]))
                    ? (expf((cl[best_c] - max_lg) * inv_t) / sum_exp)
                    : 0.0f;
            tokens[step] = chosen_tok;
            conf[step] = prob;
            s_cur_tok = chosen_tok;
        }
        __syncthreads();
    }

    if (tid == 0 && tree_out != nullptr) {
        tree_out->tokens[0] = p->anchor;
        tree_out->mask[0] = 1ULL;
        tree_out->pos_delta[0] = 0;
        tree_out->parent[0] = -1;
        tree_out->reach_prob[0] = 1.0f;
        float reach = 1.0f;
        for (int i = 0; i < k_gamma; ++i) {
            reach *= conf[i];
            tree_out->tokens[i + 1] = tokens[i];
            tree_out->mask[i + 1] = (uint64_t{1} << (i + 2)) - 1ULL;
            tree_out->pos_delta[i + 1] = static_cast<int8_t>(i + 1);
            tree_out->parent[i + 1] = static_cast<int8_t>(i);
            tree_out->reach_prob[i + 1] = reach;
        }
        tree_out->selected_m = k_block_tokens;
        tree_out->is_tree = 0;
    }
}

}  // namespace dyn_detail

void mix_rmsnorm(const uint16_t* taps_bf16, int rows, const uint16_t* alpha_bf16,
                 const uint16_t* weight_bf16, int hidden, uint16_t* out_bf16, Stream stream) {
    if (rows <= 0) return;
    dyn_detail::mix_rmsnorm_kernel<<<static_cast<unsigned>(rows), dyn_detail::k_nt, 0, stream>>>(
        taps_bf16, alpha_bf16, weight_bf16, hidden, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void ctx_kv_store(const uint16_t* kv_bf16, int rows, const Params* p, int row0, int keep_from,
                  const uint16_t* k_norm_bf16, void* k_cache, void* v_cache, bool is_fp8,
                  int ring_slots, int32_t* ctx_pos, int kv_heads, int head_dim, Stream stream) {
    const int n = rows - keep_from;
    if (n <= 0) return;
    SEPPIA_CHECK(head_dim > 0 && head_dim <= 128,
                 "inkling2::kernels::ctx_kv_store: head_dim exceeds kernel bounds");
    const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(kv_heads));
    dyn_detail::ctx_kv_store_kernel<<<grid, 32, 0, stream>>>(
        kv_bf16, rows, p, row0, keep_from, k_norm_bf16, k_cache, v_cache, is_fp8, ring_slots,
        ctx_pos, kv_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void commit_mix(const Params* p, const uint16_t* alpha_bf16, const CtxLayers& layers,
                const uint16_t* f_norm_bf16, int hidden, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                Stream stream) {
    const dim3 grid(static_cast<unsigned>(k_layers + 1), static_cast<unsigned>(k_block_tokens));
    dyn_detail::commit_mix_kernel<<<grid, dyn_detail::k_nt, 0, stream>>>(
        p, alpha_bf16, layers, f_norm_bf16, hidden, xin_bf16, f_rnn_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void commit_store(const float* kv_f32, const Params* p, const CtxLayers& layers, int kv_heads,
                  int head_dim, Stream stream) {
    SEPPIA_CHECK(head_dim > 0 && head_dim <= 128,
                 "inkling2::kernels::commit_store: head_dim exceeds kernel bounds");
    const dim3 grid(static_cast<unsigned>(k_layers), static_cast<unsigned>(k_block_tokens),
                    static_cast<unsigned>(kv_heads));
    dyn_detail::commit_store_kernel<<<grid, 32, 0, stream>>>(kv_f32, p, layers, kv_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void embed_block(const uint16_t* embed_bf16, const float* embed_norm_f32,
                 const uint16_t* mask_embed_bf16, const uint16_t* in_norm_bf16, const Params* p,
                 int hidden, uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks,
                 Stream stream) {
    dyn_detail::embed_block_kernel<<<static_cast<unsigned>(k_block_tokens), dyn_detail::k_nt, 0,
                                     stream>>>(embed_bf16, embed_norm_f32, mask_embed_bf16,
                                               in_norm_bf16, p, hidden, res_bf16, xn_bf16, picks);
    CUDA_CHECK(cudaGetLastError());
}

void round_begin(Params* p, const RoundInputs& in, const uint16_t* alpha_bf16,
                 const CtxLayers& layers, const uint16_t* f_norm_bf16, const uint16_t* embed_bf16,
                 const float* embed_norm_f32, const uint16_t* mask_embed_bf16,
                 const uint16_t* in_norm_bf16, int hidden, uint16_t* xin_bf16,
                 uint16_t* f_rnn_bf16, uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks,
                 Stream stream) {
    dyn_detail::round_begin_params_kernel<<<1, 1, 0, stream>>>(p, in);
    CUDA_CHECK(cudaGetLastError());
    commit_mix(p, alpha_bf16, layers, f_norm_bf16, hidden, xin_bf16, f_rnn_bf16, stream);
    embed_block(embed_bf16, embed_norm_f32, mask_embed_bf16, in_norm_bf16, p, hidden, res_bf16,
                xn_bf16, picks, stream);
}

void qkv_rope(const float* qkv_f32, const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
              const Params* p, uint16_t* q_out_bf16, void* k_cache, void* v_cache, bool is_fp8,
              bool is_local, int ctx_slots, int q_heads, int kv_heads, int head_dim, int window,
              Stream stream) {
    SEPPIA_CHECK(head_dim > 0 && head_dim <= 128,
                 "inkling2::kernels::qkv_rope: head_dim exceeds kernel bounds");
    const dim3 grid(static_cast<unsigned>(k_block_tokens),
                    static_cast<unsigned>(q_heads + kv_heads));
    dyn_detail::qkv_rope_kernel<<<grid, 32, 0, stream>>>(
        qkv_f32, q_norm_bf16, k_norm_bf16, p, q_out_bf16, k_cache, v_cache, is_fp8, is_local,
        ctx_slots, q_heads, kv_heads, head_dim, window);
    CUDA_CHECK(cudaGetLastError());
}

void block_attention(const uint16_t* q_bf16, const void* k_cache, const void* v_cache, int num_keys,
                     const int32_t* ctx_pos, bool is_fp8, const Params* p, uint16_t* out_bf16,
                     int q_heads, int kv_heads, int head_dim, int window, Stream stream) {
    SEPPIA_CHECK(head_dim > 0 && head_dim <= 128,
                 "inkling2::kernels::block_attention: head_dim exceeds kernel bounds");
    const dim3 grid(static_cast<unsigned>(k_block_tokens), static_cast<unsigned>(q_heads));
    dyn_detail::block_attention_kernel<<<grid, 32, 0, stream>>>(
        q_bf16, k_cache, v_cache, num_keys, ctx_pos, is_fp8, p, out_bf16, q_heads, kv_heads,
        head_dim, window);
    CUDA_CHECK(cudaGetLastError());
}

void add_rmsnorm(uint16_t* res_bf16, const float* delta_f32, const uint16_t* weight_bf16,
                 uint16_t* xn_bf16, int rows, int hidden, Stream stream) {
    if (rows <= 0) return;
    dyn_detail::add_rmsnorm_kernel<<<static_cast<unsigned>(rows), dyn_detail::k_nt, 0, stream>>>(
        res_bf16, delta_f32, weight_bf16, xn_bf16, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void fold_head(const uint16_t* unembed_bf16, int rows, const uint16_t* hw_bf16,
               const uint16_t* hb_bf16, uint16_t* fold_w_bf16, uint16_t* fold_b_bf16, int hidden,
               int rank, Stream stream) {
    if (rows <= 0) return;
    dyn_detail::fold_head_kernel<<<static_cast<unsigned>(rows), dyn_detail::k_nt, 0, stream>>>(
        unembed_bf16, rows, hw_bf16, hb_bf16, fold_w_bf16, fold_b_bf16, hidden, rank);
    CUDA_CHECK(cudaGetLastError());
}

void markov_pre(const uint16_t* rnn_w_bf16, const uint16_t* h_bf16, const uint16_t* f_rnn_bf16,
                float* part_f32, int hidden, int rank, Stream stream) {
    dyn_detail::markov_pre_kernel<<<static_cast<unsigned>(k_gamma), dyn_detail::k_nt, 0, stream>>>(
        rnn_w_bf16, h_bf16, f_rnn_bf16, part_f32, hidden, rank);
    CUDA_CHECK(cudaGetLastError());
}

void markov_decode(const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                   const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                   const int32_t* tok_to_row, const float* part_f32, const uint16_t* fold_w_bf16,
                   const uint16_t* fold_b_bf16, const float* cand_val, const int32_t* cand_idx,
                   const int32_t* cand_row, uint16_t* state_bf16, float* cand_logits,
                   const uint64_t* picks, int32_t* prev_cand, float* draft_logits,
                   int logits_stride_elems, int32_t* tokens, float* confidences, Params* p,
                   TreeProposal* tree_out, int hidden, int rank, Stream stream) {
    SEPPIA_CHECK(rank > 0 && rank <= 256,
                 "inkling2::kernels::markov_decode: rank exceeds kernel bounds");
    dyn_detail::markov_decode_kernel<<<1, dyn_detail::k_nt, 0, stream>>>(
        rnn_w_bf16, rnn_b_bf16, w1_rows_bf16, w1_anchor_bf16, tok_to_row, part_f32, fold_w_bf16,
        fold_b_bf16, cand_val, cand_idx, cand_row, state_bf16, cand_logits, picks, prev_cand,
        draft_logits, logits_stride_elems, tokens, confidences, p, tree_out, hidden, rank);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::inkling2::kernels
