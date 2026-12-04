#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/common/convert.cuh"

#include <cuda_fp16.h>

#include <cmath>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_threads >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_kernel(const __nv_bfloat16* __restrict__ embed,
                         __nv_bfloat16* __restrict__ hc_state, int tokens, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(hidden);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * hidden);
    hc_state[idx] = embed[t * static_cast<std::size_t>(hidden) + d];
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                             __nv_bfloat16* __restrict__ out, int groups, int group_dim,
                             float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const std::size_t row_off = static_cast<std::size_t>(tg) * group_dim;
    const std::size_t w_off = static_cast<std::size_t>(g) * group_dim;

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        out[row_off + d] = __float2bfloat16_rn(v * inv_rms * w[w_off + d]);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_silu_div_and_inject_kernel(const __nv_bfloat16* __restrict__ src,
                              __nv_bfloat16* __restrict__ lo_out, float* __restrict__ inject_out,
                              int tokens, int lo_dim, int hc_count, bool merged_inject) {
    const int stride = merged_inject ? (lo_dim + hc_count) : lo_dim;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const float v = __bfloat162float(src[idx]) * inv_hc;
    if (c < lo_dim) {
        lo_out[static_cast<std::size_t>(t) * lo_dim + c] = __float2bfloat16_rn(silu_f32(v));
    } else if (inject_out != nullptr) {
        inject_out[static_cast<std::size_t>(t) * hc_count + (c - lo_dim)] = 2.0f * sigmoid_f32(v);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_inject_gate_kernel(const __nv_bfloat16* __restrict__ raw_inject, float* __restrict__ inject_out,
                      int total, float inv_hc) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    inject_out[idx] = 2.0f * sigmoid_f32(__bfloat162float(raw_inject[idx]) * inv_hc);
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                  __nv_bfloat16* __restrict__ mixed, int tokens, int hidden, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(t) * hidden);
    const std::size_t base = static_cast<std::size_t>(t) * hc_count * hidden + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden;
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    mixed[idx] = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
}

__global__ void __launch_bounds__(k_threads)
hc_post_combine_kernel(__nv_bfloat16* __restrict__ hc_state,
                       const __nv_bfloat16* __restrict__ block_out,
                       const float* __restrict__ inject_w, int tokens, int hidden, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const std::size_t tc = idx / static_cast<std::size_t>(hidden);
    const int t = static_cast<int>(tc / static_cast<std::size_t>(hc_count));
    const float res = __bfloat162float(hc_state[idx]);
    const float blk = __bfloat162float(block_out[static_cast<std::size_t>(t) * hidden + d]);
    hc_state[idx] = __float2bfloat16_rn(fmaf(inject_w[tc], blk, res));
}

__global__ void __launch_bounds__(k_threads)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int head_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int th = static_cast<int>(blockIdx.x);
    const std::size_t src_off = static_cast<std::size_t>(th) * (2 * head_dim);
    const std::size_t dst_off = static_cast<std::size_t>(th) * head_dim;

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(head_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        q_out[dst_off + d] = __float2bfloat16_rn(v * inv_rms * q_norm_w[d]);
    }
}

__global__ void __launch_bounds__(k_threads)
split_cols_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_a,
                       __nv_bfloat16* __restrict__ dst_b, int tokens, int cols_a, int cols_b) {
    const int stride = cols_a + cols_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_a) {
        dst_a[static_cast<std::size_t>(t) * cols_a + c] = src[idx];
    } else {
        dst_b[static_cast<std::size_t>(t) * cols_b + (c - cols_a)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_qkv_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_q,
                      __nv_bfloat16* __restrict__ dst_k, __nv_bfloat16* __restrict__ dst_v,
                      int tokens, int cols_q, int cols_k, int cols_v) {
    const int stride = cols_q + cols_k + cols_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_q) {
        dst_q[static_cast<std::size_t>(t) * cols_q + c] = src[idx];
    } else if (c < cols_q + cols_k) {
        dst_k[static_cast<std::size_t>(t) * cols_k + (c - cols_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * cols_v + (c - cols_q - cols_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
ple_gate_value_kernel(const __nv_bfloat16* __restrict__ key_normed,
                      const __nv_bfloat16* __restrict__ query_normed,
                      const __nv_bfloat16* __restrict__ value,
                      __nv_bfloat16* __restrict__ gated_out, int hc_count, int hidden,
                      float inv_sqrt_hidden) {
    __shared__ float smem[k_threads >> 5];
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const std::size_t hc_off = static_cast<std::size_t>(tc) * hidden;
    const std::size_t v_off = static_cast<std::size_t>(t) * hidden;

    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        dot = fmaf(__bfloat162float(key_normed[hc_off + d]),
                   __bfloat162float(query_normed[hc_off + d]), dot);
    }
    const float s = block_reduce_sum(dot, smem) * inv_sqrt_hidden;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sigmoid_f32(sg * mag);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        gated_out[hc_off + d] = __float2bfloat16_rn(__bfloat162float(value[v_off + d]) * g);
    }
}

// Explicit 9-slot register shift avoids dynamic local-array indexing (zero spills on K=4, D=3).
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_kernel(const __nv_bfloat16* __restrict__ x_norm,
                             const __nv_bfloat16* __restrict__ gated_val,
                             const float* __restrict__ conv_w, const float* __restrict__ state_in,
                             float* __restrict__ state_out, __nv_bfloat16* __restrict__ hc_state,
                             int tokens, int channels, float* __restrict__ state_snapshots,
                             int commit_tokens) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    const int commit_at = (commit_tokens >= 0 && commit_tokens <= tokens) ? commit_tokens : tokens;
    if (commit_at == 0 && state_out != nullptr && state_out != state_in) {
        state_out[0 * C + c] = s0;
        state_out[1 * C + c] = s1;
        state_out[2 * C + c] = s2;
        state_out[3 * C + c] = s3;
        state_out[4 * C + c] = s4;
        state_out[5 * C + c] = s5;
        state_out[6 * C + c] = s6;
        state_out[7 * C + c] = s7;
        state_out[8 * C + c] = s8;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (state_snapshots != nullptr) {
            float* snap = state_snapshots + static_cast<std::size_t>(t) * 9 * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
        if (state_out != nullptr && (t + 1) == commit_at) {
            state_out[0 * C + c] = s0;
            state_out[1 * C + c] = s1;
            state_out[2 * C + c] = s2;
            state_out[3 * C + c] = s3;
            state_out[4 * C + c] = s4;
            state_out[5 * C + c] = s5;
            state_out[6 * C + c] = s6;
            state_out[7 * C + c] = s7;
            state_out[8 * C + c] = s8;
        }
    }
}

__global__ void __launch_bounds__(k_threads)
moe_add_gated_shared_kernel(const float* __restrict__ moe_f32,
                            const __nv_bfloat16* __restrict__ moe_bf16,
                            const __nv_bfloat16* __restrict__ shared_out,
                            const __nv_bfloat16* __restrict__ shared_gate_logit,
                            __nv_bfloat16* __restrict__ dst, int tokens, int hidden) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const float moe_v = moe_f32 ? moe_f32[idx] : __bfloat162float(moe_bf16[idx]);
    const float g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    const float sh = __bfloat162float(shared_out[idx]);
    dst[idx] = __float2bfloat16_rn(fmaf(g, sh, moe_v));
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float sub = static_cast<float>(man) * (1.0f / 512.0f);
        return sign ? -sub : sub;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    const uint32_t f_exp = (exp + 120u) << 23;
    const uint32_t f_man = man << 20;
    return __uint_as_float(sign | f_exp | f_man);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_fp8_kernel(const uint8_t* __restrict__ src, float scale, int elems,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(e4m3_to_f32_dev(src[idx]) * scale);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f16_kernel(const __half* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f32_kernel(const float* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ void __launch_bounds__(k_threads)
select_row_bf16_kernel(const __nv_bfloat16* __restrict__ src, int row_idx, int cols,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
copy_f32_device_kernel(const float* __restrict__ src, float* __restrict__ dst, std::size_t elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= elems) return;
    dst[idx] = src[idx];
}

__global__ void __launch_bounds__(k_threads)
hc_contract_to_tap_kernel(const __nv_bfloat16* __restrict__ hc_state,
                          __nv_bfloat16* __restrict__ taps, int tokens, int hidden, int hc_count,
                          int num_taps, int tap_slot) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const std::size_t t = idx / static_cast<std::size_t>(hidden);
    const std::size_t d = idx - t * static_cast<std::size_t>(hidden);
    const std::size_t hc_base =
        t * static_cast<std::size_t>(hc_count) * static_cast<std::size_t>(hidden) + d;
    float sum = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        sum += __bfloat162float(
            hc_state[hc_base + static_cast<std::size_t>(c) * static_cast<std::size_t>(hidden)]);
    }
    const std::size_t tap_off =
        (t * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_slot)) *
            static_cast<std::size_t>(hidden) +
        d;
    taps[tap_off] = __float2bfloat16_rn(sum / static_cast<float>(hc_count));
}

}  // namespace

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    broadcast_hc_init_kernel<<<grid, k_threads, 0, stream>>>(embed, hc_state, tokens, hidden,
                                                             hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    grouped_rms_norm_bf16_kernel<<<grid, k_threads, 0, stream>>>(x, w, out, groups, group_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void hc_silu_div_and_inject(const __nv_bfloat16* src, __nv_bfloat16* lo_out, float* inject_out,
                            int tokens, int lo_dim, int hc_count, bool merged_inject,
                            cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t stride = static_cast<std::size_t>(merged_inject ? (lo_dim + hc_count) : lo_dim);
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_silu_div_and_inject_kernel<<<grid, k_threads, 0, stream>>>(
        src, lo_out, inject_out, tokens, lo_dim, hc_count, merged_inject);
    CUDA_CHECK(cudaGetLastError());
}

void hc_inject_gate(const __nv_bfloat16* raw_inject, float* inject_out, int tokens, int hc_count,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    const int total = tokens * hc_count;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    hc_inject_gate_kernel<<<grid, k_threads, 0, stream>>>(
        raw_inject, inject_out, total, 1.0f / static_cast<float>(hc_count));
    CUDA_CHECK(cudaGetLastError());
}

void hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_pre_mix_kernel<<<grid, k_threads, 0, stream>>>(xn, gate, mixed, tokens, hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void hc_post_combine(__nv_bfloat16* hc_state, const __nv_bfloat16* block_out, const float* inject_w,
                     int tokens, int hidden, int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_post_combine_kernel<<<grid, k_threads, 0, stream>>>(hc_state, block_out, inject_w, tokens,
                                                           hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    q_extract_rmsnorm_kernel<<<grid, k_threads, 0, stream>>>(qg, q_norm_w, q_out, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * (cols_a + cols_b);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    split_cols_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_a, dst_b, tokens, cols_a,
                                                           cols_b);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * (cols_q + cols_k + cols_v);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    split_qkv_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_q, dst_k, dst_v, tokens, cols_q,
                                                          cols_k, cols_v);
    CUDA_CHECK(cudaGetLastError());
}

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    ple_gate_value_kernel<<<grid, k_threads, 0, stream>>>(
        key_normed, query_normed, value, gated_out, hc_count, hidden, inv_sqrt_h);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream, float* state_snapshots,
                                 int commit_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add requires conv_k=4, dilation=3");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, state_in, state_out, hc_state, tokens, channels, state_snapshots,
        commit_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void moe_add_gated_shared(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                          const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                          __nv_bfloat16* dst, int tokens, int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    moe_add_gated_shared_kernel<<<grid, k_threads, 0, stream>>>(
        moe_f32, moe_bf16, shared_out, shared_gate_logit, dst, tokens, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream) {
    if (elems <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, k_threads));
    if (storage == weights::Storage::fp8_e4m3) {
        dequant_ple_fp8_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), scale, elems, dst);
    } else if (storage == weights::Storage::f16) {
        dequant_ple_f16_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const __half*>(src), elems, dst);
    } else if (storage == weights::Storage::f32) {
        dequant_ple_f32_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const float*>(src), elems, dst);
    } else {
        SEPPIA_CHECK(false, "qwen4: unsupported scalar PLE storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream) {
    if (cols <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, row_idx, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream) {
    if (elems == 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, std::size_t{k_threads}));
    copy_f32_device_kernel<<<grid, k_threads, 0, stream>>>(src, dst, elems);
    CUDA_CHECK(cudaGetLastError());
}

void hc_contract_to_tap(const __nv_bfloat16* hc_state, uint16_t* taps, int tokens, int hidden,
                        int hc_count, int num_taps, int tap_slot, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(hc_state != nullptr && taps != nullptr && hc_count > 0 && num_taps > 0 &&
                     tap_slot >= 0 && tap_slot < num_taps,
                 "qwen4::hc_contract_to_tap: invalid arguments");
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_contract_to_tap_kernel<<<grid, k_threads, 0, stream>>>(
        hc_state, reinterpret_cast<__nv_bfloat16*>(taps), tokens, hidden, hc_count, num_taps,
        tap_slot);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
