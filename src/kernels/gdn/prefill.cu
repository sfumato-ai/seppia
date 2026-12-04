#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"

#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_v_tile = 16;
constexpr int k_threads = 256;

struct alignas(16) PrefillSmem {
    float k[k_chunk][k_head_dim];
    float buf0[k_chunk][k_head_dim];
    float mat[k_chunk][k_chunk + 1];
    float ainv[k_chunk][k_chunk + 1];
    float v[k_chunk][k_v_tile + 1];
    float cg[k_chunk];
    float beta[k_chunk];
    float k_scale[k_chunk];
};

static_assert(sizeof(PrefillSmem) <= 48 * 1024);

__device__ __forceinline__ float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

__device__ __forceinline__ void load_norm_chunk(float (&dst)[k_chunk][k_head_dim],
                                                const __nv_bfloat16* __restrict__ src, int stride,
                                                int hk, int chunk_start, int valid, float eps,
                                                float extra_scale, int hw, int hl) {
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int r = hw + rep * 16;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = detail::load_bf16x4(row + hl * 4);
            const float4 v1 = detail::load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(detail::dot4(v0, v0) + detail::dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            *reinterpret_cast<float4*>(&dst[r][hl * 4]) = scale4(v0, inv);
            *reinterpret_cast<float4*>(&dst[r][64 + hl * 4]) = scale4(v1, inv);
        } else {
            *reinterpret_cast<float4*>(&dst[r][hl * 4]) = zero4;
            *reinterpret_cast<float4*>(&dst[r][64 + hl * 4]) = zero4;
        }
    }
}

template <class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const float* state_in, float* state_out, OutT* __restrict__ out,
                       int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int vc = hw;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_row_base =
        static_cast<std::size_t>(h) * state_head_stride +
        static_cast<std::size_t>(j0 + vc) * k_head_dim;

    float4 s0 = state_in ? *reinterpret_cast<const float4*>(state_in + state_row_base + hl * 4)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = state_in ? *reinterpret_cast<const float4*>(state_in + state_row_base + 64 + hl * 4)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ PrefillSmem smem;

    for (int chunk_start = 0; chunk_start < tokens; chunk_start += k_chunk) {
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;

        if (tid < k_chunk) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + tid) * v_heads + h;
            const float g_val = tid < valid ? g[gh] : 0.0f;
            const float b_val = tid < valid ? beta[gh] : 0.0f;
            float cg = g_val;
#pragma unroll
            for (int off = 1; off < k_chunk; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
                if (lane >= off) cg += prev;
            }
            smem.cg[tid] = cg;
            smem.beta[tid] = b_val;
            smem.k_scale[tid] = b_val * expf(cg);
        }

        load_norm_chunk(smem.k, k, k_stride, hk, chunk_start, valid, eps, 1.0f, hw, hl);

        const int vr0 = tid >> 4;
        const int vc0 = tid & 15;
        const int vr1 = (tid + k_threads) >> 4;
        const int vc1 = (tid + k_threads) & 15;
        const float v_raw0 =
            vr0 < valid
                ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr0) * v_stride +
                                     static_cast<std::size_t>(h) * k_head_dim + j0 + vc0])
                : 0.0f;
        const float v_raw1 =
            vr1 < valid
                ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr1) * v_stride +
                                     static_cast<std::size_t>(h) * k_head_dim + j0 + vc1])
                : 0.0f;
        __syncthreads();

        smem.v[vr0][vc0] = v_raw0 * smem.beta[vr0];
        smem.v[vr1][vc1] = v_raw1 * smem.beta[vr1];

        const int pair_rows[2] = {hw, k_chunk - 1 - hw};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = pair_rows[p];
            const float4 kr0 = *reinterpret_cast<const float4*>(&smem.k[r][hl * 4]);
            const float4 kr1 = *reinterpret_cast<const float4*>(&smem.k[r][64 + hl * 4]);
            const float br = smem.beta[r];
            const float cgr = smem.cg[r];
            for (int j = 0; j < r; ++j) {
                const float4 kj0 = *reinterpret_cast<const float4*>(&smem.k[j][hl * 4]);
                const float4 kj1 = *reinterpret_cast<const float4*>(&smem.k[j][64 + hl * 4]);
                const float dot =
                    half_warp_reduce_sum(detail::dot4(kr0, kj0) + detail::dot4(kr1, kj1));
                if (hl == 0) {
                    smem.mat[r][j] = br * dot * expf(cgr - smem.cg[j]);
                }
            }
        }
        __syncthreads();

        const int inv_cols[4] = {wid, 31 - wid, wid + 8, 23 - wid};
#pragma unroll
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            const int col = inv_cols[c_idx];
            float a_lane = (lane == 0) ? 1.0f : 0.0f;
            const int m = col + lane;
            for (int i = col + 1; i < k_chunk; ++i) {
                const float term = (m < i) ? (smem.mat[i][m] * a_lane) : 0.0f;
                const float sum = warp_reduce_sum(term);
                if (lane == i - col) a_lane = -sum;
            }
            if (m < k_chunk) smem.ainv[m][col] = a_lane;
        }
        __syncthreads();

        const int w_row = tid >> 3;
        const int w_d0 = (tid & 7) * 16;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int d = w_d0 + sub * 4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j <= w_row; ++j) {
                const float coef = smem.ainv[w_row][j] * smem.k_scale[j];
                const float4 kj = *reinterpret_cast<const float4*>(&smem.k[j][d]);
                acc = fma4(kj, coef, acc);
            }
            *reinterpret_cast<float4*>(&smem.buf0[w_row][d]) = acc;
        }

        float u0 = 0.0f;
        for (int j = 0; j <= vr0; ++j) {
            u0 = fmaf(smem.ainv[vr0][j], smem.v[j][vc0], u0);
        }
        float u1 = 0.0f;
        for (int j = 0; j <= vr1; ++j) {
            u1 = fmaf(smem.ainv[vr1][j], smem.v[j][vc1], u1);
        }
        __syncthreads();
        smem.v[vr0][vc0] = u0;
        smem.v[vr1][vc1] = u1;
        __syncthreads();

        for (int t = 0; t < valid; ++t) {
            const float4 w0 = *reinterpret_cast<const float4*>(&smem.buf0[t][hl * 4]);
            const float4 w1 = *reinterpret_cast<const float4*>(&smem.buf0[t][64 + hl * 4]);
            const float pred = half_warp_reduce_sum(detail::dot4(w0, s0) + detail::dot4(w1, s1));
            if (hl == 0) smem.v[t][vc] -= pred;
        }
        for (int t = valid; t < k_chunk; ++t) {
            if (hl == 0) smem.v[t][vc] = 0.0f;
        }
        __syncthreads();

        load_norm_chunk(smem.buf0, q, q_stride, hk, chunk_start, valid, eps, inv_sqrt_d, hw, hl);
        const float g_end = smem.cg[valid - 1];
        if (tid < valid) {
            smem.k_scale[tid] = expf(g_end - smem.cg[tid]);
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = pair_rows[p];
            const float4 qr0 = *reinterpret_cast<const float4*>(&smem.buf0[r][hl * 4]);
            const float4 qr1 = *reinterpret_cast<const float4*>(&smem.buf0[r][64 + hl * 4]);
            const float cgr = smem.cg[r];
            for (int j = 0; j <= r; ++j) {
                const float4 kj0 = *reinterpret_cast<const float4*>(&smem.k[j][hl * 4]);
                const float4 kj1 = *reinterpret_cast<const float4*>(&smem.k[j][64 + hl * 4]);
                const float dot =
                    half_warp_reduce_sum(detail::dot4(qr0, kj0) + detail::dot4(qr1, kj1));
                if (hl == 0) {
                    smem.mat[r][j] = dot * expf(cgr - smem.cg[j]);
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid; ++t) {
            const float4 q0 = *reinterpret_cast<const float4*>(&smem.buf0[t][hl * 4]);
            const float4 q1 = *reinterpret_cast<const float4*>(&smem.buf0[t][64 + hl * 4]);
            const float inter =
                expf(smem.cg[t]) * half_warp_reduce_sum(detail::dot4(q0, s0) + detail::dot4(q1, s1));
            float intra_part = 0.0f;
            if (hl <= t) intra_part = smem.mat[t][hl] * smem.v[hl][vc];
            if (hl + 16 <= t) {
                intra_part = fmaf(smem.mat[t][hl + 16], smem.v[hl + 16][vc], intra_part);
            }
            const float intra = half_warp_reduce_sum(intra_part);
            if (hl == 0) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(chunk_start + t) * v_heads + h) * k_head_dim + j0 +
                    vc;
                detail::store_out<OutT>(out + out_off, inter + intra);
            }
        }

        const float chunk_decay = expf(g_end);
        s0 = scale4(s0, chunk_decay);
        s1 = scale4(s1, chunk_decay);
        for (int t = 0; t < valid; ++t) {
            const float vn = smem.v[t][vc] * smem.k_scale[t];
            const float4 k0 = *reinterpret_cast<const float4*>(&smem.k[t][hl * 4]);
            const float4 k1 = *reinterpret_cast<const float4*>(&smem.k[t][64 + hl * 4]);
            s0 = fma4(k0, vn, s0);
            s1 = fma4(k1, vn, s1);
        }

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    if (state_out) {
        *reinterpret_cast<float4*>(state_out + state_row_base + hl * 4) = s0;
        *reinterpret_cast<float4*>(state_out + state_row_base + 64 + hl * 4) = s1;
    }
}

template <class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    OutT* out, int tokens, cudaStream_t stream) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    if (!g || !beta) {
        throw std::invalid_argument("gdn::prefill: null g or beta pointer");
    }
    if (shape.head_dim != k_head_dim) {
        recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out,
                       out, tokens, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    if (shape.head_map == HeadMap::tiled) {
        prefill_chunk32_kernel<OutT, true><<<grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    } else {
        prefill_chunk32_kernel<OutT, false><<<grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream) {
    launch_prefill<float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                          state_out, out, tokens, stream);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream) {
    launch_prefill<__nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream);
}

}  // namespace seppia::kernels::gdn
