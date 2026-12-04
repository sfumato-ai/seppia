#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_threads = 256;
constexpr int k_prefill_tile_t = 32;
constexpr int k_decode_max_tokens = 16;

template <class WeightT, int k_conv>
__device__ __forceinline__ void load_weights(const WeightT* __restrict__ weight, int c,
                                             float (&w)[k_conv]) {
    if constexpr (k_conv == 4 && std::is_same_v<WeightT, float>) {
        const float4 v = *reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else if constexpr (k_conv == 4 && std::is_same_v<WeightT, __nv_bfloat16>) {
        const float4 v = detail::load_bf16x4(weight + static_cast<std::size_t>(c) * 4);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else {
        const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) {
            w[j] = detail::to_f32(weight[base + j]);
        }
    }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_threads)
conv1d_decode_kernel(const __nv_bfloat16* __restrict__ x, const WeightT* __restrict__ weight,
                     const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                     float* __restrict__ state_snapshots, int tokens, int channels,
                     int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    float hist[k_conv - 1];
    float commit_hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const float v = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
        hist[j] = v;
        commit_hist[j] = v;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[idx] = __float2bfloat16_rn(detail::silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;

        if (state_snapshots) {
            const std::size_t snap_base =
                static_cast<std::size_t>(t) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                state_snapshots[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
        if (t + 1 == eff_commit) {
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                commit_hist[j] = hist[j];
            }
        }
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state_out[static_cast<std::size_t>(j) * channels + c] = commit_hist[j];
        }
    }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_threads)
conv1d_prefill_kernel(const __nv_bfloat16* __restrict__ x, const WeightT* __restrict__ weight,
                      const float* __restrict__ state_in, __nv_bfloat16* __restrict__ out,
                      int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_prefill_tile_t;
    const int t_end = t_base + k_prefill_tile_t < tokens ? t_base + k_prefill_tile_t : tokens;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * channels + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        out[idx] = __float2bfloat16_rn(detail::silu_f32(acc));

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
conv1d_state_epilogue_kernel(const __nv_bfloat16* __restrict__ x, const float* state_in,
                             float* state_out, int channels, int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = eff_commit - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            next_s[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            next_s[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * channels + c]);
        }
    }

#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

template <class WeightT, int k_conv>
void launch_conv1d_k(const __nv_bfloat16* x, const WeightT* weight, const float* state_in,
                     float* state_out, __nv_bfloat16* out, int tokens, int channels,
                     cudaStream_t stream, float* state_snapshots, int eff_commit) {
    const int grid_c = math::ceil_div(channels, k_threads);
    if (tokens <= k_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {
        conv1d_decode_kernel<WeightT, k_conv><<<grid_c, k_threads, 0, stream>>>(
            x, weight, state_in, state_out, out, state_snapshots, tokens, channels, eff_commit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_prefill_tile_t)));
    conv1d_prefill_kernel<WeightT, k_conv><<<grid, k_threads, 0, stream>>>(
        x, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());

    if (state_out) {
        conv1d_state_epilogue_kernel<k_conv><<<grid_c, k_threads, 0, stream>>>(
            x, state_in, state_out, channels, eff_commit);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class WeightT>
void launch_conv1d(const __nv_bfloat16* x, const WeightT* weight, const float* state_in,
                   float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                   cudaStream_t stream, float* state_snapshots, int commit_tokens) {
    if (tokens < 0 || channels <= 0) {
        throw std::invalid_argument("gdn::conv1d_silu: invalid tokens or channels");
    }
    if (conv_k < 2 || conv_k > 4) {
        throw std::invalid_argument("gdn::conv1d_silu: conv_k must be in [2, 4]");
    }
    if (commit_tokens > tokens) {
        throw std::invalid_argument("gdn::conv1d_silu: commit_tokens exceeds tokens");
    }
    if (tokens == 0) return;
    if (!x || !weight) {
        throw std::invalid_argument("gdn::conv1d_silu: null x or weight pointer");
    }
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    switch (conv_k) {
        case 2:
            launch_conv1d_k<WeightT, 2>(x, weight, state_in, state_out, out, tokens, channels,
                                        stream, state_snapshots, eff_commit);
            break;
        case 3:
            launch_conv1d_k<WeightT, 3>(x, weight, state_in, state_out, out, tokens, channels,
                                        stream, state_snapshots, eff_commit);
            break;
        case 4:
            launch_conv1d_k<WeightT, 4>(x, weight, state_in, state_out, out, tokens, channels,
                                        stream, state_snapshots, eff_commit);
            break;
    }
}

}  // namespace

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens) {
    launch_conv1d<float>(x, weight, state_in, state_out, out, tokens, channels, conv_k, stream,
                         state_snapshots, commit_tokens);
}

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens) {
    launch_conv1d<__nv_bfloat16>(x, weight, state_in, state_out, out, tokens, channels, conv_k,
                                 stream, state_snapshots, commit_tokens);
}

}  // namespace seppia::kernels::gdn
