#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::head {
namespace {

constexpr int k_penalty_threads = 256;
constexpr int k_bias_threads = 128;
constexpr int k_count_threads = 128;

__device__ __forceinline__ float penalize_logit(float z, int count, float presence, float frequency,
                                                float repeat) {
    if (repeat != 1.0f) {
        z = z > 0.0f ? (z / repeat) : (z * repeat);
    }
    if (frequency != 0.0f) {
        z -= frequency * static_cast<float>(count);
    }
    if (presence != 0.0f) {
        z -= presence;
    }
    return z;
}

__global__ void __launch_bounds__(k_penalty_threads)
apply_penalties_kernel(float* __restrict__ logits, const uint32_t* __restrict__ counts,
                       const int32_t* __restrict__ draft_tokens, int rows, int vocab,
                       int64_t logits_stride_elems, float presence, float frequency, float repeat) {
    const int v = static_cast<int>(blockIdx.x) * k_penalty_threads + static_cast<int>(threadIdx.x);
    if (v >= vocab) return;

    int c = static_cast<int>(counts[v]);
    if (rows == 1) {
        if (c > 0) {
            logits[v] = penalize_logit(logits[v], c, presence, frequency, repeat);
        }
        return;
    }

    bool any_draft_match = false;
    if (draft_tokens != nullptr) {
        for (int j = 0; j < rows - 1; ++j) {
            if (__ldg(&draft_tokens[j]) == v) {
                any_draft_match = true;
                break;
            }
        }
    }
    if (c == 0 && !any_draft_match) return;

    for (int r = 0; r < rows; ++r) {
        if (r > 0 && draft_tokens != nullptr && __ldg(&draft_tokens[r - 1]) == v) {
            ++c;
        }
        if (c > 0) {
            float* cell = logits + static_cast<int64_t>(r) * logits_stride_elems + v;
            *cell = penalize_logit(*cell, c, presence, frequency, repeat);
        }
    }
}

__global__ void __launch_bounds__(k_bias_threads)
apply_logit_bias_kernel(float* __restrict__ logits, const int32_t* __restrict__ bias_ids,
                        const float* __restrict__ bias_vals, int num_biases, int rows, int vocab,
                        int64_t logits_stride_elems) {
    const int idx = static_cast<int>(blockIdx.x) * k_bias_threads + static_cast<int>(threadIdx.x);
    if (idx >= num_biases) return;

    const int32_t token_id = bias_ids[idx];
    if (token_id < 0 || token_id >= vocab) return;
    const float bias = bias_vals[idx];
    if (bias == 0.0f) return;

    for (int r = 0; r < rows; ++r) {
        atomicAdd(logits + static_cast<int64_t>(r) * logits_stride_elems + token_id, bias);
    }
}

__global__ void __launch_bounds__(k_count_threads)
update_token_counts_kernel(uint32_t* __restrict__ counts, const int32_t* __restrict__ tokens,
                           int count_tokens, int delta, int vocab) {
    const int idx = static_cast<int>(blockIdx.x) * k_count_threads + static_cast<int>(threadIdx.x);
    if (idx >= count_tokens) return;

    const int32_t token_id = tokens[idx];
    if (token_id < 0 || token_id >= vocab) return;

    if (delta > 0) {
        atomicAdd(&counts[token_id], static_cast<uint32_t>(delta));
        return;
    }
    const uint32_t dec = static_cast<uint32_t>(-delta);
    uint32_t old = counts[token_id];
    while (old > 0u) {
        const uint32_t next = old > dec ? (old - dec) : 0u;
        const uint32_t prev = atomicCAS(&counts[token_id], old, next);
        if (prev == old) break;
        old = prev;
    }
}

}  // namespace

void apply_penalties(float* logits, const uint32_t* counts, const int32_t* draft_tokens, int rows,
                     int vocab, int64_t logits_stride_elems, const PenaltyParams& params,
                     Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::apply_penalties: invalid dimensions");
    SEPPIA_CHECK(params.repeat > 0.0f, "head::apply_penalties: repeat must be > 0");
    if (rows == 0) return;
    if (params.presence == 0.0f && params.frequency == 0.0f && params.repeat == 1.0f) return;
    SEPPIA_CHECK(logits != nullptr && counts != nullptr, "head::apply_penalties: null pointer");

    const int blocks = math::ceil_div(vocab, k_penalty_threads);
    apply_penalties_kernel<<<static_cast<unsigned>(blocks), k_penalty_threads, 0, stream>>>(
        logits, counts, draft_tokens, rows, vocab, logits_stride_elems, params.presence,
        params.frequency, params.repeat);
    CUDA_CHECK(cudaGetLastError());
}

void apply_logit_bias(float* logits, const int32_t* bias_ids, const float* bias_vals,
                      int num_biases, int rows, int vocab, int64_t logits_stride_elems,
                      Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab && num_biases >= 0,
                 "head::apply_logit_bias: invalid dimensions");
    if (rows == 0 || num_biases == 0) return;
    SEPPIA_CHECK(logits != nullptr && bias_ids != nullptr && bias_vals != nullptr,
                 "head::apply_logit_bias: null pointer");

    const int blocks = math::ceil_div(num_biases, k_bias_threads);
    apply_logit_bias_kernel<<<static_cast<unsigned>(blocks), k_bias_threads, 0, stream>>>(
        logits, bias_ids, bias_vals, num_biases, rows, vocab, logits_stride_elems);
    CUDA_CHECK(cudaGetLastError());
}

void update_token_counts(uint32_t* counts, const int32_t* tokens, int count_tokens, int delta,
                         int vocab, Stream stream) {
    SEPPIA_CHECK(count_tokens >= 0 && vocab > 0, "head::update_token_counts: invalid dimensions");
    if (count_tokens == 0 || delta == 0) return;
    SEPPIA_CHECK(counts != nullptr && tokens != nullptr,
                 "head::update_token_counts: null pointer");

    const int blocks = math::ceil_div(count_tokens, k_count_threads);
    update_token_counts_kernel<<<static_cast<unsigned>(blocks), k_count_threads, 0, stream>>>(
        counts, tokens, count_tokens, delta, vocab);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
