#include "cuda/check.h"
#include "core/check.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::head {
namespace {

constexpr int k_count_threads = 128;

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

}
