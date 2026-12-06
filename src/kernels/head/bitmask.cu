#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace seppia::kernels::head {
namespace {

constexpr int k_bitmask_block_threads = 256;
constexpr int k_bitmask_warps_per_block = k_bitmask_block_threads / 32;

__global__ void __launch_bounds__(k_bitmask_block_threads)
apply_bitmask_kernel(float* __restrict__ logits, const uint32_t* __restrict__ bitmask, int vocab,
                     int64_t logits_stride_elems, int bitmask_stride_words) {
    const int row = static_cast<int>(blockIdx.y);
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int word_idx = static_cast<int>(blockIdx.x) * k_bitmask_warps_per_block + warp_in_block;
    const int base_token = word_idx << 5;
    if (base_token >= vocab) return;

    const uint32_t word = bitmask[static_cast<int64_t>(row) * bitmask_stride_words + word_idx];
    if (word == 0xFFFFFFFFu) return;

    const int token = base_token + lane;
    if (token < vocab && ((word >> lane) & 1u) == 0u) {
        logits[static_cast<int64_t>(row) * logits_stride_elems + token] = -CUDART_INF_F;
    }
}

}  // namespace

void apply_bitmask(float* logits, const uint32_t* bitmask, int rows, int vocab,
                   int64_t logits_stride_elems, int bitmask_stride_words, Stream stream) {
    SEPPIA_CHECK(logits != nullptr && bitmask != nullptr, "head::apply_bitmask: null pointer");
    SEPPIA_CHECK(rows > 0 && vocab > 0, "head::apply_bitmask: rows and vocab must be positive");
    SEPPIA_CHECK(logits_stride_elems >= vocab, "head::apply_bitmask: logits_stride_elems < vocab");
    const int words = bitmask_words(vocab);
    SEPPIA_CHECK(bitmask_stride_words >= words,
                 "head::apply_bitmask: bitmask_stride_words < ceil(vocab/32)");

    const int grid_x = math::ceil_div(words, k_bitmask_warps_per_block);
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(rows));
    apply_bitmask_kernel<<<grid, k_bitmask_block_threads, 0, stream>>>(
        logits, bitmask, vocab, logits_stride_elems, bitmask_stride_words);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
