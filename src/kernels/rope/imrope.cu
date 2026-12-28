#include "kernels/rope/rope.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/common/norm_rope.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::rope {
namespace {

constexpr int k_threads = 256;

__global__ void __launch_bounds__(k_threads)
imrope_neox_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                        const int32_t* __restrict__ mrope_thw, int q_heads, int total_heads,
                        int head_dim, int half_dim, double neg_2_log2_theta_over_d) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total_heads * half_dim) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const int32_t pos = mrope_thw[static_cast<std::size_t>(token) * 3 + (pair % 3)];

    float s = 0.0f;
    float c = 0.0f;
    seppia::kernels::detail::rope_sincos_cody_waite(pair, pos, neg_2_log2_theta_over_d, s, c);

    __nv_bfloat16* vec =
        (head < q_heads)
            ? (q + (static_cast<std::size_t>(token) * q_heads + head) * head_dim)
            : (k + (static_cast<std::size_t>(token) * (total_heads - q_heads) + (head - q_heads)) *
                       head_dim);
    const float x0 = __bfloat162float(vec[pair]);
    const float x1 = __bfloat162float(vec[pair + half_dim]);
    vec[pair] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

}  // namespace

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(q != nullptr && mrope_thw != nullptr && q_heads > 0 && head_dim > 0 &&
                     rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
                     rope_theta > 1.0f,
                 "kernels::rope::apply_imrope_neox_bf16: invalid arguments");
    const int active_kv = k != nullptr ? kv_heads : 0;
    const int half_dim = rotary_dim / 2;
    const int total_heads = q_heads + active_kv;
    const double neg_2_log2_theta_over_d =
        -2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim);
    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * half_dim, std::size_t{k_threads}));
    const dim3 grid(static_cast<unsigned>(tokens), blocks_y);
    imrope_neox_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        q, k, mrope_thw, q_heads, total_heads, head_dim, half_dim, neg_2_log2_theta_over_d);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::rope
