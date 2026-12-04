#include "models/inkling2/kernels/draft/draft.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "models/inkling2/kernels/draft/device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_residual_threads = 256;
constexpr int k_residual_per_thread = 4;
static_assert(k_residual_threads * k_residual_per_thread == k_residual_span);

__host__ __device__ __forceinline__ int residual_blocks(int vocab_elems) {
    return (vocab_elems + k_residual_span - 1) / k_residual_span;
}

__global__ void greedy_accept_kernel(const int32_t* __restrict__ target_tokens,
                                     const int32_t* __restrict__ draft_tokens, int num_drafts,
                                     AcceptResult* __restrict__ out) {
    int acc = 0;
    while (acc < num_drafts && draft_tokens[acc] == target_tokens[acc]) ++acc;
    out->accepted = acc;
    out->next = target_tokens[acc];
}

__device__ __forceinline__ float draft_prob(const float* draft_logits, int logits_stride_elems,
                                            int row, int token, float temperature,
                                            const float* qstats) {
    const float s =
        __fdiv_rn(draft_logits[std::size_t(row) * logits_stride_elems + token], temperature);
    return __fdiv_rn(expf(__fsub_rn(s, qstats[2 * row])), qstats[2 * row + 1]);
}

__global__ void __launch_bounds__(k_residual_threads)
    residual_kernel(const float* target_probs, const float* draft_logits, int vocab_elems,
                    int logits_stride_elems, const int32_t* draft_tokens, int num_drafts,
                    float temperature, const float* qstats, const float* uniforms, float* ws,
                    float* residual_out, AcceptResult* out) {
    __shared__ int sh_acc;
    __shared__ float scratch[33];
    pdl_trigger();
    pdl_wait();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (; acc < num_drafts; ++acc) {
            const int d = draft_tokens[acc];
            const float qd = draft_prob(draft_logits, logits_stride_elems, acc, d, temperature, qstats);
            const float pd = target_probs[std::size_t(acc) * logits_stride_elems + d];
            if (!(__fmul_rn(uniforms[acc], qd) < pd)) break;
        }
        sh_acc = acc;
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();
    const int a = sh_acc;
    const float* pa = target_probs + std::size_t(a) * logits_stride_elems;
    float sum = 0.0f;
    const int x0 = blockIdx.x * k_residual_span;
#pragma unroll
    for (int j = 0; j < k_residual_per_thread; ++j) {
        const int x = x0 + j * k_residual_threads + threadIdx.x;
        if (x >= vocab_elems) break;
        const float w =
            a < num_drafts
                ? fmaxf(__fsub_rn(pa[x], draft_prob(draft_logits, logits_stride_elems, a, x,
                                                    temperature, qstats)),
                        0.0f)
                : pa[x];
        residual_out[x] = w;
        sum += w;
    }
    sum = block_reduce_sum(sum, scratch);
    if (threadIdx.x == 0) ws[blockIdx.x] = sum;
}

__global__ void __launch_bounds__(k_residual_threads)
    residual_fallback_kernel(const float* target_probs, int vocab_elems, int logits_stride_elems,
                             const float* ws, float* residual_out, const AcceptResult* out) {
    __shared__ float scratch[33];
    pdl_trigger();
    pdl_wait();
    float sum = 0.0f;
    const int num_blocks = residual_blocks(vocab_elems);
    for (int b = threadIdx.x; b < num_blocks; b += k_residual_threads) sum += ws[b];
    if (block_reduce_sum(sum, scratch) > 0.0f) return;
    const float* pa = target_probs + std::size_t(out->accepted) * logits_stride_elems;
    const int x0 = blockIdx.x * k_residual_span;
#pragma unroll
    for (int j = 0; j < k_residual_per_thread; ++j) {
        const int x = x0 + j * k_residual_threads + threadIdx.x;
        if (x < vocab_elems) residual_out[x] = pa[x];
    }
}

}  // namespace

void greedy_accept(const int32_t* target_tokens, const int32_t* draft_tokens, int num_drafts,
                   AcceptResult* out, Stream stream) {
    SEPPIA_CHECK(num_drafts >= 0 && num_drafts <= k_gamma,
                 "draft::greedy_accept: num_drafts must be in 0..7");
    SEPPIA_CHECK(target_tokens != nullptr && out != nullptr &&
                     (num_drafts == 0 || draft_tokens != nullptr),
                 "draft::greedy_accept: null pointer");
    greedy_accept_kernel<<<1, 1, 0, stream>>>(target_tokens, draft_tokens, num_drafts, out);
    CUDA_CHECK(cudaGetLastError());
}

void sampled_accept(const float* target_probs, const float* draft_logits, int vocab_elems,
                    int logits_stride_elems, const int32_t* draft_tokens, int num_drafts,
                    float temperature, const float* qstats, const float* uniforms,
                    float* accept_scratch, float* residual_out, AcceptResult* out, Stream stream,
                    bool enable_pdl) {
    SEPPIA_CHECK(num_drafts >= 1 && num_drafts <= k_gamma,
                 "draft::sampled_accept: num_drafts must be in 1..7");
    SEPPIA_CHECK(temperature > 0.0f, "draft::sampled_accept: temperature must be positive");
    SEPPIA_CHECK(vocab_elems > 0 && logits_stride_elems >= vocab_elems &&
                     (logits_stride_elems % 4) == 0,
                 "draft::sampled_accept: logits_stride_elems must be >= vocab_elems and 16B-aligned (% 4 == 0)");
    require_aligned16(target_probs, "draft::sampled_accept: target_probs must be 16B-aligned");
    require_aligned16(draft_logits, "draft::sampled_accept: draft_logits must be 16B-aligned");
    require_aligned16(residual_out, "draft::sampled_accept: residual_out must be 16B-aligned");
    SEPPIA_CHECK(draft_tokens != nullptr && qstats != nullptr && uniforms != nullptr &&
                     accept_scratch != nullptr && out != nullptr,
                 "draft::sampled_accept: null pointer");

    const dim3 blocks(residual_blocks(vocab_elems));
    launch_pdl(residual_kernel, blocks, dim3(k_residual_threads), stream, enable_pdl, target_probs,
               draft_logits, vocab_elems, logits_stride_elems, draft_tokens, num_drafts,
               temperature, qstats, uniforms, accept_scratch, residual_out, out);
    launch_pdl(residual_fallback_kernel, blocks, dim3(k_residual_threads), stream, enable_pdl,
               target_probs, vocab_elems, logits_stride_elems,
               static_cast<const float*>(accept_scratch), residual_out,
               static_cast<const AcceptResult*>(out));
}

}  // namespace seppia::kernels::draft
