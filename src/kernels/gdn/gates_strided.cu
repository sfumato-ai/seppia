#include "kernels/gdn/gdn.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/common/numerics.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_threads = 256;

using seppia::kernels::sigmoid_f32;
using seppia::kernels::softplus_f32;

__global__ void __launch_bounds__(k_threads)
gdn_compute_gates_strided_kernel(const __nv_bfloat16* __restrict__ ba, int ba_row_stride,
                                 const float* __restrict__ a_log,
                                 const float* __restrict__ dt_bias, int total, int v_heads,
                                 bool a_is_neg_exp, float* __restrict__ g_out,
                                 float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int t = idx / v_heads;
    const int h = idx - t * v_heads;
    const std::size_t row = static_cast<std::size_t>(t) * ba_row_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(ba[row + v_heads + h]) + dt_bias[h];
    g_out[idx] = neg_a * softplus_f32(a_val);
    beta_out[idx] = sigmoid_f32(__bfloat162float(ba[row + h]));
}

}  // namespace

void compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                           const float* dt_bias, int tokens, int v_heads, float* g_out,
                           float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(ba != nullptr && a_log != nullptr && dt_bias != nullptr && g_out != nullptr &&
                     beta_out != nullptr && v_heads > 0 && ba_row_stride >= 2 * v_heads,
                 "kernels::gdn::compute_gates_strided: invalid arguments");
    const int total = tokens * v_heads;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    gdn_compute_gates_strided_kernel<<<grid, k_threads, 0, stream>>>(
        ba, ba_row_stride, a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::gdn
