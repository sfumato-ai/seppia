#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

namespace seppia::kernels::gdn {
namespace {

constexpr int k_small_warps = 1;
constexpr int k_large_warps = 8;
constexpr int k_small_max_rows = 512;

template <class ActT, class WeightT, bool k_emit_q8, int k_warps_cta, bool k_strided>
__global__ void __launch_bounds__(k_warps_cta * 32)
rms_norm_gated_sigmoid_128_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                  int z_row_stride, const WeightT* __restrict__ weight, int rows,
                                  int v_heads, float eps, __nv_bfloat16* __restrict__ out,
                                  int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps_cta + wid;
    if (row >= rows) return;

    const std::size_t x_off = static_cast<std::size_t>(row) * 128;
    std::size_t z_off = x_off;
    if constexpr (k_strided) {
        const int tok = row / v_heads;
        const int head = row - tok * v_heads;
        z_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(z_row_stride) +
                static_cast<std::size_t>(head) * 128;
    } else {
        (void)z_row_stride;
        (void)v_heads;
    }
    detail::rms_norm_gated_128_warp<ActT, WeightT, k_emit_q8>(
        x + x_off, z + z_off, weight, row, eps, out + x_off, q8_qs, q8_ds, lane);
}

template <class ActT, class WeightT, int k_warps_cta, bool k_strided>
__global__ void __launch_bounds__(k_warps_cta * 32)
rms_norm_gated_sigmoid_generic_kernel(const ActT* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ z, int z_row_stride,
                                      const WeightT* __restrict__ weight, int rows, int v_heads,
                                      int head_dim, float eps, __nv_bfloat16* __restrict__ out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps_cta + wid;
    if (row >= rows) return;

    const std::size_t x_base = static_cast<std::size_t>(row) * head_dim;
    std::size_t z_base = x_base;
    if constexpr (k_strided) {
        const int tok = row / v_heads;
        const int head = row - tok * v_heads;
        z_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(z_row_stride) +
                 static_cast<std::size_t>(head) * head_dim;
    } else {
        (void)z_row_stride;
        (void)v_heads;
    }

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = to_f32(x[x_base + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);

    for (int d = lane; d < head_dim; d += 32) {
        const float v = to_f32(x[x_base + d]) * inv * to_f32(weight[d]) *
                        sigmoid_f32(__bfloat162float(z[z_base + d]));
        out[x_base + d] = __float2bfloat16_rn(v);
    }
}

template <class ActT, class WeightT, bool k_emit_q8, bool k_strided>
void launch_128(const ActT* x, const __nv_bfloat16* z, int z_row_stride, const WeightT* weight,
                int rows, int v_heads, float eps, __nv_bfloat16* out, int32_t* q8_qs,
                float2* q8_ds, cudaStream_t stream) {
    if (rows <= k_small_max_rows) {
        const int blocks = math::ceil_div(rows, k_small_warps);
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT, k_emit_q8, k_small_warps, k_strided>
            <<<blocks, k_small_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        eps, out, q8_qs, q8_ds);
    } else {
        const int blocks = math::ceil_div(rows, k_large_warps);
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT, k_emit_q8, k_large_warps, k_strided>
            <<<blocks, k_large_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        eps, out, q8_qs, q8_ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class ActT, class WeightT, bool k_strided>
void launch_generic(const ActT* x, const __nv_bfloat16* z, int z_row_stride, const WeightT* weight,
                    int rows, int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                    cudaStream_t stream) {
    if (rows <= k_small_max_rows) {
        const int blocks = math::ceil_div(rows, k_small_warps);
        rms_norm_gated_sigmoid_generic_kernel<ActT, WeightT, k_small_warps, k_strided>
            <<<blocks, k_small_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        head_dim, eps, out);
    } else {
        const int blocks = math::ceil_div(rows, k_large_warps);
        rms_norm_gated_sigmoid_generic_kernel<ActT, WeightT, k_large_warps, k_strided>
            <<<blocks, k_large_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        head_dim, eps, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class ActT, class WeightT>
void launch_rms_norm_gated_sigmoid(const ActT* x, const __nv_bfloat16* z, const WeightT* weight,
                                   int rows, int head_dim, float eps, __nv_bfloat16* out,
                                   cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0,
                 "gdn::rms_norm_gated_sigmoid: invalid rows or head_dim");
    if (rows == 0) return;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid: null pointer");
    if (head_dim == 128) {
        launch_128<ActT, WeightT, false, false>(x, z, 0, weight, rows, 0, eps, out, nullptr,
                                                nullptr, stream);
    } else {
        launch_generic<ActT, WeightT, false>(x, z, 0, weight, rows, 0, head_dim, eps, out, stream);
    }
}

}  // namespace

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const float* weight, int rows,
                            int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream) {
    launch_rms_norm_gated_sigmoid<float, float>(x, z, weight, rows, head_dim, eps, out, stream);
}

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const __nv_bfloat16* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream) {
    launch_rms_norm_gated_sigmoid<float, __nv_bfloat16>(x, z, weight, rows, head_dim, eps, out,
                                                        stream);
}

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream) {
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, float>(x, z, weight, rows, head_dim, eps, out,
                                                        stream);
}

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z,
                            const __nv_bfloat16* weight, int rows, int head_dim, float eps,
                            __nv_bfloat16* out, cudaStream_t stream) {
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, __nv_bfloat16>(x, z, weight, rows, head_dim, eps,
                                                                out, stream);
}

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0,
                 "gdn::rms_norm_gated_sigmoid_q8: invalid rows or head_dim");
    if (rows == 0) return false;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_q8: null pointer");
    if (head_dim == 128 && q8_qs != nullptr && q8_ds != nullptr) {
        launch_128<__nv_bfloat16, float, true, false>(x, z, 0, weight, rows, 0, eps, out, q8_qs,
                                                      reinterpret_cast<float2*>(q8_ds), stream);
        return true;
    }
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, float>(x, z, weight, rows, head_dim, eps, out,
                                                        stream);
    return false;
}

void rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                    int z_row_stride, const float* weight, int tokens, int v_heads,
                                    int head_dim, float eps, __nv_bfloat16* out,
                                    cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0 && v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "gdn::rms_norm_gated_sigmoid_strided: invalid arguments");
    if (tokens == 0) return;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_strided: null pointer");
    const int rows = tokens * v_heads;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                         ((z_row_stride & 3) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u);
    if (head_dim == 128 && aligned) {
        launch_128<__nv_bfloat16, float, false, true>(x, z, z_row_stride, weight, rows, v_heads,
                                                      eps, out, nullptr, nullptr, stream);
    } else {
        launch_generic<__nv_bfloat16, float, true>(x, z, z_row_stride, weight, rows, v_heads,
                                                   head_dim, eps, out, stream);
    }
}

bool rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                       int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0 && v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "gdn::rms_norm_gated_sigmoid_strided_q8: invalid arguments");
    if (tokens == 0) return false;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_strided_q8: null pointer");
    const int rows = tokens * v_heads;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                         ((z_row_stride & 3) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u);
    if (head_dim == 128 && aligned && q8_qs != nullptr && q8_ds != nullptr) {
        launch_128<__nv_bfloat16, float, true, true>(x, z, z_row_stride, weight, rows, v_heads, eps,
                                                     out, q8_qs, reinterpret_cast<float2*>(q8_ds),
                                                     stream);
        return true;
    }
    rms_norm_gated_sigmoid_strided(x, z, z_row_stride, weight, tokens, v_heads, head_dim, eps, out,
                                   stream);
    return false;
}

}  // namespace seppia::kernels::gdn
