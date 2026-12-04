#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_warps = 8;
constexpr int k_threads = k_warps * 32;

template <class T>
__device__ __forceinline__ float4 load4_f32(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        return detail::load_bf16x4(p);
    }
}

template <class ActT, class WeightT>
__global__ void __launch_bounds__(k_threads)
rms_norm_gated_sigmoid_128_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                  const WeightT* __restrict__ weight, int rows, float eps,
                                  __nv_bfloat16* __restrict__ out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps + wid;
    if (row >= rows) return;

    const std::size_t off = static_cast<std::size_t>(row) * 128 + static_cast<std::size_t>(lane) * 4;
    const float4 xv = load4_f32(x + off);
    const float ss = warp_reduce_sum(detail::dot4(xv, xv));
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 zv = detail::load_bf16x4(z + off);
    const float4 wv = load4_f32(weight + static_cast<std::size_t>(lane) * 4);

    const float4 yv = make_float4(xv.x * inv * wv.x * detail::sigmoid_f32(zv.x),
                                  xv.y * inv * wv.y * detail::sigmoid_f32(zv.y),
                                  xv.z * inv * wv.z * detail::sigmoid_f32(zv.z),
                                  xv.w * inv * wv.w * detail::sigmoid_f32(zv.w));
    detail::store_bf16x4(out + off, yv);
}

template <class ActT, class WeightT>
__global__ void __launch_bounds__(k_threads)
rms_norm_gated_sigmoid_generic_kernel(const ActT* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ z,
                                      const WeightT* __restrict__ weight, int rows, int head_dim,
                                      float eps, __nv_bfloat16* __restrict__ out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps + wid;
    if (row >= rows) return;

    const std::size_t base = static_cast<std::size_t>(row) * head_dim;
    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = detail::to_f32(x[base + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);

    for (int d = lane; d < head_dim; d += 32) {
        const float v = detail::to_f32(x[base + d]) * inv * detail::to_f32(weight[d]) *
                        detail::sigmoid_f32(__bfloat162float(z[base + d]));
        out[base + d] = __float2bfloat16_rn(v);
    }
}

template <class ActT, class WeightT>
void launch_rms_norm_gated_sigmoid(const ActT* x, const __nv_bfloat16* z, const WeightT* weight,
                                   int rows, int head_dim, float eps, __nv_bfloat16* out,
                                   cudaStream_t stream) {
    if (rows < 0 || head_dim <= 0) {
        throw std::invalid_argument("gdn::rms_norm_gated_sigmoid: invalid rows or head_dim");
    }
    if (rows == 0) return;
    if (!x || !z || !weight || !out) {
        throw std::invalid_argument("gdn::rms_norm_gated_sigmoid: null pointer");
    }
    const int blocks = math::ceil_div(rows, k_warps);
    if (head_dim == 128) {
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT>
            <<<blocks, k_threads, 0, stream>>>(x, z, weight, rows, eps, out);
    } else {
        rms_norm_gated_sigmoid_generic_kernel<ActT, WeightT>
            <<<blocks, k_threads, 0, stream>>>(x, z, weight, rows, head_dim, eps, out);
    }
    CUDA_CHECK(cudaGetLastError());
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

}  // namespace seppia::kernels::gdn
