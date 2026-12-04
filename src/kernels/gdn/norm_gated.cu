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

template <class ActT, class WeightT, bool EmitQ8>
__global__ void __launch_bounds__(k_threads)
rms_norm_gated_sigmoid_128_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                  const WeightT* __restrict__ weight, int rows, float eps,
                                  __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs,
                                  float2* __restrict__ q8_ds) {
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
    if constexpr (!EmitQ8) {
        (void)q8_qs;
        (void)q8_ds;
        detail::store_bf16x4(out + off, yv);
    } else {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv.x, yv.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv.z, yv.w);
        auto* dst2 = reinterpret_cast<__nv_bfloat162*>(out + off);
        dst2[0] = p0;
        dst2[1] = p1;
        const float f0 = __low2float(p0), f1 = __high2float(p0);
        const float f2 = __low2float(p1), f3 = __high2float(p1);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
        const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
        const int32_t packed = static_cast<int32_t>(
            (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
            ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
            ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
        const std::size_t blk = static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(lane >> 3);
        const int sub8 = lane & 7;
        q8_qs[blk * 8 + sub8] = packed;
        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        if (sub8 == 0) q8_ds[blk] = make_float2(d, d * static_cast<float>(qsum));
    }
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
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT, false>
            <<<blocks, k_threads, 0, stream>>>(x, z, weight, rows, eps, out, nullptr, nullptr);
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

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    if (rows < 0 || head_dim <= 0) {
        throw std::invalid_argument("gdn::rms_norm_gated_sigmoid_q8: invalid rows or head_dim");
    }
    if (rows == 0) return false;
    if (!x || !z || !weight || !out) {
        throw std::invalid_argument("gdn::rms_norm_gated_sigmoid_q8: null pointer");
    }
    if (head_dim == 128 && q8_qs != nullptr && q8_ds != nullptr) {
        const int blocks = math::ceil_div(rows, k_warps);
        rms_norm_gated_sigmoid_128_kernel<__nv_bfloat16, float, true>
            <<<blocks, k_threads, 0, stream>>>(x, z, weight, rows, eps, out, q8_qs,
                                               reinterpret_cast<float2*>(q8_ds));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, float>(x, z, weight, rows, head_dim, eps, out,
                                                        stream);
    return false;
}

}  // namespace seppia::kernels::gdn
