#include "kernels/norm/norm.h"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::norm {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }

template <class T>
__device__ __forceinline__ T from_f32(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
  else return __float2half_rn(v);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
  if (lane == 0) shared[wid] = val;
  __syncthreads();
  if (wid == 0) {
    float total = (lane < (block_threads / warp_size)) ? shared[lane] : 0.f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
    if (lane == 0) shared[0] = total;
  }
  __syncthreads();
  return shared[0];
}

template <class ActT, class WeightT, bool CenterMean>
__global__ void __launch_bounds__(block_threads)
row_norm_kernel(const ActT* x, const WeightT* __restrict__ weight, const WeightT* __restrict__ bias,
                int rows, int cols, float eps, ActT* out) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const ActT* xr = x + std::size_t(row) * cols;
  ActT* yr = out + std::size_t(row) * cols;
  __shared__ float shared[block_threads / warp_size];

  float mean = 0.f;
  if constexpr (CenterMean) {
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += block_threads) sum += to_f32(xr[c]);
    mean = block_reduce_sum(sum, shared) / float(cols);
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float d = to_f32(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(block_reduce_sum(ss, shared) / float(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += block_threads) {
    const float w = weight ? to_f32(weight[c]) : 1.f;
    if constexpr (CenterMean) {
      const float b = bias ? to_f32(bias[c]) : 0.f;
      yr[c] = from_f32<ActT>(fmaf((to_f32(xr[c]) - mean) * inv, w, b));
    } else {
      yr[c] = from_f32<ActT>(to_f32(xr[c]) * inv * w);
    }
  }
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void __launch_bounds__(block_threads)
add_inplace_bf16_vec2_kernel(__nv_bfloat162* __restrict__ dst, const __nv_bfloat162* __restrict__ src,
                             std::size_t pairs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= pairs) return;
  const float2 a = __bfloat1622float2(dst[i]);
  const float2 b = __bfloat1622float2(src[i]);
  dst[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

__global__ void __launch_bounds__(block_threads)
add_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + src[i]);
}

__global__ void __launch_bounds__(block_threads)
f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void __launch_bounds__(block_threads)
add_bias_bf16_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int rows, int cols) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  __nv_bfloat16* yr = y + std::size_t(row) * cols;
  for (int c = int(blockIdx.y) * block_threads + int(threadIdx.x); c < cols; c += int(gridDim.y) * block_threads) {
    yr[c] = __float2bfloat16_rn(__bfloat162float(yr[c]) + __bfloat162float(bias[c]));
  }
}

enum class ActKind : int { gelu_tanh, gelu_exact, silu };

template <ActKind Kind>
__device__ __forceinline__ float apply_act(float x) {
  if constexpr (Kind == ActKind::gelu_tanh) {
    constexpr float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
  } else if constexpr (Kind == ActKind::gelu_exact) {
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
  } else {
    return x / (1.0f + expf(-x));
  }
}

template <class T, ActKind Kind>
__global__ void __launch_bounds__(block_threads)
act_inplace_kernel(T* __restrict__ x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i < count) x[i] = from_f32<T>(apply_act<Kind>(to_f32(x[i])));
}

template <class T>
__global__ void __launch_bounds__(block_threads)
swiglu_kernel(const T* __restrict__ x, T* __restrict__ out, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= total) return;
  const std::size_t r = i / std::size_t(cols);
  const std::size_t c = i % std::size_t(cols);
  const T* row_ptr = x + r * (std::size_t(cols) * 2);
  const float gate = to_f32(row_ptr[c]);
  const float up = to_f32(row_ptr[std::size_t(cols) + c]);
  out[i] = from_f32<T>((gate / (1.0f + expf(-gate))) * up);
}

template <class T>
__global__ void __launch_bounds__(block_threads)
swiglu_split_kernel(const T* gate, const T* __restrict__ up, T* out, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= count) return;
  const float g = to_f32(gate[i]);
  out[i] = from_f32<T>((g / (1.0f + expf(-g))) * to_f32(up[i]));
}

constexpr unsigned blocks_for(std::size_t items, int per_block) {
  return static_cast<unsigned>(math::ceil_div(items, std::size_t(per_block)));
}

template <bool CenterMean, class ActT, class WeightT>
void launch_row_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,
                     float eps, ActT* out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  row_norm_kernel<ActT, WeightT, CenterMean><<<rows, block_threads, 0, stream>>>(
      x, weight, bias, rows, cols, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

template <class T, ActKind Kind>
void launch_act(T* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  act_inplace_kernel<T, Kind><<<blocks_for(count, block_threads), block_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

template <class T>
void launch_swiglu(const T* x, T* out, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  swiglu_kernel<T><<<blocks_for(total, block_threads), block_threads, 0, stream>>>(x, out, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

template <class T>
void launch_swiglu_split(const T* gate, const T* up, T* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  swiglu_split_kernel<T><<<blocks_for(count, block_threads), block_threads, 0, stream>>>(gate, up, out, count);
  CUDA_CHECK(cudaGetLastError());
}

}

#define SEPPIA_DEFINE_RMS_NORM(ActT, WeightT)                                                           \
  void rms_norm(const ActT* x, const WeightT* weight, int rows, int cols, float eps, ActT* out,     \
                cudaStream_t stream) {                                                              \
    launch_row_norm<false>(x, weight, static_cast<const WeightT*>(nullptr), rows, cols, eps, out,   \
                           stream);                                                                 \
  }
SEPPIA_DEFINE_RMS_NORM(__nv_bfloat16, __nv_bfloat16)
SEPPIA_DEFINE_RMS_NORM(__half, __half)
SEPPIA_DEFINE_RMS_NORM(__nv_bfloat16, float)
SEPPIA_DEFINE_RMS_NORM(__half, float)
#undef SEPPIA_DEFINE_RMS_NORM

#define SEPPIA_DEFINE_LAYER_NORM(ActT, WeightT)                                                         \
  void layer_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,    \
                  float eps, ActT* out, cudaStream_t stream) {                                      \
    launch_row_norm<true>(x, weight, bias, rows, cols, eps, out, stream);                           \
  }
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, __half)
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, float)
SEPPIA_DEFINE_LAYER_NORM(__half, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(__half, __half)
SEPPIA_DEFINE_LAYER_NORM(__half, float)
SEPPIA_DEFINE_LAYER_NORM(float, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(float, __half)
SEPPIA_DEFINE_LAYER_NORM(float, float)
#undef SEPPIA_DEFINE_LAYER_NORM

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const bool aligned4 = (reinterpret_cast<std::uintptr_t>(dst) % 4 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(src) % 4 == 0) && ((count & 1u) == 0);
  if (aligned4) {
    const std::size_t pairs = count >> 1;
    add_inplace_bf16_vec2_kernel<<<blocks_for(pairs, block_threads), block_threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(dst), reinterpret_cast<const __nv_bfloat162*>(src), pairs);
  } else {
    add_inplace_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(dst, src, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  add_f32_to_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<blocks_for(count, block_threads), block_threads, 0, stream>>>(src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || bias == nullptr) return;
  const dim3 grid(static_cast<unsigned>(rows), blocks_for(std::size_t(cols), block_threads));
  add_bias_bf16_kernel<<<grid, block_threads, 0, stream>>>(y, bias, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

#define SEPPIA_DEFINE_ACT(Name)                                                      \
  void Name(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {          \
    launch_act<__nv_bfloat16, ActKind::Name>(x, count, stream);                  \
  }                                                                              \
  void Name(float* x, std::size_t count, cudaStream_t stream) {                  \
    launch_act<float, ActKind::Name>(x, count, stream);                          \
  }
SEPPIA_DEFINE_ACT(gelu_tanh)
SEPPIA_DEFINE_ACT(gelu_exact)
SEPPIA_DEFINE_ACT(silu)
#undef SEPPIA_DEFINE_ACT

void swiglu(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream) {
  launch_swiglu(x, out, rows, cols, stream);
}

void swiglu(const float* x, float* out, int rows, int cols, cudaStream_t stream) {
  launch_swiglu(x, out, rows, cols, stream);
}

void swiglu_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                  cudaStream_t stream) {
  launch_swiglu_split(gate, up, out, count, stream);
}

void swiglu_split(const float* gate, const float* up, float* out, std::size_t count, cudaStream_t stream) {
  launch_swiglu_split(gate, up, out, count, stream);
}

}
