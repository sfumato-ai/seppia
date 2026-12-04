#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "models/inkling2/kernels/draft/rng.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::draft {

static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t));
static_assert(sizeof(unsigned long long) == sizeof(uint64_t));

__device__ __forceinline__ void store_cache(void* cache, std::size_t idx, float x, bool is_fp8) {
    if (is_fp8) {
        static_cast<uint8_t*>(cache)[idx] = fp8x::f32_to_e4m3(x);
    } else {
        static_cast<uint16_t*>(cache)[idx] = f32_to_bf16_bits(x);
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[8]) {
    return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                      pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

__device__ __forceinline__ float block_reduce_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < num_warps; ++w) total += scratch[w];
    return total;
}

__device__ __forceinline__ float block_reduce_max(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float best = -INFINITY;
    for (int w = 0; w < num_warps; ++w) best = fmaxf(best, scratch[w]);
    return best;
}

// Volatile ld.global.cg keeps read-only weight prefetches hoisted above pdl_wait().
__device__ __forceinline__ uint4 ld_weight_cg(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

inline void require_aligned16(const void* ptr, const char* msg) {
    SEPPIA_CHECK(ptr != nullptr && (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0, msg);
}

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <class... Params, class... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, dim3 block, Stream stream, bool enable_pdl,
                Args&&... args) {
    CUDA_CHECK(pdl_launch(kernel, grid, block, 0, stream, enable_pdl, std::forward<Args>(args)...));
}

}  // namespace seppia::kernels::draft
