#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels {

inline constexpr int k_max_cuda_devices = 64;

namespace detail {

template <int k_cur, int k_max, class Fn>
inline void dispatch_m_step(int m, const char* msg, Fn&& fn) {
    if (m == k_cur) {
        fn(std::integral_constant<int, k_cur>{});
    } else if constexpr (k_cur < k_max) {
        dispatch_m_step<k_cur + 1, k_max>(m, msg, std::forward<Fn>(fn));
    } else {
        SEPPIA_CHECK(false, msg);
    }
}

}  // namespace detail

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <int k_min = 1, int k_max = 8, class Fn>
inline void dispatch_m(int m, const char* msg, Fn&& fn) {
    detail::dispatch_m_step<k_min, k_max>(m, msg, std::forward<Fn>(fn));
}

template <auto k_kernel>
inline void set_dynamic_smem_once(std::size_t smem_bytes, bool max_carveout = false) {
    static std::atomic<int> configured[k_max_cuda_devices]{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int need = static_cast<int>(smem_bytes);
    if (dev >= 0 && dev < k_max_cuda_devices &&
        configured[dev].load(std::memory_order_acquire) >= need) {
        return;
    }
    CUDA_CHECK(cudaFuncSetAttribute(k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, need));
    if (max_carveout) {
        CUDA_CHECK(cudaFuncSetAttribute(k_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    }
    if (dev >= 0 && dev < k_max_cuda_devices) {
        int prev = configured[dev].load(std::memory_order_relaxed);
        while (prev < need && !configured[dev].compare_exchange_weak(
                                  prev, need, std::memory_order_release,
                                  std::memory_order_relaxed)) {}
    }
}

template <auto k_kernel>
inline void set_smem_carveout_once(int carveout = cudaSharedmemCarveoutMaxShared) {
    static std::atomic<uint64_t> done_mask{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const uint64_t bit =
        (dev >= 0 && dev < k_max_cuda_devices) ? (uint64_t{1} << dev) : uint64_t{0};
    if (bit != 0u && (done_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    CUDA_CHECK(
        cudaFuncSetAttribute(k_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));
    if (bit != 0u) done_mask.fetch_or(bit, std::memory_order_release);
}

}  // namespace seppia::kernels
