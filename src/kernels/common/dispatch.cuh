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

inline constexpr std::size_t k_attr_cache_slots = 256;
inline constexpr std::size_t k_attr_cache_mask = k_attr_cache_slots - 1;
inline constexpr std::size_t k_attr_cache_probes = 32;

struct KernelAttrSlot {
    std::atomic<const void*> fn{nullptr};
    std::atomic<int> smem{0};
    std::atomic<int> carveout{0};
};

inline KernelAttrSlot* kernel_attr_slot(int dev, const void* kernel, bool allocate) noexcept {
    static KernelAttrSlot table[k_max_cuda_devices][k_attr_cache_slots];
    if (dev < 0 || dev >= k_max_cuda_devices || kernel == nullptr) return nullptr;
    const auto addr = reinterpret_cast<std::uintptr_t>(kernel);
    const std::size_t base =
        static_cast<std::size_t>((addr >> 4) ^ (addr >> 13) ^ (addr >> 22)) & k_attr_cache_mask;
    KernelAttrSlot* row = table[dev];
    for (std::size_t i = 0; i < k_attr_cache_probes; ++i) {
        KernelAttrSlot& slot = row[(base + i) & k_attr_cache_mask];
        const void* cur = slot.fn.load(std::memory_order_acquire);
        if (cur == kernel) return &slot;
        if (cur == nullptr) {
            if (!allocate) return nullptr;
            if (slot.fn.compare_exchange_strong(cur, kernel, std::memory_order_acq_rel,
                                                std::memory_order_acquire) ||
                cur == kernel) {
                return &slot;
            }
        }
    }
    return nullptr;
}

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

inline void set_dynamic_smem_once(const void* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int need = static_cast<int>(smem_bytes);
    const int want_smem = need + 1;
    const int want_carveout = cudaSharedmemCarveoutMaxShared + 2;

    detail::KernelAttrSlot* slot = detail::kernel_attr_slot(dev, kernel, false);
    bool need_smem = true;
    bool need_carveout = max_carveout;
    if (slot != nullptr) {
        need_smem = slot->smem.load(std::memory_order_acquire) < want_smem;
        if (max_carveout) {
            need_carveout = slot->carveout.load(std::memory_order_acquire) != want_carveout;
        }
        if (!need_smem && !need_carveout) return;
    }

    if (need_smem) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, need));
    }
    if (need_carveout) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    }

    if (slot == nullptr) slot = detail::kernel_attr_slot(dev, kernel, true);
    if (slot != nullptr) {
        if (need_smem) {
            int prev = slot->smem.load(std::memory_order_relaxed);
            while (prev < want_smem && !slot->smem.compare_exchange_weak(
                                           prev, want_smem, std::memory_order_release,
                                           std::memory_order_relaxed)) {}
        }
        if (need_carveout) {
            slot->carveout.store(want_carveout, std::memory_order_release);
        }
    }
}

template <class Kernel>
inline void set_dynamic_smem_once(Kernel* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    set_dynamic_smem_once(reinterpret_cast<const void*>(kernel), smem_bytes, max_carveout);
}

inline void set_smem_carveout_once(const void* kernel,
                                   int carveout = cudaSharedmemCarveoutMaxShared) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int want = carveout + 2;

    detail::KernelAttrSlot* slot = detail::kernel_attr_slot(dev, kernel, false);
    if (slot != nullptr && slot->carveout.load(std::memory_order_acquire) == want) return;

    CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));

    if (slot == nullptr) slot = detail::kernel_attr_slot(dev, kernel, true);
    if (slot != nullptr) slot->carveout.store(want, std::memory_order_release);
}

template <class Kernel>
inline void set_smem_carveout_once(Kernel* kernel, int carveout = cudaSharedmemCarveoutMaxShared) {
    set_smem_carveout_once(reinterpret_cast<const void*>(kernel), carveout);
}

}  // namespace seppia::kernels
