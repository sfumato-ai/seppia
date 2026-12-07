#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>

namespace seppia::kernels {

inline constexpr int k_max_cuda_devices = 64;

namespace detail {

inline constexpr std::size_t k_attr_cache_slots = 1024;
inline constexpr std::size_t k_attr_cache_mask = k_attr_cache_slots - 1;
inline constexpr int k_carveout_default = static_cast<int>(cudaSharedmemCarveoutDefault);
inline constexpr int k_carveout_unset = k_carveout_default - 1;

static_assert((k_attr_cache_slots & k_attr_cache_mask) == 0);
static_assert(std::atomic<const void*>::is_always_lock_free);
static_assert(std::atomic<int>::is_always_lock_free);

struct KernelAttrSlot {
    std::atomic<const void*> fn{nullptr};
    std::atomic<int> smem{0};
    std::atomic<int> carveout{0};
};

inline KernelAttrSlot* find_attr_slot(int dev, const void* kernel, bool insert) noexcept {
    static KernelAttrSlot table[k_max_cuda_devices][k_attr_cache_slots];
    if (dev < 0 || dev >= k_max_cuda_devices || kernel == nullptr) return nullptr;
    const auto addr = reinterpret_cast<std::uintptr_t>(kernel);
    const std::size_t base =
        static_cast<std::size_t>((addr >> 4) ^ (addr >> 13) ^ (addr >> 22)) & k_attr_cache_mask;
    KernelAttrSlot* row = table[dev];
    for (std::size_t i = 0; i < k_attr_cache_slots; ++i) {
        KernelAttrSlot& slot = row[(base + i) & k_attr_cache_mask];
        const void* cur = slot.fn.load(std::memory_order_acquire);
        if (cur == kernel) return &slot;
        if (cur == nullptr) {
            if (!insert) return nullptr;
            slot.fn.store(kernel, std::memory_order_release);
            return &slot;
        }
    }
    return nullptr;
}

inline void configure_kernel_attrs(const void* kernel, int smem_bytes, int carveout) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int want_smem = smem_bytes >= 0 ? smem_bytes + 1 : 0;
    const int want_carveout = carveout >= k_carveout_default ? carveout + 2 : 0;

    if (KernelAttrSlot* slot = find_attr_slot(dev, kernel, false); slot != nullptr) {
        const bool smem_ok =
            want_smem == 0 || slot->smem.load(std::memory_order_acquire) >= want_smem;
        const bool carveout_ok =
            want_carveout == 0 || slot->carveout.load(std::memory_order_acquire) == want_carveout;
        if (smem_ok && carveout_ok) return;
    }

    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    KernelAttrSlot* slot = find_attr_slot(dev, kernel, true);
    const bool need_smem =
        want_smem != 0 &&
        (slot == nullptr || slot->smem.load(std::memory_order_relaxed) < want_smem);
    const bool need_carveout =
        want_carveout != 0 &&
        (slot == nullptr || slot->carveout.load(std::memory_order_relaxed) != want_carveout);
    if (need_smem) {
        CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        if (slot != nullptr) slot->smem.store(want_smem, std::memory_order_release);
    }
    if (need_carveout) {
        CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));
        if (slot != nullptr) slot->carveout.store(want_carveout, std::memory_order_release);
    }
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
    detail::configure_kernel_attrs(
        kernel, static_cast<int>(smem_bytes),
        max_carveout ? static_cast<int>(cudaSharedmemCarveoutMaxShared) : detail::k_carveout_unset);
}

template <class Kernel>
inline void set_dynamic_smem_once(Kernel* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    set_dynamic_smem_once(reinterpret_cast<const void*>(kernel), smem_bytes, max_carveout);
}

inline void set_smem_carveout_once(const void* kernel,
                                   int carveout = cudaSharedmemCarveoutMaxShared) {
    detail::configure_kernel_attrs(kernel, -1, carveout);
}

template <class Kernel>
inline void set_smem_carveout_once(Kernel* kernel, int carveout = cudaSharedmemCarveoutMaxShared) {
    set_smem_carveout_once(reinterpret_cast<const void*>(kernel), carveout);
}

}  // namespace seppia::kernels
