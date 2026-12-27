#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/pdl.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::sync {

inline constexpr uint64_t k_default_spin_timeout_cycles = uint64_t{1} << 34;
inline constexpr uint32_t k_default_spin_timeout_hi_ticks =
    static_cast<uint32_t>(k_default_spin_timeout_cycles >> 32);

namespace detail {

inline constexpr std::size_t k_occ_cache_cap = 128;

struct OccCacheEntry {
    std::atomic<std::uintptr_t> key{0};
    std::atomic<int> value{0};
};

inline std::uintptr_t occ_cache_key(int dev, const void* kernel, int block_threads,
                                    std::size_t smem_bytes, int tag) noexcept {
    const std::uintptr_t h =
        reinterpret_cast<std::uintptr_t>(kernel) ^
        (static_cast<std::uintptr_t>(dev) * std::uintptr_t{0x9E3779B97F4A7C15ULL}) ^
        (static_cast<std::uintptr_t>(block_threads) * std::uintptr_t{0xBF58476D1CE4E5B9ULL}) ^
        (static_cast<std::uintptr_t>(smem_bytes) * std::uintptr_t{0x94D049BB133111EBULL}) ^
        (static_cast<std::uintptr_t>(tag) * std::uintptr_t{0xD6E8FEB86659FD93ULL});
    return (h & ~std::uintptr_t{1}) | std::uintptr_t{2};
}

template <class ComputeFn>
inline int cached_device_query(const void* kernel, int block_threads, std::size_t smem_bytes,
                               int tag, ComputeFn&& compute) noexcept {
    static OccCacheEntry cache[k_occ_cache_cap]{};
    if (kernel == nullptr || block_threads <= 0) return 0;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return 0;
    }

    const std::uintptr_t key = occ_cache_key(dev, kernel, block_threads, smem_bytes, tag);
    const std::size_t start = static_cast<std::size_t>(key % k_occ_cache_cap);
    for (std::size_t probe = 0; probe < k_occ_cache_cap; ++probe) {
        const std::size_t idx = (start + probe) % k_occ_cache_cap;
        const std::uintptr_t cur = cache[idx].key.load(std::memory_order_acquire);
        if (cur == key) return cache[idx].value.load(std::memory_order_relaxed);
        if (cur == 0u) break;
    }

    cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
    const int val = compute(dev);
    if (swapped) {
        cudaStreamCaptureMode cur_mode = prev_mode;
        (void)cudaThreadExchangeStreamCaptureMode(&cur_mode);
    }

    for (std::size_t probe = 0; probe < k_occ_cache_cap; ++probe) {
        const std::size_t idx = (start + probe) % k_occ_cache_cap;
        std::uintptr_t expected = 0u;
        if (cache[idx].key.compare_exchange_strong(expected, std::uintptr_t{1},
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
            cache[idx].value.store(val, std::memory_order_relaxed);
            cache[idx].key.store(key, std::memory_order_release);
            break;
        }
        if (expected == key) break;
    }
    return val;
}

}  // namespace detail

inline int max_active_blocks_per_sm(const void* kernel, int block_threads,
                                    std::size_t smem_bytes = 0) noexcept {
    return detail::cached_device_query(kernel, block_threads, smem_bytes, 1, [&](int) {
        if (smem_bytes > 0) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes)) != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }
        }
        int active = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, block_threads,
                                                          smem_bytes) != cudaSuccess ||
            active <= 0) {
            (void)cudaGetLastError();
            return 0;
        }
        return active;
    });
}

inline int max_coop_grid_blocks(const void* kernel, int block_threads,
                                std::size_t smem_bytes = 0) noexcept {
    return detail::cached_device_query(kernel, block_threads, smem_bytes, 2, [&](int dev) {
        int coop = 0;
        int sms = 0;
        if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess ||
            coop == 0 ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sms <= 0) {
            (void)cudaGetLastError();
            return 0;
        }
        const int bpsm = max_active_blocks_per_sm(kernel, block_threads, smem_bytes);
        return bpsm > 0 ? (bpsm * sms) : 0;
    });
}

#if CUDART_VERSION >= 11080
inline int max_active_clusters(const void* kernel, dim3 grid, dim3 block, std::size_t smem_bytes,
                               int cluster_x) noexcept {
    if (cluster_x < 1) return 0;
    const int block_threads = static_cast<int>(block.x * block.y * block.z);
    return detail::cached_device_query(
        kernel, block_threads, smem_bytes, 100 + cluster_x, [&](int dev) {
            int cc_major = 0;
            if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                    cudaSuccess ||
                cc_major < 9) {
                (void)cudaGetLastError();
                return 0;
            }
            if (cluster_x > 8) {
                if (cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed,
                                         1) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return 0;
                }
            }
            if (smem_bytes > 0) {
                if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem_bytes)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return 0;
                }
            }
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = smem_bytes;
            cudaLaunchAttribute attr[1]{};
            attr[0].id = cudaLaunchAttributeClusterDimension;
            attr[0].val.clusterDim = {static_cast<unsigned>(cluster_x), 1u, 1u};
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            int n = 0;
            if (cudaOccupancyMaxActiveClusters(&n, kernel, &cfg) != cudaSuccess || n <= 0) {
                (void)cudaGetLastError();
                return 0;
            }
            return n;
        });
}
#endif

struct CoopGrid {
  private:
    constexpr CoopGrid() noexcept = default;

    template <class... KArgs, class... Args>
    friend bool try_launch_coop(void (*kernel)(CoopGrid, KArgs...), dim3 grid, dim3 block,
                                std::size_t smem_bytes, cudaStream_t stream, bool enable_pdl,
                                Args&&... args);

    template <class... KArgs, class... Args>
    friend void launch_coop(void (*kernel)(CoopGrid, KArgs...), dim3 grid, dim3 block,
                            std::size_t smem_bytes, cudaStream_t stream, bool enable_pdl,
                            Args&&... args);
};

static_assert(std::is_trivially_copyable_v<CoopGrid>);
static_assert(!std::is_polymorphic_v<CoopGrid>);

template <class... KArgs, class... Args>
inline bool try_launch_coop(void (*kernel)(CoopGrid, KArgs...), dim3 grid, dim3 block,
                            std::size_t smem_bytes, cudaStream_t stream, bool enable_pdl,
                            Args&&... args) {
    const uint64_t total_blocks = static_cast<uint64_t>(grid.x) * static_cast<uint64_t>(grid.y) *
                                  static_cast<uint64_t>(grid.z);
    const int block_threads = static_cast<int>(block.x * block.y * block.z);
    if (total_blocks == 0u || block_threads <= 0) return false;
    const int max_blocks =
        max_coop_grid_blocks(reinterpret_cast<const void*>(kernel), block_threads, smem_bytes);
    if (max_blocks <= 0 || total_blocks > static_cast<uint64_t>(max_blocks)) return false;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    int n_attrs = 0;
    attrs[n_attrs].id = cudaLaunchAttributeCooperative;
    attrs[n_attrs].val.cooperative = 1;
    ++n_attrs;
    if (enable_pdl && pdl_device_enabled()) {
        attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++n_attrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = n_attrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, CoopGrid{}, std::forward<Args>(args)...));
    return true;
}

template <class... KArgs, class... Args>
inline void launch_coop(void (*kernel)(CoopGrid, KArgs...), dim3 grid, dim3 block,
                        std::size_t smem_bytes, cudaStream_t stream, bool enable_pdl,
                        Args&&... args) {
    const bool launched = try_launch_coop(kernel, grid, block, smem_bytes, stream, enable_pdl,
                                          std::forward<Args>(args)...);
    SEPPIA_CHECK(launched, "sync::launch_coop: grid exceeds cooperative residency");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v = 0u;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old = 0u;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicAdd(ptr, val);
#endif
}

__device__ __forceinline__ void spin_pause(uint32_t sleep_ns = 32u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(sleep_ns) : "memory");
#else
    (void)sleep_ns;
#endif
}

__device__ __forceinline__ uint32_t clock_hi_u32() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t hi = 0u;
    asm volatile("mov.u32 %0, %%clock_hi;" : "=r"(hi));
    return hi;
#else
    return 0u;
#endif
}

template <class Pred>
__device__ __forceinline__ bool bounded_spin_wait(
    Pred&& done, uint32_t sleep_ns = 32u, uint32_t max_hi_ticks = k_default_spin_timeout_hi_ticks,
    uint32_t* fault_flag_sys = nullptr) {
    if (done()) return true;
    const uint32_t start_hi = clock_hi_u32();
    for (;;) {
        spin_pause(sleep_ns);
        if (done()) return true;
        if ((clock_hi_u32() - start_hi) >= max_hi_ticks) {
            if (fault_flag_sys != nullptr) st_release_sys_u32(fault_flag_sys, 1u);
            return false;
        }
    }
}

template <int B>
__device__ __forceinline__ bool coop_barrier_arrive_mono(CoopGrid, uint32_t* cnt,
                                                         uint32_t& target) {
    static_assert((B & (B - 1)) == 0);
    __syncthreads();
    bool is_last = false;
    if (threadIdx.x == 0) {
        const uint32_t ticket = atom_add_acq_rel_gpu_u32(cnt, 1u);
        target = (ticket & ~static_cast<uint32_t>(B - 1)) + static_cast<uint32_t>(B);
        is_last = (ticket + 1u == target);
    }
    return is_last;
}

__device__ __forceinline__ bool coop_barrier_wait(
    CoopGrid, uint32_t* cnt, uint32_t target,
    uint32_t max_hi_ticks = k_default_spin_timeout_hi_ticks, uint32_t* fault_flag_sys = nullptr) {
    bool ok = true;
    if (threadIdx.x == 0) {
        ok = bounded_spin_wait(
            [&] { return static_cast<int32_t>(ld_acquire_gpu_u32(cnt) - target) >= 0; }, 32u,
            max_hi_ticks, fault_flag_sys);
    }
    return __syncthreads_and(ok ? 1 : 0) != 0;
}

__device__ __forceinline__ bool coop_wait_producers(
    CoopGrid, uint32_t* cnt_prod, uint32_t expected,
    uint32_t max_hi_ticks = k_default_spin_timeout_hi_ticks, uint32_t* fault_flag_sys = nullptr) {
    bool ok = true;
    if (threadIdx.x == 0) {
        ok = bounded_spin_wait([&] { return ld_acquire_gpu_u32(cnt_prod) >= expected; }, 32u,
                               max_hi_ticks, fault_flag_sys);
    }
    return __syncthreads_and(ok ? 1 : 0) != 0;
}

__device__ __forceinline__ bool coop_grid_barrier(
    CoopGrid, uint32_t* bar, uint32_t expected, uint32_t& gen,
    uint32_t max_hi_ticks = k_default_spin_timeout_hi_ticks, uint32_t* fault_flag_sys = nullptr) {
    __syncthreads();
    ++gen;
    bool ok = true;
    if (threadIdx.x == 0) {
        if (atom_add_acq_rel_gpu_u32(&bar[0], 1u) + 1u == expected) {
            st_release_gpu_u32(&bar[0], 0u);
            st_release_gpu_u32(&bar[1], gen);
        } else {
            ok = bounded_spin_wait([&] { return ld_acquire_gpu_u32(&bar[1]) == gen; }, 32u,
                                   max_hi_ticks, fault_flag_sys);
        }
    }
    return __syncthreads_and(ok ? 1 : 0) != 0;
}

__device__ __forceinline__ bool arrive_last_cta_u32(uint32_t* cnt, uint32_t total_ctas,
                                                    uint32_t& s_last, bool reset_on_last = true) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t ticket = atom_add_acq_rel_gpu_u32(cnt, 1u);
        const bool is_last = (ticket + 1u == total_ctas);
        if (is_last && reset_on_last) st_release_gpu_u32(cnt, 0u);
        s_last = is_last ? 1u : 0u;
    }
    __syncthreads();
    return s_last != 0u;
}

template <int Cl>
__device__ __forceinline__ bool arrive_last_cta_mono(uint32_t* cnt, uint32_t& s_last) {
    static_assert((Cl & (Cl - 1)) == 0);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t ticket = atom_add_acq_rel_gpu_u32(cnt, 1u);
        s_last = ((ticket & static_cast<uint32_t>(Cl - 1)) == static_cast<uint32_t>(Cl - 1)) ? 1u
                                                                                             : 0u;
    }
    __syncthreads();
    return s_last != 0u;
}

__device__ __forceinline__ bool bounded_hash_insert(uint32_t* table, uint32_t cap_mask,
                                                    uint32_t empty_sentinel, uint32_t tag_mask,
                                                    uint32_t tag, uint32_t payload_bit,
                                                    uint32_t start_slot, int max_probes) {
    uint32_t slot = start_slot & cap_mask;
    for (int probe = 0; probe < max_probes; ++probe) {
        const uint32_t cur = atomicCAS(&table[slot], empty_sentinel, tag | payload_bit);
        if (cur == empty_sentinel) return true;
        if ((cur & tag_mask) == tag) {
            atomicOr(&table[slot], payload_bit);
            return true;
        }
        slot = (slot + 1u) & cap_mask;
    }
    return false;
}

__device__ __forceinline__ uint32_t bounded_hash_lookup(const uint32_t* table, uint32_t cap_mask,
                                                        uint32_t empty_sentinel, uint32_t tag_mask,
                                                        uint32_t tag, uint32_t start_slot,
                                                        int max_probes) {
    uint32_t slot = start_slot & cap_mask;
    for (int probe = 0; probe < max_probes; ++probe) {
        const uint32_t entry = table[slot];
        if (entry == empty_sentinel) return 0u;
        if ((entry & tag_mask) == tag) return entry;
        slot = (slot + 1u) & cap_mask;
    }
    return 0u;
}

template <class... Params, class... Args>
inline cudaError_t pdl_launch_safe(void (*kernel)(Params...), dim3 grid, dim3 block,
                                   std::size_t smem_bytes, cudaStream_t stream, bool enable_pdl,
                                   Args&&... args) {
    return pdl_launch(kernel, grid, block, smem_bytes, stream, enable_pdl && pdl_device_enabled(),
                      std::forward<Args>(args)...);
}

__device__ __forceinline__ void pdl_wait_safe(uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
}

__device__ __forceinline__ void pdl_trigger_safe() {
    pdl_launch_dependents();
}

}  // namespace seppia::kernels::sync
