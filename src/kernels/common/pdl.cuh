#pragma once

#include "cuda/check.h"
#include "cuda/stream.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::kernels {

inline bool pdl_device_enabled() {
    static std::atomic<uint32_t> probed{0};
    static std::atomic<uint32_t> enabled{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 32) return false;
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((probed.load(std::memory_order_acquire) & bit) == 0u) {
        int cc_major = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        if (cc_major >= 9) enabled.fetch_or(bit, std::memory_order_relaxed);
        probed.fetch_or(bit, std::memory_order_release);
    }
    return (enabled.load(std::memory_order_relaxed) & bit) != 0u;
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
    pdl_launch_dependents();
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Opaque zero trip bound prevents ptxas from sinking independent weight LDGs past griddepcontrol.wait.
__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
    for (uint32_t i = 0; i <= zero_opaque; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero_opaque;
#endif
}

// GPU-scope relaxed loads bypass stale L1/RO lines across sm_90+ PDL overlap; sm_80..89 use cached loads.
__device__ __forceinline__ int32_t pdl_load_gpu_relaxed_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t pdl_load_gpu_relaxed_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t pdl_load_gpu_relaxed_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned int v;
    asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t pdl_load_gpu_relaxed_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned short v;
    asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<uint16_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int64_t pdl_load_gpu_relaxed_i64(const int64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    long long v;
    asm volatile("ld.relaxed.gpu.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<int64_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t pdl_load_gpu_relaxed_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<uint64_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float pdl_load_gpu_relaxed_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v;
    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float2 pdl_load_gpu_relaxed_f32x2(const float2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float2 v;
    asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 pdl_load_gpu_relaxed_f32x4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 v;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 pdl_load_gpu_relaxed_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ int32_t pdl_load_res_table(const int32_t* res_table, int hpid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_gpu_relaxed_i32(res_table + hpid);
#else
    int32_t v;
    asm("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(res_table + hpid));
    return v;
#endif
}

__device__ __forceinline__ int2 pdl_load_gpu_relaxed_i32x2(const int2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int2 v;
    asm volatile("ld.relaxed.gpu.global.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 pdl_load_gpu_relaxed_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *static_cast<const uint4*>(ptr);
#endif
}

// Volatile inline-PTX loads stay ordered around griddepcontrol.wait (CacheGlobal uses .cg for read-only weights).
__device__ __forceinline__ uint2 pdl_load_dep_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint2*>(ptr);
#endif
}

template <bool CacheGlobal = false>
__device__ __forceinline__ uint4 pdl_load_dep_u4(const void* ptr) {
    uint4 v;
    if constexpr (CacheGlobal) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
    } else {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
    }
    return v;
}

__device__ __forceinline__ int pdl_load_dep_i32(const int* ptr) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t pdl_load_dep_i64(const int64_t* ptr) {
    long long v;
    asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<int64_t>(v);
}

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t pdl_ldg_dep_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float pdl_ldg_dep_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float2 pdl_ldg_dep_f32x2(const float2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float2 v;
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float4 pdl_ldg_dep_f32x4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint4 u = pdl_load_dep_u4(ptr);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z),
                       __uint_as_float(u.w));
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4 pdl_ldg_dep_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ __nv_bfloat16 pdl_ldg_dep_bf16(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned short bits;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(bits) : "l"(ptr));
    return __ushort_as_bfloat16(bits);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}

template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem_bytes,
                       cudaStream_t stream, bool enable_pdl, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

#if CUDART_VERSION >= 11080
inline int pdl_cluster_max_size_for(const void* kernel, dim3 block, std::size_t smem_bytes) {
    constexpr std::size_t k_cache_cap = 32;
    struct CacheEntry {
        std::atomic<std::uintptr_t> key{0};
        std::atomic<int> max_cluster{1};
    };
    static CacheEntry cache[k_cache_cap]{};

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 32) return 1;
    const std::uintptr_t key_val =
        ((reinterpret_cast<std::uintptr_t>(kernel) ^
          (static_cast<std::uintptr_t>(dev) * std::uintptr_t{0x9E3779B97F4A7C15ULL}) ^
          (static_cast<std::uintptr_t>(block.x) * std::uintptr_t{0xBF58476D1CE4E5B9ULL}) ^
          (static_cast<std::uintptr_t>(smem_bytes) * std::uintptr_t{0x94D049BB133111EBULL})) &
         ~std::uintptr_t{1}) |
        std::uintptr_t{2};
    const std::size_t start = static_cast<std::size_t>(key_val % k_cache_cap);
    for (std::size_t probe = 0; probe < k_cache_cap; ++probe) {
        const std::size_t idx = (start + probe) % k_cache_cap;
        const std::uintptr_t cur = cache[idx].key.load(std::memory_order_acquire);
        if (cur == key_val) return cache[idx].max_cluster.load(std::memory_order_relaxed);
        if (cur == 0u) break;
    }

    int max_cl = 1;
    int cc_major = 0;
    int cluster_attr = 0;
    {
        seppia::cuda::CaptureModeScope capture_scope(cudaStreamCaptureModeRelaxed);
        if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) ==
                cudaSuccess &&
            cc_major >= 9 &&
            cudaDeviceGetAttribute(&cluster_attr, cudaDevAttrClusterLaunch, dev) == cudaSuccess &&
            cluster_attr != 0) {
            cudaLaunchConfig_t qcfg{};
            qcfg.gridDim = dim3(4u);
            qcfg.blockDim = block;
            qcfg.dynamicSmemBytes = smem_bytes;
            if (cudaOccupancyMaxPotentialClusterSize(&max_cl, kernel, &qcfg) != cudaSuccess ||
                max_cl < 1) {
                (void)cudaGetLastError();
                max_cl = 1;
            }
        } else {
            (void)cudaGetLastError();
        }
    }

    for (std::size_t probe = 0; probe < k_cache_cap; ++probe) {
        const std::size_t idx = (start + probe) % k_cache_cap;
        std::uintptr_t expected = 0u;
        if (cache[idx].key.compare_exchange_strong(expected, std::uintptr_t{1},
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
            cache[idx].max_cluster.store(max_cl, std::memory_order_relaxed);
            cache[idx].key.store(key_val, std::memory_order_release);
            break;
        }
        if (expected == key_val) break;
    }
    return max_cl;
}

template <class... Params, class... Args>
cudaError_t pdl_cluster_launch(void (*kernel)(Params...), dim3 grid, dim3 block,
                               unsigned cluster_x, std::size_t smem_bytes, cudaStream_t stream,
                               bool enable_pdl, Args&&... args) {
    if (cluster_x < 2u || (grid.x % cluster_x) != 0u ||
        pdl_cluster_max_size_for(reinterpret_cast<const void*>(kernel), block, smem_bytes) <
            static_cast<int>(cluster_x)) {
        return cudaErrorNotSupported;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {cluster_x, 1u, 1u};
    int n_attrs = 1;
    if (enable_pdl) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        n_attrs = 2;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = n_attrs;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}
#endif

}  // namespace seppia::kernels
