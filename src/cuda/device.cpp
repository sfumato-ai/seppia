#include "core/os.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/heap.h"
#include "cuda/probe.h"
#include "mem/plan.h"
#include "seppia/gpu.h"
#include "seppia/mem.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::cuda::detail {
cudaError_t probe_kernel_image() noexcept;
int max_potential_cluster_size() noexcept;
bool l2_hints_enabled() noexcept;
int cuda_toolkit_version() noexcept;
}  // namespace seppia::cuda::detail

namespace seppia::gpu {

Facts read(int device_index) {
    if (!cuda::has_driver()) throw std::runtime_error("gpu::read: NVIDIA CUDA driver not found");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::read: no CUDA devices available");
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument("gpu::read: device index " + std::to_string(device_index) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    cuda::snapshot_external_vram_baseline(device_index);
    cuda::DeviceScope guard(device_index);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));

    Facts f{};
    const std::size_t name_len = std::min(std::strlen(prop.name), f.name.size() - 1);
    std::memcpy(f.name.data(), prop.name, name_len);
    f.name[name_len] = '\0';
    if (cudaDeviceGetPCIBusId(f.pci_bus_id.data(), static_cast<int>(f.pci_bus_id.size()),
                              device_index) != cudaSuccess) {
        (void)cudaGetLastError();
        f.pci_bus_id[0] = '\0';
    }
    f.cc_major = prop.major;
    f.cc_minor = prop.minor;
    f.sms = prop.multiProcessorCount;
    f.smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    f.smem_block_bytes = static_cast<int>(prop.sharedMemPerBlock);

    int optin_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                      device_index));
    f.smem_block_optin_bytes = optin_smem;

    int sm_clock_khz = 0;
    if (cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, device_index) == cudaSuccess) {
        f.sm_clock_khz = sm_clock_khz;
    }

    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_index) ==
            cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_index) ==
            cudaSuccess &&
        mem_clock_khz > 0 && bus_width_bits > 0) {
        f.mem_bw_gbps = (static_cast<std::size_t>(mem_clock_khz) * 2ULL *
                         static_cast<std::size_t>(bus_width_bits) / 8ULL) /
                        1000000ULL;
    }

    f.l2_bytes = prop.l2CacheSize > 0 ? static_cast<std::size_t>(prop.l2CacheSize) : 0;
    f.persisting_l2_max_bytes = prop.persistingL2CacheMaxSize > 0
                                    ? static_cast<std::size_t>(prop.persistingL2CacheMaxSize)
                                    : 0;
    f.access_policy_max_window_bytes =
        prop.accessPolicyMaxWindowSize > 0
            ? static_cast<std::size_t>(prop.accessPolicyMaxWindowSize)
            : 0;
    f.vram_bytes = prop.totalGlobalMem;

    CUDA_CHECK(cudaRuntimeGetVersion(&f.cuda_runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&f.cuda_driver_version));

    if (const cudaError_t err = cuda::detail::probe_kernel_image(); err != cudaSuccess) {
        (void)cudaGetLastError();
        const std::string drv = format_cuda_version(f.cuda_driver_version);
        const std::string rt = format_cuda_version(f.cuda_runtime_version);
        const std::string dev_info =
            "device " + std::to_string(device_index) + " (" + std::string(f.name.data()) +
            ", sm_" + std::to_string(f.cc()) + ", driver CUDA " + (drv.empty() ? "?" : drv) +
            ", runtime CUDA " + (rt.empty() ? "?" : rt) + "): " + cudaGetErrorName(err);
        const bool is_image_err =
            err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction ||
            err == cudaErrorUnsupportedPtxVersion || err == cudaErrorInvalidPtx ||
            err == cudaErrorJitCompilerNotFound;
        if (is_image_err) {
            throw std::runtime_error(
                "gpu::read: no runnable CUDA kernel image for " + dev_info +
                "; select a supported sm_86/sm_89/sm_120 GPU (--device / CUDA_VISIBLE_DEVICES), "
                "update your NVIDIA driver or use the cu128 build, or rebuild with "
                "-DCMAKE_CUDA_ARCHITECTURES=" +
                std::to_string(f.cc()));
        }
        throw std::runtime_error("gpu::read: CUDA kernel probe failed on " + dev_info + " (" +
                                 cudaGetErrorString(err) + ")");
    }

    int can_map_host = 0;
    if (cudaDeviceGetAttribute(&can_map_host, cudaDevAttrCanMapHostMemory, device_index) ==
        cudaSuccess) {
        f.can_map_host_memory = (can_map_host != 0);
    }

    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_index));
    f.is_unified_memory = (integrated != 0);

    int tcc_driver = 0;
    if (os::k_is_windows) {
        CUDA_CHECK(cudaDeviceGetAttribute(&tcc_driver, cudaDevAttrTccDriver, device_index));
    }
    f.is_wddm = is_wddm_driver(os::k_is_windows, os::is_wsl(), f.is_unified_memory, tcc_driver);

    int coop = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device_index));

    int cluster_attr = 0;
#if CUDART_VERSION >= 11080
    if (cudaDeviceGetAttribute(&cluster_attr, cudaDevAttrClusterLaunch, device_index) !=
        cudaSuccess) {
        cluster_attr = 0;
    }
#endif
    const int max_cluster =
        (f.cc() >= 90 && cluster_attr != 0) ? cuda::detail::max_potential_cluster_size() : 0;

    fill_facts_flags(
        f, FactsFlagInput{
               .cc_major = f.cc_major,
               .cc_minor = f.cc_minor,
               .cuda_toolkit_version = cuda::detail::cuda_toolkit_version(),
               .cuda_runtime_version = f.cuda_runtime_version,
               .cuda_driver_version = f.cuda_driver_version,
               .has_coop_launch = (coop != 0),
               .has_cluster_attr = (cluster_attr != 0),
               .max_potential_cluster_size = max_cluster,
               .has_l2_hints_compiled = cuda::detail::l2_hints_enabled(),
               .has_graph_conditionals_compiled =
#if CUDART_VERSION >= 12080
                   true,
#else
                   false,
#endif
               .has_sm120a_image = has_sm120a_image(f.cc()),
           });

    return f;
}

std::vector<std::string> device_pci_bus_ids() {
    if (!cuda::has_driver()) return {};
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        return {};
    }
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        char buf[32]{};
        if (cudaDeviceGetPCIBusId(buf, static_cast<int>(sizeof(buf)), i) == cudaSuccess) {
            out.emplace_back(buf);
        } else {
            (void)cudaGetLastError();
            out.emplace_back();
        }
    }
    return out;
}

}  // namespace seppia::gpu

namespace seppia::mem {

DeviceSnapshot snapshot_device(int device_id, int primary_device_id, bool is_blas_prewarmed) {
    if (!cuda::has_driver()) {
        throw std::runtime_error("mem::snapshot_device: NVIDIA CUDA driver not found");
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("mem::snapshot_device: no CUDA devices available");
    if (device_id < 0 || device_id >= count) {
        throw std::invalid_argument("mem::snapshot_device: device_id " +
                                    std::to_string(device_id) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }

    cuda::snapshot_external_vram_baseline(device_id);
    cuda::DeviceScope guard(device_id);
    DeviceSnapshot snap{};
    snap.device_id = device_id;
    snap.facts = gpu::read(device_id);
    snap.vmm_granularity_bytes = cuda::vmm_granularity_bytes(device_id);
    const auto vram_info = cuda::device_vram_info(device_id);
    snap.cuda_free_bytes = vram_info.free_bytes;
    snap.total_vram_bytes = vram_info.total_bytes;
    if (const auto free = cuda::nvml_free_bytes(device_id)) {
        snap.has_nvml_free = true;
        snap.nvml_free_bytes = std::min(*free, snap.total_vram_bytes);
    }
    snap.process_used_bytes = cuda::process_usage_bytes(device_id).value_or(0);
    snap.is_unified_memory = snap.facts.is_unified_memory;
    snap.is_wddm = snap.facts.is_wddm;
    if (os::k_is_windows) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        if (prop.luidDeviceNodeMask != 0) {
            static_assert(sizeof(prop.luid) == sizeof(snap.luid));
            std::memcpy(snap.luid.data(), prop.luid, sizeof(snap.luid));
            snap.luid_node_mask = static_cast<uint32_t>(prop.luidDeviceNodeMask);
            snap.has_luid = true;
        }
    }
    if (device_id != primary_device_id && primary_device_id >= 0 && primary_device_id < count) {
        int can_access = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, primary_device_id, device_id));
        snap.supports_p2p_to_primary = can_access != 0;
    }
    snap.is_blas_prewarmed = is_blas_prewarmed;
    return snap;
}

}  // namespace seppia::mem
