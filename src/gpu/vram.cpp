#include "gpu/layout.h"
#include "seppia/vram.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/os.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia {
namespace vram {

std::size_t usable_bytes(int device_id, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes) {
    if (!cuda::has_driver()) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes: device_id " + std::to_string(dev) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto nvml = cuda::nvml_free_bytes(dev);
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
    const bool is_uma = integrated != 0;
    if (is_uma) {
        free_bytes = std::min(free_bytes, os::host_mem_info().effective_available_bytes());
    }
    return usable_from_free(free_bytes, nvml.value_or(0), nvml.has_value(), owned_bytes, cap_bytes,
                            fixed_bytes);
}

std::size_t usable_bytes_above_floor(int device_id, std::size_t floor_bytes) {
    if (!cuda::has_driver()) throw std::runtime_error("vram::usable_bytes_above_floor: no CUDA driver");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes_above_floor: device_id " +
                                    std::to_string(dev) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto nvml = cuda::nvml_free_bytes(dev);
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
    const bool is_uma = integrated != 0;
    const std::size_t host_avail = is_uma ? os::host_mem_info().effective_available_bytes() : 0;
    return usable_above_floor_uma(free_bytes, nvml.value_or(0), nvml.has_value(), host_avail, is_uma,
                                  floor_bytes);
}

}  // namespace vram

namespace gpu {

inline namespace v084 {

DeviceSnapshot snapshot_device(int device_id, int primary_device_id, bool is_blas_prewarmed) {
    if (!cuda::has_driver()) {
        throw std::runtime_error("gpu::snapshot_device: NVIDIA CUDA driver not found");
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::snapshot_device: no CUDA devices available");
    if (device_id < 0 || device_id >= count) {
        throw std::invalid_argument("gpu::snapshot_device: device_id " +
                                    std::to_string(device_id) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }

    cuda::DeviceGuard guard(device_id);
    DeviceSnapshot snap{};
    snap.device_id = device_id;
    snap.facts = gpu::read(device_id);
    snap.vmm_granularity_bytes = cuda::vmm_granularity_bytes(device_id);
    CUDA_CHECK(cudaMemGetInfo(&snap.cuda_free_bytes, &snap.total_vram_bytes));
    if (const auto free = cuda::nvml_free_bytes(device_id)) {
        snap.has_nvml_free = true;
        snap.nvml_free_bytes = std::min(*free, snap.total_vram_bytes);
    }
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id));
    snap.is_unified_memory = integrated != 0;
    if (os::k_is_windows) {
        int tcc = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device_id));
        snap.is_wddm = tcc == 0;
    }
    if (device_id != primary_device_id && primary_device_id >= 0 && primary_device_id < count) {
        int can_access = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, primary_device_id, device_id));
        snap.supports_p2p_to_primary = can_access != 0;
    }
    snap.is_blas_prewarmed = is_blas_prewarmed;
    return snap;
}

}  // namespace v084

}  // namespace gpu
}  // namespace seppia
