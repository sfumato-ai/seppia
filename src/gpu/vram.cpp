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
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia::gpu {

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
    const auto vram_info = cuda::device_vram_info(device_id);
    snap.cuda_free_bytes = vram_info.free_bytes;
    snap.total_vram_bytes = vram_info.total_bytes;
    if (const auto free = cuda::nvml_free_bytes(device_id)) {
        snap.has_nvml_free = true;
        snap.nvml_free_bytes = std::min(*free, snap.total_vram_bytes);
    }
    snap.is_unified_memory = snap.facts.is_unified_memory;
    snap.is_wddm = snap.facts.is_wddm;
    if (os::k_is_windows) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        if (os::k_is_windows && prop.luidDeviceNodeMask != 0) {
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

}  // namespace seppia::gpu
