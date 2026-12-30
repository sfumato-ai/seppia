#include "cuda/clock.h"

#include "core/log.h"
#include "core/os.h"

#include <cuda.h>

#include <string>

namespace seppia::cuda {
namespace {

struct ContextApi {
    CUresult(CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult(CUDAAPI* create)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult(CUDAAPI* pop_current)(CUcontext*) = nullptr;
    CUresult(CUDAAPI* destroy)(CUcontext) = nullptr;
};

ContextApi load_context_api() noexcept {
    ContextApi api{};
    void* lib = os::open_cuda_driver_library();
    api.device_get =
        reinterpret_cast<decltype(api.device_get)>(os::library_symbol(lib, "cuDeviceGet"));
    api.create = reinterpret_cast<decltype(api.create)>(os::library_symbol(lib, "cuCtxCreate_v2"));
    api.pop_current =
        reinterpret_cast<decltype(api.pop_current)>(os::library_symbol(lib, "cuCtxPopCurrent_v2"));
    api.destroy =
        reinterpret_cast<decltype(api.destroy)>(os::library_symbol(lib, "cuCtxDestroy_v2"));
    return api;
}

CUresult cycle_context(int device) noexcept {
    static const ContextApi api = load_context_api();
    if (!api.device_get || !api.create || !api.pop_current || !api.destroy) {
        return CUDA_ERROR_NOT_FOUND;
    }
    CUdevice dev{};
    if (const CUresult rc = api.device_get(&dev, device); rc != CUDA_SUCCESS) return rc;
    CUcontext ctx = nullptr;
    if (const CUresult rc = api.create(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev); rc != CUDA_SUCCESS) {
        return rc;
    }
    const CUresult popped = api.pop_current(nullptr);
    const CUresult destroyed = api.destroy(ctx);
    return popped != CUDA_SUCCESS ? popped : destroyed;
}

}  // namespace

bool pulse_clock(int device) noexcept {
    const CUresult rc = cycle_context(device);
    if (rc == CUDA_SUCCESS) return true;
    try {
        log::warn("idle clock hold off: cuda error " + std::to_string(static_cast<int>(rc)));
    } catch (...) {
    }
    return false;
}

}  // namespace seppia::cuda
