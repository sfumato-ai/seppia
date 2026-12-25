#pragma once

#include "core/capacity_host.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace seppia::cuda {

static_assert(static_cast<int>(cudaSuccess) == 0);
static_assert(static_cast<int>(cudaErrorMemoryAllocation) == 2);
static_assert(static_cast<int>(cudaErrorInsufficientDriver) == 35);
static_assert(static_cast<int>(cudaErrorDevicesUnavailable) == 46);
static_assert(static_cast<int>(cudaErrorNoDevice) == 100);
static_assert(static_cast<int>(cudaErrorDeviceUninitialized) == 201);
static_assert(static_cast<int>(cudaErrorECCUncorrectable) == 214);
static_assert(static_cast<int>(cudaErrorOperatingSystem) == 304);
static_assert(static_cast<int>(cudaErrorIllegalAddress) == 700);
static_assert(static_cast<int>(cudaErrorLaunchTimeout) == 702);
static_assert(static_cast<int>(cudaErrorContextIsDestroyed) == 709);
static_assert(static_cast<int>(cudaErrorAssert) == 710);
static_assert(static_cast<int>(cudaErrorHardwareStackError) == 714);
static_assert(static_cast<int>(cudaErrorIllegalInstruction) == 715);
static_assert(static_cast<int>(cudaErrorMisalignedAddress) == 716);
static_assert(static_cast<int>(cudaErrorInvalidAddressSpace) == 717);
static_assert(static_cast<int>(cudaErrorInvalidPc) == 718);
static_assert(static_cast<int>(cudaErrorLaunchFailure) == 719);
static_assert(static_cast<int>(cudaErrorNotSupported) == 801);
static_assert(static_cast<int>(cudaErrorSystemNotReady) == 802);
static_assert(static_cast<int>(cudaErrorUnknown) == 999);

constexpr bool is_fatal_error(cudaError_t error) noexcept {
    return is_fatal_cuda_error_code(static_cast<int>(error));
}

class Error : public seppia::DeviceError {
  public:
    Error(cudaError_t error, const std::string& message)
        : DeviceError(static_cast<int>(error), is_fatal_error(error), message) {}
};

inline void check(cudaError_t error, const char* expr, const char* file, int line) {
    if (error != cudaSuccess) {
        throw Error(error, std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
                               cudaGetErrorName(error) + ": " + cudaGetErrorString(error));
    }
}

inline void sync_download(Stream stream) {
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize", __FILE__, __LINE__);
}

inline void sync_setup(Stream stream) {
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize", __FILE__, __LINE__);
}

inline void drain_teardown(Stream stream) noexcept {
    if (stream != nullptr) (void)cudaStreamSynchronize(stream);
}

class DeviceGuard {
  public:
    explicit DeviceGuard(int target_device) {
        if (target_device < 0) return;
        check(cudaGetDevice(&prev_device_), "cudaGetDevice", __FILE__, __LINE__);
        if (target_device != prev_device_) {
            check(cudaSetDevice(target_device), "cudaSetDevice", __FILE__, __LINE__);
            switched_ = true;
        }
    }
    ~DeviceGuard() noexcept {
        if (switched_ && cudaSetDevice(prev_device_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_device_ = -1;
    bool switched_ = false;
};

class NothrowDeviceGuard {
  public:
    explicit NothrowDeviceGuard(int target_device) noexcept {
        if (target_device < 0) return;
        if (cudaGetDevice(&prev_device_) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (target_device != prev_device_) {
            if (cudaSetDevice(target_device) == cudaSuccess) {
                switched_ = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    ~NothrowDeviceGuard() noexcept {
        if (switched_ && cudaSetDevice(prev_device_) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
    NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

  private:
    int prev_device_ = -1;
    bool switched_ = false;
};

}  // namespace seppia::cuda

#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)
