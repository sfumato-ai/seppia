#pragma once

#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace seppia::cuda {

constexpr bool is_fatal_error(cudaError_t error) noexcept {
    switch (error) {
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorLaunchFailure:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorHardwareStackError:
        case cudaErrorAssert:
        case cudaErrorECCUncorrectable:
        case cudaErrorDevicesUnavailable:
        case cudaErrorNoDevice:
        case cudaErrorUnknown:
        case cudaErrorSystemNotReady:
        case cudaErrorContextIsDestroyed:
        case cudaErrorDeviceUninitialized:
            return true;
        default:
            return false;
    }
}

class Error : public seppia::DeviceError {
  public:
    Error(cudaError_t error, const std::string& message)
        : DeviceError(static_cast<int>(error), is_fatal_error(error), message),
          cuda_error_(error) {}

    cudaError_t cuda_error() const noexcept { return cuda_error_; }

  private:
    cudaError_t cuda_error_ = cudaSuccess;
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
