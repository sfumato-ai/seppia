#pragma once

#include "core/capacity_host.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::cuda {

static_assert(static_cast<int>(cudaSuccess) == 0);
static_assert(static_cast<int>(cudaErrorMemoryAllocation) == 2);
static_assert(static_cast<int>(cudaErrorInitializationError) == 3);
static_assert(static_cast<int>(cudaErrorCudartUnloading) == 4);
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
static_assert(static_cast<int>(cudaErrorSystemDriverMismatch) == 803);
static_assert(static_cast<int>(cudaErrorUnknown) == 999);

constexpr bool is_fatal_error(cudaError_t error) noexcept {
    return is_fatal_cuda_error_code(static_cast<int>(error));
}

inline void clear_nonfatal_error() noexcept {
    const cudaError_t sticky = cudaPeekAtLastError();
    if (sticky != cudaSuccess && !is_fatal_error(sticky)) {
        (void)cudaGetLastError();
    }
}

class Error : public seppia::DeviceError {
  public:
    Error(cudaError_t error, const std::string& message)
        : DeviceError(static_cast<int>(error), is_fatal_error(error), message) {}

    Error(cudaError_t error, bool force_fatal, const std::string& message)
        : DeviceError(static_cast<int>(error), force_fatal || is_fatal_error(error), message) {}
};

inline void check(cudaError_t error, const char* expr, const char* file, int line) {
    if (error != cudaSuccess) {
        throw Error(error, std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
                               cudaGetErrorName(error) + ": " + cudaGetErrorString(error));
    }
}

inline void check_driver(int code, const char* error_name, const char* what,
                         bool force_fatal = false) {
    if (code == 0) return;
    const bool fatal = force_fatal || is_fatal_cuda_error_code(code);
    throw seppia::DeviceError(code, fatal,
                              std::string(what) + " failed: " +
                                  (error_name != nullptr ? error_name : "unknown"));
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

inline void bind_thread_device(int target_device) {
    if (target_device < 0) return;
    check(cudaSetDevice(target_device), "cudaSetDevice", __FILE__, __LINE__);
}

class [[nodiscard]] DeviceGuard {
  public:
    explicit DeviceGuard(int target_device) {
        if (target_device < 0) return;
        check(cudaGetDevice(&prev_device_), "cudaGetDevice", __FILE__, __LINE__);
        active_device_ = target_device;
        if (target_device != prev_device_) {
            check(cudaSetDevice(target_device), "cudaSetDevice", __FILE__, __LINE__);
            switched_ = true;
        }
    }
    ~DeviceGuard() noexcept {
        if (switched_ && cudaSetDevice(prev_device_) != cudaSuccess) {
            clear_nonfatal_error();
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

    int device() const noexcept { return active_device_; }

  private:
    int prev_device_ = -1;
    int active_device_ = -1;
    bool switched_ = false;
};

class [[nodiscard]] NothrowDeviceGuard {
  public:
    explicit NothrowDeviceGuard(int target_device) noexcept {
        if (target_device < 0) {
            ok_ = true;
            return;
        }
        if (cudaGetDevice(&prev_device_) != cudaSuccess) {
            clear_nonfatal_error();
            return;
        }
        if (target_device != prev_device_) {
            if (cudaSetDevice(target_device) == cudaSuccess) {
                switched_ = true;
                active_device_ = target_device;
                ok_ = true;
            } else {
                clear_nonfatal_error();
            }
        } else {
            active_device_ = prev_device_;
            ok_ = true;
        }
    }
    ~NothrowDeviceGuard() noexcept {
        if (switched_ && cudaSetDevice(prev_device_) != cudaSuccess) {
            clear_nonfatal_error();
        }
    }
    NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
    NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

    bool ok() const noexcept { return ok_; }
    int device() const noexcept { return active_device_; }

  private:
    int prev_device_ = -1;
    int active_device_ = -1;
    bool switched_ = false;
    bool ok_ = false;
};

class [[nodiscard]] StreamDrain {
  public:
    StreamDrain() noexcept = default;
    explicit StreamDrain(Stream stream, int device = -1) noexcept
        : stream_(stream), device_(device), armed_(stream != nullptr) {}
    ~StreamDrain() noexcept { drain_now(); }

    StreamDrain(const StreamDrain&) = delete;
    StreamDrain& operator=(const StreamDrain&) = delete;
    StreamDrain(StreamDrain&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr)),
          device_(std::exchange(other.device_, -1)),
          armed_(std::exchange(other.armed_, false)) {}
    StreamDrain& operator=(StreamDrain&& other) noexcept {
        if (this != &other) {
            drain_now();
            stream_ = std::exchange(other.stream_, nullptr);
            device_ = std::exchange(other.device_, -1);
            armed_ = std::exchange(other.armed_, false);
        }
        return *this;
    }

    void disarm() noexcept { armed_ = false; }
    void commit() noexcept { armed_ = false; }
    bool is_armed() const noexcept { return armed_; }

    void drain_now() noexcept {
        if (!armed_) return;
        armed_ = false;
        NothrowDeviceGuard guard(device_);
        drain_teardown(stream_);
    }

  private:
    Stream stream_ = nullptr;
    int device_ = -1;
    bool armed_ = false;
};

static_assert(!std::is_polymorphic_v<DeviceGuard>);
static_assert(!std::is_polymorphic_v<NothrowDeviceGuard>);
static_assert(!std::is_polymorphic_v<StreamDrain>);

inline bool is_device_healthy_after_os_error(int device) noexcept {
    const cudaError_t sticky = cudaPeekAtLastError();
    if (is_fatal_error(sticky)) return false;
    if (sticky == cudaErrorOperatingSystem) (void)cudaGetLastError();
    NothrowDeviceGuard guard(device);
    if (device >= 0 && !guard.ok()) return false;
    const cudaError_t q = cudaStreamQuery(nullptr);
    if (q != cudaSuccess && q != cudaErrorNotReady) {
        if (is_fatal_error(q)) return false;
        clear_nonfatal_error();
        return false;
    }
    int target = device;
    if (target < 0 && cudaGetDevice(&target) != cudaSuccess) {
        clear_nonfatal_error();
        return false;
    }
    int bus_id = 0;
    if (cudaDeviceGetAttribute(&bus_id, cudaDevAttrPciBusId, target) != cudaSuccess) {
        clear_nonfatal_error();
        return false;
    }
    return true;
}

}  // namespace seppia::cuda

#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)
