#pragma once

// Requires CUDA 13.4+ ptxas (13.1 left cache_hint operands uninitialized on some fills).
#ifndef SEPPIA_L2_HINTS
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SEPPIA_L2_HINTS 1
#else
#define SEPPIA_L2_HINTS 0
#endif
#endif

#include "core/check.h"
#include "core/perf.h"
#include "cuda/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <mutex>
#include <utility>

namespace seppia::cuda {

namespace detail {

struct L2PersistDeviceState {
    int refcount = 0;
    std::size_t active_bytes = 0;
};

struct L2PersistTable {
    static constexpr int k_max_devices = 32;
    std::mutex mu;
    std::array<L2PersistDeviceState, k_max_devices> devs{};
};

inline L2PersistTable& l2_persist_registry() noexcept {
    static L2PersistTable reg{};
    return reg;
}

inline bool is_stream_capturing(Stream stream) noexcept {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return status != cudaStreamCaptureStatusNone;
}

}  // namespace detail

struct L2WindowSpec {
    void* base_ptr = nullptr;
    std::size_t num_bytes = 0;
    float hit_ratio = 0.0f;
    cudaAccessProperty hit_prop = cudaAccessPropertyPersisting;
    cudaAccessProperty miss_prop = cudaAccessPropertyStreaming;
};

inline bool apply_l2_access_window(Stream stream, const L2WindowSpec& spec) noexcept {
    if (stream == nullptr || detail::is_stream_capturing(stream)) return false;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = (spec.num_bytes > 0) ? spec.base_ptr : nullptr;
    attr.accessPolicyWindow.num_bytes = (spec.base_ptr != nullptr) ? spec.num_bytes : 0;
    attr.accessPolicyWindow.hitRatio =
        (attr.accessPolicyWindow.num_bytes > 0) ? std::clamp(spec.hit_ratio, 0.0f, 1.0f) : 0.0f;
    attr.accessPolicyWindow.hitProp = spec.hit_prop;
    attr.accessPolicyWindow.missProp = spec.miss_prop;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline bool clear_l2_access_window(Stream stream) noexcept {
    return apply_l2_access_window(stream, L2WindowSpec{});
}

class L2PersistPartition {
  public:
    L2PersistPartition() noexcept = default;

    explicit L2PersistPartition(std::size_t bytes, int device = -1) {
        if (bytes == 0) return;
        int target_dev = device;
        if (target_dev < 0) {
            CUDA_CHECK(cudaGetDevice(&target_dev));
        }
        SEPPIA_CHECK(target_dev >= 0 && target_dev < detail::L2PersistTable::k_max_devices,
                     "cuda::L2PersistPartition: device index out of range");

        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto& st = reg.devs[static_cast<std::size_t>(target_dev)];
        if (st.refcount == 0) {
            DeviceGuard guard(target_dev);
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
            st.active_bytes = bytes;
        }
        ++st.refcount;
        device_ = target_dev;
        bytes_ = st.active_bytes;
        active_ = true;
    }

    ~L2PersistPartition() noexcept { reset(); }

    L2PersistPartition(const L2PersistPartition&) = delete;
    L2PersistPartition& operator=(const L2PersistPartition&) = delete;

    L2PersistPartition(L2PersistPartition&& other) noexcept
        : device_(std::exchange(other.device_, -1)),
          bytes_(std::exchange(other.bytes_, 0)),
          active_(std::exchange(other.active_, false)) {}

    L2PersistPartition& operator=(L2PersistPartition&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = std::exchange(other.device_, -1);
            bytes_ = std::exchange(other.bytes_, 0);
            active_ = std::exchange(other.active_, false);
        }
        return *this;
    }

    void reset() noexcept {
        if (!active_) return;
        const int target_dev = device_;
        device_ = -1;
        bytes_ = 0;
        active_ = false;
        if (target_dev < 0 || target_dev >= detail::L2PersistTable::k_max_devices) return;
        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto& st = reg.devs[static_cast<std::size_t>(target_dev)];
        if (st.refcount <= 0) return;
        --st.refcount;
        if (st.refcount == 0) {
            NothrowDeviceGuard guard(target_dev);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            st.active_bytes = 0;
        }
    }

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] int device() const noexcept { return device_; }

    [[nodiscard]] static int refcount(int device) noexcept {
        if (device < 0 || device >= detail::L2PersistTable::k_max_devices) return 0;
        auto& reg = detail::l2_persist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        return reg.devs[static_cast<std::size_t>(device)].refcount;
    }

  private:
    int device_ = -1;
    std::size_t bytes_ = 0;
    bool active_ = false;
};

class L2PersistSuspendGuard {
  public:
    explicit L2PersistSuspendGuard(Stream primary, Stream aux = nullptr) noexcept {
        suspend_stream(primary);
        if (aux != nullptr && aux != primary) {
            suspend_stream(aux);
        }
    }

    ~L2PersistSuspendGuard() noexcept {
        for (int i = count_ - 1; i >= 0; --i) {
            const Stream s = streams_[static_cast<std::size_t>(i)];
            if (s == nullptr || detail::is_stream_capturing(s)) continue;
            if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow,
                                       &saved_[static_cast<std::size_t>(i)]) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    L2PersistSuspendGuard(const L2PersistSuspendGuard&) = delete;
    L2PersistSuspendGuard& operator=(const L2PersistSuspendGuard&) = delete;
    L2PersistSuspendGuard(L2PersistSuspendGuard&&) = delete;
    L2PersistSuspendGuard& operator=(L2PersistSuspendGuard&&) = delete;

  private:
    void suspend_stream(Stream stream) noexcept {
        if (stream == nullptr || count_ >= 2 || detail::is_stream_capturing(stream)) return;
        cudaStreamAttrValue cur{};
        if (cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &cur) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (cur.accessPolicyWindow.num_bytes == 0) return;
        cudaStreamAttrValue zero = cur;
        zero.accessPolicyWindow.num_bytes = 0;
        zero.accessPolicyWindow.hitRatio = 0.0f;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &zero) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        const auto idx = static_cast<std::size_t>(count_);
        streams_[idx] = stream;
        saved_[idx] = cur;
        ++count_;
    }

    std::array<Stream, 2> streams_{};
    std::array<cudaStreamAttrValue, 2> saved_{};
    int count_ = 0;
};

}  // namespace seppia::cuda

namespace seppia::l2 {

struct PersistBudget {
    bool enabled = false;
    std::size_t l2_bytes = 0;
    std::size_t persisting_l2_max_bytes = 0;
    std::size_t access_policy_max_window_bytes = 0;
};

class Persist {
  public:
    Persist() noexcept = default;
    ~Persist() noexcept { reset(); }

    Persist(const Persist&) = delete;
    Persist& operator=(const Persist&) = delete;
    Persist(Persist&&) noexcept = default;
    Persist& operator=(Persist&&) noexcept = default;

    void configure(const PersistBudget& budget, void* base_ptr, std::size_t rec_bytes,
                   std::size_t total_state_bytes, Stream primary, Stream aux = nullptr) {
        reset();
        if (budget.enabled && base_ptr != nullptr && rec_bytes > 0 &&
            budget.persisting_l2_max_bytes > 0 && total_state_bytes * 10u <= budget.l2_bytes * 9u) {
            const std::size_t max_win = budget.access_policy_max_window_bytes > 0
                                            ? budget.access_policy_max_window_bytes
                                            : rec_bytes;
            const std::size_t win_bytes = std::min(rec_bytes, max_win);
            const std::size_t part_bytes = std::min(win_bytes, budget.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                partition_ = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = base_ptr,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(primary, spec)) {
                    if (aux != nullptr) (void)cuda::apply_l2_access_window(aux, spec);
                    spec_ = spec;
                    window_bytes_ = win_bytes;
                    suspended_ = false;
                    perf::state().l2_persist.hit(true);
                } else {
                    partition_.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (!budget.enabled) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (total_state_bytes * 10u > budget.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }
    }

    void set_suspended(bool suspend, Stream primary, Stream aux = nullptr) noexcept {
        if (window_bytes_ == 0 || suspended_ == suspend) return;
        if (suspend) {
            cuda::clear_l2_access_window(primary);
            if (aux != nullptr) cuda::clear_l2_access_window(aux);
        } else {
            (void)cuda::apply_l2_access_window(primary, spec_);
            if (aux != nullptr) (void)cuda::apply_l2_access_window(aux, spec_);
        }
        suspended_ = suspend;
    }

    void reset() noexcept {
        partition_.reset();
        spec_ = {};
        window_bytes_ = 0;
        suspended_ = false;
    }

    [[nodiscard]] bool active() const noexcept { return partition_.active(); }
    [[nodiscard]] std::size_t window_bytes() const noexcept { return window_bytes_; }
    [[nodiscard]] static int refcount(int device) noexcept {
        return cuda::L2PersistPartition::refcount(device);
    }

  private:
    cuda::L2PersistPartition partition_;
    cuda::L2WindowSpec spec_{};
    std::size_t window_bytes_ = 0;
    bool suspended_ = false;
};

}  // namespace seppia::l2
