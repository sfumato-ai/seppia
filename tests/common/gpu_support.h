#pragma once

#include "core/os.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/probe.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>

namespace seppia::test {

inline bool require_gpu() noexcept {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        std::printf("SKIP: cudaSetDevice(0) failed\n");
        return false;
    }
    return true;
}

template <class Fn>
inline int run_gpu(const char* name, Fn&& fn) {
    if (!require_gpu()) return k_skip_code;
    return run(name, std::forward<Fn>(fn));
}

struct VramScope {
    int dev = 0;
    bool discrete = false;
    std::size_t max_drift_bytes = std::size_t{4} << 20;
    std::size_t pins0_bytes = 0;
    std::size_t owned0_bytes = 0;
    std::size_t pending0_bytes = 0;
    std::size_t free0_bytes = 0;
    std::optional<std::size_t> proc0_bytes;

    explicit VramScope(std::size_t max_drift = std::size_t{4} << 20)
        : max_drift_bytes(max_drift), pins0_bytes(cuda::PinnedHost::total_pinned_bytes()) {
        CUDA_CHECK(cudaGetDevice(&dev));
        int integrated = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
        discrete = (integrated == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cuda::trim_device_mem_pools(nullptr);
        const auto [owned, pending] = read_ledger(dev);
        owned0_bytes = owned;
        pending0_bytes = pending;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0_bytes, &total_bytes));
        if (discrete && !seppia::env::flag("SEPPIA_UNDER_SANITIZER").value_or(false)) {
            proc0_bytes = cuda::process_usage_bytes(dev);
        }
    }

    void check_clean(const char* label) const {
        CUDA_CHECK(cudaDeviceSynchronize());
        cuda::trim_device_mem_pools(nullptr);
        SEPPIA_TEST_CHECK(cuda::PinnedHost::total_pinned_bytes() == pins0_bytes);
        const auto [owned_now, pending_now] = read_ledger(dev);
        if (owned_now != owned0_bytes || pending_now != pending0_bytes) {
            seppia::test::fail_at(
                __FILE__, __LINE__,
                std::string(label) + ": device ledger leaked (owned " +
                    std::to_string(owned0_bytes) + " -> " + std::to_string(owned_now) +
                    ", pending " + std::to_string(pending0_bytes) + " -> " +
                    std::to_string(pending_now) + ")");
        }
        if (!discrete) return;
        if (seppia::env::flag("SEPPIA_UNDER_SANITIZER").value_or(false)) return;
        const double limit_mib =
            static_cast<double>(max_drift_bytes) / static_cast<double>(std::size_t{1} << 20);
        if (proc0_bytes.has_value()) {
            const auto proc_now = cuda::process_usage_bytes(dev);
            if (proc_now.has_value()) {
                if (*proc_now > *proc0_bytes + max_drift_bytes) {
                    const double leaked_mib =
                        static_cast<double>(*proc_now - *proc0_bytes) /
                        static_cast<double>(std::size_t{1} << 20);
                    seppia::test::fail_at(__FILE__, __LINE__,
                                          std::string(label) + ": process VRAM leaked (" +
                                              std::to_string(leaked_mib) + " MiB > " +
                                              std::to_string(limit_mib) + " MiB)");
                }
                return;
            }
        }
        std::size_t free_now_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_now_bytes, &total_bytes));
        if (free_now_bytes + max_drift_bytes < free0_bytes) {
            const double leaked_mib =
                static_cast<double>(free0_bytes - free_now_bytes) /
                static_cast<double>(std::size_t{1} << 20);
            seppia::test::fail_at(__FILE__, __LINE__,
                                  std::string(label) + ": VRAM leaked (" +
                                      std::to_string(leaked_mib) + " MiB > " +
                                      std::to_string(limit_mib) + " MiB)");
        }
    }

  private:
    static std::pair<std::size_t, std::size_t> read_ledger(int device) {
        const auto snap = cuda::memory_ledger().probe({mem::ResourceKind::device, device});
        if (!snap) return {0, 0};
        return {snap->account.owned_bytes, snap->account.pending_owned_bytes};
    }
};

}  // namespace seppia::test
