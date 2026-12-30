#pragma once

#include "cuda/check.h"
#include "cuda/buffer.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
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
    bool discrete = false;
    std::size_t pins0_bytes = 0;
    std::size_t free0_bytes = 0;

    VramScope() : pins0_bytes(cuda::PinnedHost::total_pinned_bytes()) {
        int dev = 0;
        int integrated = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
        discrete = (integrated == 0);
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0_bytes, &total_bytes));
    }

    void check_clean(const char* label) const {
        SEPPIA_TEST_CHECK(cuda::PinnedHost::total_pinned_bytes() == pins0_bytes);
        if (!discrete) return;
        const char* const under_san = std::getenv("SEPPIA_UNDER_SANITIZER");
        if (under_san != nullptr && under_san[0] == '1') return;
        std::size_t free_now_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_now_bytes, &total_bytes));
        constexpr std::size_t k_max_vram_drift_bytes = std::size_t{4} << 20;
        if (free_now_bytes + k_max_vram_drift_bytes < free0_bytes) {
            const double leaked_mib =
                static_cast<double>(free0_bytes - free_now_bytes) /
                static_cast<double>(std::size_t{1} << 20);
            seppia::test::fail_at(__FILE__, __LINE__,
                                  std::string(label) + ": VRAM leaked (" +
                                      std::to_string(leaked_mib) + " MiB > 4.0 MiB)");
        }
    }
};

}  // namespace seppia::test
