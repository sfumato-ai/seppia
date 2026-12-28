#include "cuda/l2_window.h"

#include <cuda_runtime.h>

namespace seppia::cuda::detail {
namespace {

__global__ void cluster_probe_kernel() {}

}  // namespace

cudaError_t probe_kernel_image() noexcept {
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, cluster_probe_kernel);
    if (err != cudaSuccess) (void)cudaGetLastError();
    return err;
}

int max_potential_cluster_size() noexcept {
    int max_cluster = 1;
#if CUDART_VERSION >= 11080
    if (cudaFuncSetAttribute(cluster_probe_kernel,
                             cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(16);
    cfg.blockDim = dim3(128);
    if (cudaOccupancyMaxPotentialClusterSize(&max_cluster, cluster_probe_kernel, &cfg) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        max_cluster = 1;
    }
#endif
    return max_cluster;
}

bool l2_hints_enabled() noexcept { return SEPPIA_L2_HINTS != 0; }

int cuda_toolkit_version() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
    return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
    return CUDART_VERSION;
#endif
}

}  // namespace seppia::cuda::detail
