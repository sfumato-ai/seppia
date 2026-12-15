#include <cuda_runtime.h>

namespace seppia::gpu::detail {

namespace {

__global__ void cluster_probe_kernel() {}

}  // namespace

const char* probe_kernel_image_error() noexcept {
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, cluster_probe_kernel);
    if (err == cudaSuccess) return nullptr;
    (void)cudaGetLastError();
    return cudaGetErrorName(err);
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

}  // namespace seppia::gpu::detail
