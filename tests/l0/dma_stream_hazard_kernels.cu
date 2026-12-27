#include "dma_stream_hazard_kernels.h"

#include "core/cuda_check.h"

#include <cuda_runtime.h>

namespace seppia::test::dma_hazard {
namespace {

__device__ __forceinline__ void sys_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(const uint32_t* ptr) {
    uint32_t val = 0;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ void clock_delay_kernel(uint64_t cycles, uint64_t* __restrict__ sink) {
    const long long start = clock64();
    long long now = start;
    while (static_cast<uint64_t>(now - start) < cycles) {
        now = clock64();
    }
    if (sink != nullptr) *sink = static_cast<uint64_t>(now - start);
}

__global__ void fill_pattern_kernel(uint32_t* __restrict__ dst, std::size_t count, uint32_t seed) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < count) {
        dst[idx] = seed ^ static_cast<uint32_t>(idx * 2654435761u);
    }
}

__global__ void ring_doorbell_kernel(kernels::moe::MoeBell* __restrict__ bell, uint32_t ticket,
                                     uint32_t meta, uint64_t max_wait_cycles,
                                     uint32_t* __restrict__ observed_done) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(&bell->meta), "r"(meta) : "memory");
    sys_store_release_u32(&bell->ring_ticket, ticket);
    const long long start = clock64();
    uint32_t done = 0;
    while (static_cast<uint64_t>(clock64() - start) < max_wait_cycles) {
        done = sys_load_acquire_u32(&bell->done_ticket);
        if (done == ticket) break;
        if (sys_load_acquire_u32(&bell->abort) != 0u) break;
    }
    if (observed_done != nullptr) *observed_done = done;
}

}  // namespace

void launch_clock_delay(uint64_t cycles, uint64_t* sink_dev, Stream stream) {
    clock_delay_kernel<<<1, 1, 0, stream>>>(cycles, sink_dev);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fill_pattern(uint32_t* dst_dev, std::size_t count, uint32_t seed, Stream stream) {
    if (count == 0) return;
    constexpr int k_threads = 256;
    const unsigned int blocks =
        static_cast<unsigned int>((count + static_cast<std::size_t>(k_threads) - 1u) /
                                  static_cast<std::size_t>(k_threads));
    fill_pattern_kernel<<<blocks, k_threads, 0, stream>>>(dst_dev, count, seed);
    CUDA_CHECK(cudaGetLastError());
}

void launch_ring_doorbell(kernels::moe::MoeBell* bell_dev, uint32_t ticket, uint32_t meta,
                          uint64_t max_wait_cycles, uint32_t* observed_done_dev, Stream stream) {
    ring_doorbell_kernel<<<1, 1, 0, stream>>>(bell_dev, ticket, meta, max_wait_cycles,
                                              observed_done_dev);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::test::dma_hazard
