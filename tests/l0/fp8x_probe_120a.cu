#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "fp8x_probe_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/cuda_check.h"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/nvfp4_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::test::l0 {
namespace {

using namespace seppia::kernels;

__global__ void probe_fp8x_120a_kernel(uint32_t* out_bf_lo, uint32_t* out_bf_hi,
                                       uint32_t* out_splat_lo, uint32_t* out_splat_hi,
                                       uint32_t* out_e2m1_bf2) {
    const int i = static_cast<int>(threadIdx.x);
    const uint32_t pair_lo = static_cast<uint32_t>(i) | (0x38u << 8);
    const uint32_t pair_hi = 0x38u | (static_cast<uint32_t>(i) << 8);
    out_bf_lo[i] = fp8x::e4m3x2_to_bf16x2(pair_lo);
    out_bf_hi[i] = fp8x::e4m3x2_to_bf16x2(pair_hi);
    __nv_bfloat162 slo{}, shi{};
    nvfp4::e4m3x2_to_bf16x2_splat(static_cast<uint16_t>(pair_lo), slo, shi);
    out_splat_lo[i] = *reinterpret_cast<const uint32_t*>(&slo);
    out_splat_hi[i] = *reinterpret_cast<const uint32_t*>(&shi);
    if (i < 16) {
        const uint32_t packed = static_cast<uint32_t>(i) | (static_cast<uint32_t>(i ^ 8) << 4);
        uint32_t bf2[4];
        nvfp4::bf16x2_from_e2m1x4(packed, bf2);
        out_e2m1_bf2[i] = bf2[0];
    }
}

}  // namespace

void launch_fp8x_probe_120a(uint32_t* out_bf_lo, uint32_t* out_bf_hi, uint32_t* out_splat_lo,
                            uint32_t* out_splat_hi, uint32_t* out_e2m1_bf2, cudaStream_t stream) {
    probe_fp8x_120a_kernel<<<1, 256, 0, stream>>>(out_bf_lo, out_bf_hi, out_splat_lo, out_splat_hi,
                                                  out_e2m1_bf2);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::test::l0
