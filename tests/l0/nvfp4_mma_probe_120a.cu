#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "nvfp4_mma_probe_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/cuda_check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <cstdint>

namespace seppia::test::l0 {
namespace {

using namespace seppia::kernels;
using namespace seppia::kernels::moe::detail;

template <int kTidA, int kTidB>
__global__ void probe_nvfp4_mma_kernel(const uint8_t* __restrict__ a_codes,
                                       const uint8_t* __restrict__ a_scales,
                                       const uint8_t* __restrict__ b_codes,
                                       const uint8_t* __restrict__ b_scales,
                                       float* __restrict__ out_c) {
    __shared__ __align__(128) uint8_t a_smem[16 * 32];
    __shared__ __align__(128) uint8_t b_smem[8 * 32];

    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2;
    const int c = lane & 3;

    *reinterpret_cast<uint4*>(a_smem + lane * 16) =
        *reinterpret_cast<const uint4*>(a_codes + lane * 16);
    if (lane < 16) {
        *reinterpret_cast<uint4*>(b_smem + lane * 16) =
            *reinterpret_cast<const uint4*>(b_codes + lane * 16);
    }
    __syncthreads();

    uint32_t a_frag[4];
    ldmatrix_x4(a_frag, smem_addr(a_smem + (lane & 15) * 32 + (lane >> 4) * 16));
    uint32_t b_frag[2];
    ldmatrix_x2(b_frag, smem_addr(b_smem + (lane & 7) * 32 + ((lane >> 3) & 1) * 16));

    uint32_t sfa = 0u;
    if (c == 2 * kTidA) {
        sfa = *reinterpret_cast<const uint32_t*>(a_scales + g * 4);
    } else if (c == 2 * kTidA + 1) {
        sfa = *reinterpret_cast<const uint32_t*>(a_scales + (g + 8) * 4);
    }
    uint32_t sfb = 0u;
    if (c == kTidB) {
        sfb = *reinterpret_cast<const uint32_t*>(b_scales + g * 4);
    }

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if SEPPIA_HAS_SM120_FAMILY
    mma_m16n8k64_nvfp4<0, kTidA, 0, kTidB>(d, a_frag, b_frag[0], b_frag[1], sfa, sfb);
#else
    (void)a_frag;
    (void)b_frag;
    (void)sfa;
    (void)sfb;
#endif
    out_c[g * 8 + c * 2 + 0] = d[0];
    out_c[g * 8 + c * 2 + 1] = d[1];
    out_c[(g + 8) * 8 + c * 2 + 0] = d[2];
    out_c[(g + 8) * 8 + c * 2 + 1] = d[3];
}

__global__ void probe_e2m1_cvt_kernel(const float* __restrict__ in_f32,
                                      uint32_t* __restrict__ out_u32) {
#if SEPPIA_HAS_SM120_FAMILY
    out_u32[0] = f32x8_to_e2m1x8(in_f32[0], in_f32[1], in_f32[2], in_f32[3], in_f32[4], in_f32[5],
                                 in_f32[6], in_f32[7]);
#else
    (void)in_f32;
    out_u32[0] = 0u;
#endif
}

}  // namespace

void launch_nvfp4_mma_probe_120a(int tid_a, int tid_b, const uint8_t* a_codes,
                                 const uint8_t* a_scales, const uint8_t* b_codes,
                                 const uint8_t* b_scales, float* out_c, cudaStream_t stream) {
    dispatch_bool(tid_a == 1, [&](auto ta_c) {
        constexpr int k_ta = std::decay_t<decltype(ta_c)>::value ? 1 : 0;
        switch (tid_b) {
            case 0:
                probe_nvfp4_mma_kernel<k_ta, 0><<<1, 32, 0, stream>>>(a_codes, a_scales, b_codes,
                                                                      b_scales, out_c);
                break;
            case 1:
                probe_nvfp4_mma_kernel<k_ta, 1><<<1, 32, 0, stream>>>(a_codes, a_scales, b_codes,
                                                                      b_scales, out_c);
                break;
            case 2:
                probe_nvfp4_mma_kernel<k_ta, 2><<<1, 32, 0, stream>>>(a_codes, a_scales, b_codes,
                                                                      b_scales, out_c);
                break;
            default:
                probe_nvfp4_mma_kernel<k_ta, 3><<<1, 32, 0, stream>>>(a_codes, a_scales, b_codes,
                                                                      b_scales, out_c);
                break;
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_cvt_probe_120a(const float* in_f32, uint32_t* out_u32, cudaStream_t stream) {
    probe_e2m1_cvt_kernel<<<1, 1, 0, stream>>>(in_f32, out_u32);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::test::l0
