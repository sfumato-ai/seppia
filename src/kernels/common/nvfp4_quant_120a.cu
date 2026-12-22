#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "nvfp4_quant_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "kernels/common/nvfp4_quant.cuh"

namespace seppia::kernels::nvfp4 {
namespace {

__global__ void __launch_bounds__(256)
quantize_warp_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                     uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                     float* __restrict__ out_factors) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    float blk_amax = 0.0f;
    if (lane < n_blks) {
        v0 = pdl_load_gpu_relaxed_u4(xr + 2 * lane);
        v1 = pdl_load_gpu_relaxed_u4(xr + 2 * lane + 1);
        blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
    }
    const float row_amax = warp_reduce_max(blk_amax);
    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(row_amax, row_factor, inv_row_factor);
    if (lane == 0) out_factors[row] = row_factor;
    if (lane < n_blks) {
        auto* qr = reinterpret_cast<uint2*>(
            out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
        uint8_t* sr =
            out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + lane, sr + lane);
    }
}

template <int k_threads>
__global__ void __launch_bounds__(k_threads)
quantize_cta_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                    float* __restrict__ out_factors) {
    constexpr int k_warps = k_threads / 32;
    __shared__ float sm[k_warps];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    float blk_amax = 0.0f;
    if (tid < n_blks) {
        v0 = pdl_load_gpu_relaxed_u4(xr + 2 * tid);
        v1 = pdl_load_gpu_relaxed_u4(xr + 2 * tid + 1);
        blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
    }

    const float wmax = warp_reduce_max(blk_amax);
    if (lane == 0) sm[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float best = lane < k_warps ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = k_warps / 2; off > 0; off >>= 1) {
            best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
        }
        if (lane == 0) sm[0] = best;
    }
    __syncthreads();

    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(sm[0], row_factor, inv_row_factor);
    if (tid == 0) out_factors[row] = row_factor;
    if (tid < n_blks) {
        auto* qr = reinterpret_cast<uint2*>(
            out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
        uint8_t* sr =
            out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + tid, sr + tid);
    }
}

__global__ void __launch_bounds__(256)
quantize_large_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                      uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                      float* __restrict__ out_factors) {
    __shared__ float sm[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    float local_amax = 0.0f;
    for (int blk = tid; blk < n_blks; blk += 256) {
        const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
        const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
        local_amax = fmaxf(local_amax, fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1)));
    }
    const float row_amax = block_reduce_max_256(local_amax, sm, 0.0f);
    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(row_amax, row_factor, inv_row_factor);
    if (tid == 0) out_factors[row] = row_factor;

    auto* qr = reinterpret_cast<uint2*>(
        out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
    uint8_t* sr = out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
    for (int blk = tid; blk < n_blks; blk += 256) {
        const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
        const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
        const float blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + blk, sr + blk);
    }
}

}  // namespace

void launch_quantize_bf16(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                          uint8_t* out_scales, float* out_factors, cudaStream_t stream,
                          const char* tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16) == 0, tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_codes != nullptr && out_scales != nullptr &&
                     out_factors != nullptr,
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_codes) & 7u) == 0u,
                 tag);

    const int n_blks = cols / 16;
    if (n_blks <= 32) {
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        quantize_warp_kernel<<<grid, 256, 0, stream>>>(x_bf16, rows, n_blks, out_codes, out_scales,
                                                       out_factors);
    } else if (n_blks <= 128) {
        quantize_cta_kernel<128><<<static_cast<unsigned>(rows), 128, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else if (n_blks <= 256) {
        quantize_cta_kernel<256><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else if (n_blks <= 512) {
        quantize_cta_kernel<512><<<static_cast<unsigned>(rows), 512, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else {
        quantize_large_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::nvfp4
