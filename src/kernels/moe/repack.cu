#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * sizeof(BlockIQ4_XS));
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * sizeof(BlockQ4_K));
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * sizeof(BlockQ2_K));
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * sizeof(BlockQ3_K));

template <ExpertFormat k_fmt>
__global__ void __launch_bounds__(128, 2)
repack_s8tc_inplace_kernel(uint8_t* data, int n_sb) {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k ||
                  k_fmt == ExpertFormat::q2_k || k_fmt == ExpertFormat::q3_k);
    using TileT = MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = moe_s8tc_block_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t smem[];

    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * k_blk_bytes;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * row_bytes;
    const std::size_t strip_idx =
        static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(gridDim.x) +
        static_cast<std::size_t>(blockIdx.x);
    uint8_t* strip_ptr = data + strip_idx * strip_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_u4 = strip_bytes >> 4;
    const auto* src_u4 = reinterpret_cast<const uint4*>(strip_ptr);
    auto* smem_u4 = reinterpret_cast<uint4*>(smem);
    for (std::size_t i = static_cast<std::size_t>(tid); i < n_u4; i += 128u) {
        smem_u4[i] = src_u4[i];
    }
    // Fence SMEM staging before overwriting global memory in place.
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_tiles = reinterpret_cast<TileT*>(strip_ptr);

    for (int sb = warp; sb < n_sb; sb += 4) {
        const std::size_t sb_off = static_cast<std::size_t>(sb) * k_blk_bytes;
        s8tc_repack_lane<k_fmt>(smem, row_bytes, sb_off, lane, dst_tiles + sb);
    }
}

__global__ void __launch_bounds__(256, 2)
repack_mxfp4_row_to_col_g32_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   int rows, int n_groups) {
    constexpr int k_tile_d = 64;
    constexpr int k_half_tile_d = k_tile_d / 2;
    constexpr int k_blk_bytes = static_cast<int>(sizeof(BlockMXFP4));

    __shared__ uint8_t s_sc[k_tile_d];
    __shared__ uint8_t s_qs[k_tile_d][16];

    const int g = static_cast<int>(blockIdx.x);
    const int d_tile = static_cast<int>(blockIdx.y);
    const int e = static_cast<int>(blockIdx.z);
    const int d_base = d_tile * k_tile_d;
    const int j_base = d_tile * k_half_tile_d;
    const int half_d = rows >> 1;
    const std::size_t group_bytes = static_cast<std::size_t>(rows) * k_blk_bytes;
    const std::size_t exp_bytes = static_cast<std::size_t>(n_groups) * group_bytes;

    const uint8_t* const src_e = src + static_cast<std::size_t>(e) * exp_bytes;
    uint8_t* const dst_e = dst + static_cast<std::size_t>(e) * exp_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < k_tile_d) {
        const std::size_t blk_idx =
            static_cast<std::size_t>(d_base + tid) * static_cast<std::size_t>(n_groups) +
            static_cast<std::size_t>(g);
        s_sc[tid] = src_e[blk_idx * k_blk_bytes];
    }
    const int r_in = tid >> 4;
    const int m_in = tid & 15;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r_in + i * 16;
        const std::size_t blk_idx =
            static_cast<std::size_t>(d_base + r) * static_cast<std::size_t>(n_groups) +
            static_cast<std::size_t>(g);
        s_qs[r][m_in] = src_e[blk_idx * k_blk_bytes + 1 + m_in];
    }
    __syncthreads();

    uint8_t* const dst_g = dst_e + static_cast<std::size_t>(g) * group_bytes;
    if (tid < k_tile_d) {
        dst_g[d_base + tid] = s_sc[tid];
    }
    uint8_t* const dst_cols = dst_g + rows;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int k = idx >> 5;
        const int j_local = idx & 31;
        const int m = k & 15;
        const uint8_t q0 = s_qs[2 * j_local][m];
        const uint8_t q1 = s_qs[2 * j_local + 1][m];
        const uint8_t packed =
            (k < 16) ? static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4))
                     : static_cast<uint8_t>((q0 >> 4) | (q1 & 0xF0u));
        dst_cols[static_cast<std::size_t>(k) * half_d + j_base + j_local] = packed;
    }
}

}  // namespace

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, ExpertFormat format,
                         cudaStream_t stream) {
    SEPPIA_CHECK(data != nullptr, "moe::repack_s8tc_inplace: null data");
    SEPPIA_CHECK(experts > 0, "moe::repack_s8tc_inplace: experts must be > 0");
    SEPPIA_CHECK(supports_moe_s8tc(format, rows, cols),
                 "moe::repack_s8tc_inplace: unsupported format or shape");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(data) & 15u) == 0u,
                 "moe::repack_s8tc_inplace: data must be 16-byte aligned");

    const int n_strips = rows / k_moe_s8tc_tile_rows;
    const int n_sb = cols / k_moe_s8tc_tile_cols;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * static_cast<std::size_t>(n_sb) *
        moe_s8tc_block_bytes(format);
    const dim3 grid(static_cast<unsigned>(n_strips), static_cast<unsigned>(experts));
    auto* ptr = static_cast<uint8_t*>(data);

    dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
        repack_s8tc_inplace_kernel<std::decay_t<decltype(fmt_tag)>::value>
            <<<grid, 128, strip_bytes, stream>>>(ptr, n_sb);
    });
    CUDA_CHECK(cudaGetLastError());
}

void repack_mxfp4_col_g32_inplace(void* data, int experts, int rows, int cols,
                                  cudaStream_t stream) {
    SEPPIA_CHECK(data != nullptr, "moe::repack_mxfp4_col_g32_inplace: null data");
    SEPPIA_CHECK(experts > 0, "moe::repack_mxfp4_col_g32_inplace: experts must be > 0");
    SEPPIA_CHECK(rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 32) == 0,
                 "moe::repack_mxfp4_col_g32_inplace: invalid dimensions");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(data) & 15u) == 0u,
                 "moe::repack_mxfp4_col_g32_inplace: data must be 16-byte aligned");

    const int n_groups = cols / 32;
    const std::size_t exp_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_groups) * sizeof(BlockMXFP4);

    int batch = 1;
    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        constexpr std::size_t k_headroom = std::size_t{256} << 20;
        if (free_vram > k_headroom + 8u * exp_bytes) {
            batch = std::min(experts, 8);
        }
    } else {
        (void)cudaGetLastError();
    }

    cuda::DeviceBuffer scratch;
    if (batch > 1) {
        try {
            scratch = cuda::DeviceBuffer(static_cast<std::size_t>(batch) * exp_bytes);
        } catch (...) {
            batch = 1;
            scratch = cuda::DeviceBuffer(exp_bytes);
        }
    } else {
        scratch = cuda::DeviceBuffer(exp_bytes);
    }

    auto* base = static_cast<uint8_t*>(data);
    auto* tmp = static_cast<uint8_t*>(scratch.data());
    for (int e0 = 0; e0 < experts; e0 += batch) {
        const int cur = std::min(batch, experts - e0);
        const std::size_t cur_bytes = static_cast<std::size_t>(cur) * exp_bytes;
        uint8_t* const dst_e = base + static_cast<std::size_t>(e0) * exp_bytes;
        const dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>(rows / 64),
                        static_cast<unsigned>(cur));
        repack_mxfp4_row_to_col_g32_kernel<<<grid, 256, 0, stream>>>(dst_e, tmp, rows, n_groups);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(dst_e, tmp, cur_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    cuda::sync_setup(stream);
}

}  // namespace seppia::kernels::moe
