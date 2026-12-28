#include "core/check.h"
#include "cuda/check.h"
#include "kernels/common/quant_blocks.cuh"
#include "weights/tile_layout.h"
#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * sizeof(BlockIQ4_XS));
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * sizeof(BlockQ4_K));
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * sizeof(BlockQ2_K));
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * sizeof(BlockQ3_K));

template <QuantFormat k_fmt>
__global__ void __launch_bounds__(128, 2)
repack_s8tc_inplace_kernel(uint8_t* data, int n_sb) {
    static_assert(k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k ||
                  k_fmt == QuantFormat::q2_k || k_fmt == QuantFormat::q3_k);
    using TileT = MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = moe_s8tc_block_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t smem[];

    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * k_blk_bytes;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(weights::k_moe_s8tc_tile_rows) * row_bytes;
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

template <QuantFormat k_fmt>
__global__ void __launch_bounds__(128, 2)
repack_s8tc_wide_inplace_kernel(uint8_t* data, int n_sb) {
    static_assert(k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k ||
                  k_fmt == QuantFormat::q2_k || k_fmt == QuantFormat::q3_k);
    using TileT = MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = moe_s8tc_block_bytes(k_fmt);
    constexpr int k_blk_u16 = static_cast<int>(k_blk_bytes >> 1);
    constexpr std::size_t k_tile_bytes =
        static_cast<std::size_t>(weights::k_moe_s8tc_tile_rows) * k_blk_bytes;
    constexpr int k_tile_u4 = static_cast<int>(k_tile_bytes >> 4);
    static_assert((k_blk_bytes & 1u) == 0u);
    static_assert((k_tile_bytes & 15u) == 0u);

    alignas(16) __shared__ uint8_t tile_smem[4][k_tile_bytes];

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t strip_idx =
        static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(gridDim.x) +
        static_cast<std::size_t>(blockIdx.x);
    uint8_t* strip_ptr = data + strip_idx * strip_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_blocks = weights::k_moe_s8tc_tile_rows * n_sb;

    auto* strip_u16 = reinterpret_cast<uint16_t*>(strip_ptr);
    auto* tmp_u16 = reinterpret_cast<uint16_t*>(tile_smem[warp]);
    const auto src_of = [n_sb](int idx) noexcept { return (idx & 15) * n_sb + (idx >> 4); };

    for (int start = warp; start < total_blocks; start += 4) {
        const int first_src = src_of(start);
        if (first_src == start) continue;
        bool is_leader = true;
        int cur = first_src;
        while (cur != start) {
            if (cur < start) {
                is_leader = false;
                break;
            }
            cur = src_of(cur);
        }
        if (!is_leader) continue;

        for (int i = lane; i < k_blk_u16; i += 32) {
            tmp_u16[i] = strip_u16[static_cast<std::size_t>(start) * k_blk_u16 + i];
        }
        __syncwarp();
        cur = start;
        for (;;) {
            const int next_src = src_of(cur);
            if (next_src == start) break;
            for (int i = lane; i < k_blk_u16; i += 32) {
                strip_u16[static_cast<std::size_t>(cur) * k_blk_u16 + i] =
                    strip_u16[static_cast<std::size_t>(next_src) * k_blk_u16 + i];
            }
            __syncwarp();
            cur = next_src;
        }
        for (int i = lane; i < k_blk_u16; i += 32) {
            strip_u16[static_cast<std::size_t>(cur) * k_blk_u16 + i] = tmp_u16[i];
        }
        __syncwarp();
    }
    __syncthreads();

    auto* dst_tiles = reinterpret_cast<TileT*>(strip_ptr);
    uint8_t* warp_tile = tile_smem[warp];
    auto* warp_tile_u4 = reinterpret_cast<uint4*>(warp_tile);
    for (int sb = warp; sb < n_sb; sb += 4) {
        const auto* src_u4 =
            reinterpret_cast<const uint4*>(strip_ptr + static_cast<std::size_t>(sb) * k_tile_bytes);
        for (int i = lane; i < k_tile_u4; i += 32) {
            warp_tile_u4[i] = src_u4[i];
        }
        __syncwarp();
        s8tc_repack_lane<k_fmt>(warp_tile, k_blk_bytes, 0u, lane, dst_tiles + sb);
        __syncwarp();
    }
}

}  // namespace

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, QuantFormat format,
                         cudaStream_t stream) {
    SEPPIA_CHECK(data != nullptr, "moe::repack_s8tc_inplace: null data");
    SEPPIA_CHECK(experts > 0, "moe::repack_s8tc_inplace: experts must be > 0");
    SEPPIA_CHECK(supports_moe_s8tc(format, rows, cols),
                 "moe::repack_s8tc_inplace: unsupported format or shape");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(data) & 15u) == 0u,
                 "moe::repack_s8tc_inplace: data must be 16-byte aligned");

    const int n_strips = rows / weights::k_moe_s8tc_tile_rows;
    const int n_sb = cols / weights::k_moe_s8tc_tile_cols;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(weights::k_moe_s8tc_tile_rows) * static_cast<std::size_t>(n_sb) *
        moe_s8tc_block_bytes(format);
    const dim3 grid(static_cast<unsigned>(n_strips), static_cast<unsigned>(experts));
    auto* ptr = static_cast<uint8_t*>(data);

    constexpr std::size_t k_default_smem_bytes = 49152u;
    dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
        constexpr QuantFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        if (strip_bytes <= k_default_smem_bytes) {
            repack_s8tc_inplace_kernel<k_fmt><<<grid, 128, strip_bytes, stream>>>(ptr, n_sb);
        } else {
            repack_s8tc_wide_inplace_kernel<k_fmt><<<grid, 128, 0, stream>>>(ptr, n_sb);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
