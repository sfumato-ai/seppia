#include "models/inkling2/kernels/draft/draft.h"

#include "core/check.h"
#include "models/inkling2/kernels/draft/device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {
namespace {

constexpr int k_fold_m = 16;
constexpr int k_fold_n = 64;
constexpr int k_fold_k = 64;
constexpr int k_fold_threads = 128;
constexpr int k_small_splitk = 8;
static_assert(k_hidden % k_fold_k == 0 && k_rank % k_fold_n == 0 &&
              k_hidden % k_small_splitk == 0 && k_hidden % 256 == 0);

__device__ __forceinline__ float load_unembed_f32(const void* unembed, const float* scales,
                                                  int row, int k) {
    if (scales == nullptr) {
        return bf16_bits_to_f32(
            static_cast<const uint16_t*>(unembed)[std::size_t(row) * k_hidden + k]);
    }
    const uint8_t q = static_cast<const uint8_t*>(unembed)[std::size_t(row) * k_hidden + k];
    const float f = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(q)).x;
    return round_bf16(__fmul_rn(f, scales[row]));
}

__device__ __forceinline__ uint4 load_unembed_fp8_bf16x8(const uint8_t* unembed,
                                                         const float* scales, int row, int k) {
    const uint2 q = *reinterpret_cast<const uint2*>(unembed + std::size_t(row) * k_hidden + k);
    const float sc = scales[row];
    const float2 a0 = fp8x::e4m3x2_to_f32x2(q.x);
    const float2 a1 = fp8x::e4m3x2_to_f32x2(q.x >> 16);
    const float2 a2 = fp8x::e4m3x2_to_f32x2(q.y);
    const float2 a3 = fp8x::e4m3x2_to_f32x2(q.y >> 16);
    return make_uint4(pack_bf16x2(__fmul_rn(a0.x, sc), __fmul_rn(a0.y, sc)),
                      pack_bf16x2(__fmul_rn(a1.x, sc), __fmul_rn(a1.y, sc)),
                      pack_bf16x2(__fmul_rn(a2.x, sc), __fmul_rn(a2.y, sc)),
                      pack_bf16x2(__fmul_rn(a3.x, sc), __fmul_rn(a3.y, sc)));
}

template <bool k_fp8>
__global__ void __launch_bounds__(k_fold_threads, 4)
    fold_w_bulk_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                       const uint16_t* __restrict__ hw, uint16_t* __restrict__ fold_w) {
    __shared__ __align__(16) uint16_t us[2][k_fold_m * k_fold_k];
    __shared__ __align__(16) uint16_t hs[2][k_fold_k * k_fold_n];

    const int r0 = static_cast<int>(blockIdx.x) * k_fold_m;
    const int n0 = static_cast<int>(blockIdx.y) * k_fold_n;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane >> 3;
    const int lr = lane & 7;
    const int load_r = tid >> 3;
    const int load_c = tid & 7;

    auto load_stage = [&](int stage, int k0) {
        uint16_t* u_dst = &us[stage][swizzle_chunk<8>(load_r, load_c)];
        const bool live = r0 + load_r < rows;
        if constexpr (k_fp8) {
            *reinterpret_cast<uint4*>(u_dst) =
                live ? load_unembed_fp8_bf16x8(static_cast<const uint8_t*>(unembed), scales,
                                               r0 + load_r, k0 + 8 * load_c)
                     : make_uint4(0, 0, 0, 0);
        } else {
            const uint16_t* u_src =
                live ? (static_cast<const uint16_t*>(unembed) +
                        std::size_t(r0 + load_r) * k_hidden + k0 + 8 * load_c)
                     : static_cast<const uint16_t*>(unembed);
            cp_async16(u_dst, u_src, live ? 16 : 0);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kr = j * 16 + load_r;
            cp_async16(&hs[stage][swizzle_chunk<8>(kr, load_c)],
                       hw + std::size_t(k0 + kr) * k_rank + n0 + 8 * load_c);
        }
        cp_async_commit();
    };

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    constexpr int k_steps = k_hidden / k_fold_k;
    load_stage(0, 0);
    for (int step = 0; step < k_steps; ++step) {
        const int cur = step & 1;
        if (step + 1 < k_steps) {
            load_stage(cur ^ 1, (step + 1) * k_fold_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[4];
            uint32_t b[4];
            ldmatrix_x4(a, &us[cur][swizzle_chunk<8>(8 * (lm & 1) + lr, 2 * ks + (lm >> 1))]);
            ldmatrix_x4_trans(
                b, &hs[cur][swizzle_chunk<8>(16 * ks + 8 * (lm & 1) + lr, 2 * warp + (lm >> 1))]);
            mma_m16n8k16_bf16(c0, a, b[0], b[1]);
            mma_m16n8k16_bf16(c1, a, b[2], b[3]);
        }
        if (step + 1 < k_steps) __syncthreads();
    }

    const int gl = lane >> 2;
    const int lt = lane & 3;
    const int col0 = n0 + 16 * warp + 2 * lt;
    if (r0 + gl < rows) {
        uint16_t* dst = fold_w + std::size_t(r0 + gl) * k_rank + col0;
        *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(c0[0], c0[1]);
        *reinterpret_cast<uint32_t*>(dst + 8) = pack_bf16x2(c1[0], c1[1]);
    }
    if (r0 + gl + 8 < rows) {
        uint16_t* dst = fold_w + std::size_t(r0 + gl + 8) * k_rank + col0;
        *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(c0[2], c0[3]);
        *reinterpret_cast<uint32_t*>(dst + 8) = pack_bf16x2(c1[2], c1[3]);
    }
}

__global__ void __launch_bounds__(256)
    fold_w_small_kernel(const void* __restrict__ unembed, const float* __restrict__ scales,
                        const uint16_t* __restrict__ hw, uint16_t* __restrict__ fold_w) {
    __shared__ float red[k_small_splitk][32];
    const int row = blockIdx.x;
    const int col = blockIdx.y * 32 + (threadIdx.x & 31);
    const int warp = threadIdx.x >> 5;
    const int k_per = k_hidden / k_small_splitk;
    const int k0 = warp * k_per;
    float acc = 0.0f;
    for (int k = k0; k < k0 + k_per; ++k) {
        acc = fmaf(load_unembed_f32(unembed, scales, row, k),
                   bf16_bits_to_f32(hw[std::size_t(k) * k_rank + col]), acc);
    }
    red[warp][threadIdx.x & 31] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < k_small_splitk; ++w) sum += red[w][threadIdx.x & 31];
        fold_w[std::size_t(row) * k_rank + col] = f32_to_bf16_bits(sum);
    }
}

template <bool k_fp8>
__global__ void __launch_bounds__(256)
    fold_b_kernel(const void* __restrict__ unembed, const float* __restrict__ scales, int rows,
                  const uint16_t* __restrict__ hb, uint16_t* __restrict__ fold_b) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int k = 8 * lane; k < k_hidden; k += 256) {
        float h[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(hb + k), h);
        float u[8];
        if constexpr (k_fp8) {
            unpack_bf16x8(
                load_unembed_fp8_bf16x8(static_cast<const uint8_t*>(unembed), scales, row, k), u);
        } else {
            unpack_bf16x8(
                *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(unembed) +
                                                std::size_t(row) * k_hidden + k),
                u);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = fmaf(u[e], h[e], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) fold_b[row] = f32_to_bf16_bits(acc);
}

}  // namespace

void fold_head(const void* unembed, const float* unembed_scales, int rows,
               const uint16_t* hw_bf16, const uint16_t* hb_bf16, uint16_t* fold_w_bf16,
               uint16_t* fold_b_bf16, Stream stream) {
    if (rows <= 0) return;
    require_aligned16(unembed, "draft::fold_head: unembed must be 16B-aligned");
    require_aligned16(hw_bf16, "draft::fold_head: hw_bf16 must be 16B-aligned");
    require_aligned16(hb_bf16, "draft::fold_head: hb_bf16 must be 16B-aligned");
    SEPPIA_CHECK(fold_w_bf16 != nullptr && fold_b_bf16 != nullptr,
                 "draft::fold_head: null pointer");
    const bool is_fp8 = (unembed_scales != nullptr);
    if (rows <= 32) {
        fold_w_small_kernel<<<dim3(static_cast<unsigned>(rows), k_rank / 32), 256, 0, stream>>>(
            unembed, unembed_scales, hw_bf16, fold_w_bf16);
    } else {
        const dim3 grid(static_cast<unsigned>((std::size_t(rows) + k_fold_m - 1) / k_fold_m),
                        static_cast<unsigned>(k_rank / k_fold_n));
        dispatch_bool(is_fp8, [&](auto fp8_c) {
            fold_w_bulk_kernel<decltype(fp8_c)::value><<<grid, k_fold_threads, 0, stream>>>(
                unembed, unembed_scales, rows, hw_bf16, fold_w_bf16);
        });
    }
    CUDA_CHECK(cudaGetLastError());
    const unsigned b_blocks = static_cast<unsigned>((std::size_t(rows) * 32 + 255) / 256);
    dispatch_bool(is_fp8, [&](auto fp8_c) {
        fold_b_kernel<decltype(fp8_c)::value><<<b_blocks, 256, 0, stream>>>(
            unembed, unembed_scales, rows, hb_bf16, fold_b_bf16);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::inkling2::kernels
