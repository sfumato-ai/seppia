#include "kernels/dense/mul1.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>

namespace seppia::kernels::mul1 {
namespace {

constexpr unsigned k_full = 0xffffffffu;

__device__ __forceinline__ void hadamard(float (&x)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(k_full, x[i], bit);
            x[i] = partner + ((lane & bit) ? -x[i] : x[i]);
        }
    }
    const float a = x[0] + x[1];
    const float b = x[0] - x[1];
    const float c = x[2] + x[3];
    const float d = x[2] - x[3];
    constexpr float scale = 0.08838834764831845f;
    x[0] = (a + c) * scale;
    x[1] = (b + d) * scale;
    x[2] = (a - c) * scale;
    x[3] = (b - d) * scale;
}

__global__ void rotate_in(const __nv_bfloat16* __restrict__ x, int width, int rows,
                          const __half* __restrict__ suh, const int32_t* __restrict__ ids,
                          int repeat, __half* __restrict__ rotated) {
    const int first = static_cast<int>(blockIdx.x) * 512 + (threadIdx.x >> 5) * 128;
    if (first >= rows * width) return;
    const int row = first / width;
    const int col = first - row * width + (threadIdx.x & 31);
    const int expert = ids ? ids[row] : 0;
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = col + i * 32;
        a[i] = __bfloat162float(
                   x[static_cast<std::size_t>(row / repeat) * width + idx]) *
               __half2float(suh[static_cast<std::size_t>(expert) * width + idx]);
    }
    hadamard(a);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        rotated[static_cast<std::size_t>(row) * width + col + i * 32] = __float2half_rn(a[i]);
    }
}

__global__ void rotate_out(float* sums, int width, int rows, const __half* __restrict__ svh,
                           const int32_t* __restrict__ ids, __nv_bfloat16* __restrict__ out,
                           int relu2_width) {
    const int first = static_cast<int>(blockIdx.x) * 512 + (threadIdx.x >> 5) * 128;
    if (first >= rows * width) return;
    const int row = first / width;
    const int lane = threadIdx.x & 31;
    const int col = first - row * width + lane;
    const int expert = ids ? ids[row] : 0;
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = sums[first + lane + i * 32];
    hadamard(a);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int offset = first + lane + i * 32;
        const int c = col + i * 32;
        float y = a[i] * __half2float(svh[static_cast<std::size_t>(expert) * width + c]);
        if (relu2_width > 0) {
            y = c < relu2_width ? squared_relu_tanh_act(y, 0.0f) : 0.0f;
        }
        if (out) out[offset] = __float2bfloat16_rn(y);
        else sums[offset] = y;
    }
}

__device__ __forceinline__ uint32_t code(uint32_t window) {
    return 0x6400u + __vsadu4((window & 0xffffu) * 0x83dcd12du, 0u);
}

template <int Words, int I>
__device__ __forceinline__ uint32_t symbol(uint32_t prev, uint32_t hi, uint32_t lo) {
    constexpr int end = (I + 1) * Words / 8;
    if constexpr (end <= 32) return code(__funnelshift_lc(hi, prev, end));
    else return code(__funnelshift_lc(lo, hi, end - 32));
}

template <int Words, int I>
__device__ __forceinline__ uint32_t pair(uint32_t prev, uint32_t hi, uint32_t lo) {
    const __half2 a = __halves2half2(__ushort_as_half(symbol<Words, I>(prev, hi, lo)),
                                     __ushort_as_half(symbol<Words, I + 1>(prev, hi, lo)));
    const __half2 b = __hfma2(a, __half2half2(__ushort_as_half(0x1eee)),
                              __half2half2(__ushort_as_half(0xc931)));
    return __half_as_ushort(__low2half(b)) | (uint32_t(__half_as_ushort(__high2half(b))) << 16);
}

template <int Words>
__device__ __forceinline__ void decode(const uint32_t* __restrict__ t, int lane, uint32_t (&v)[4]) {
    // The first symbol wraps into the previous 32-bit word of the same 16x16 tile.
    const int pos = lane * Words;
    const int i = pos >> 5;
    const int bit = pos & 31;
    const uint32_t a = t[i == 0 ? Words - 1 : i - 1];
    const uint32_t b = t[i];
    const uint32_t c = t[i + 1 == Words ? 0 : i + 1];
    const uint32_t prev = __funnelshift_l(b, a, bit);
    const uint32_t hi = __funnelshift_l(c, b, bit);
    const uint32_t lo = c << bit;
    v[0] = pair<Words, 0>(prev, hi, lo);
    v[1] = pair<Words, 2>(prev, hi, lo);
    v[2] = pair<Words, 4>(prev, hi, lo);
    v[3] = pair<Words, 6>(prev, hi, lo);
}

constexpr int k_expansion_stride = 129;

__global__ void expand_tile(Matrix m, int output_rows, __nv_bfloat16* __restrict__ out) {
    extern __shared__ float tile[][k_expansion_stride];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int k_base = blockIdx.x * 128;
    const int n_base = blockIdx.y * 128;
    for (int i = warp; i < 64; i += warps) {
        const int k = (i / 8) * 16;
        const int n = (i % 8) * 16;
        const auto offset = static_cast<std::size_t>((k_base + k) / 16) * (m.outputs / 16) +
                            (n_base + n) / 16;
        uint32_t pairs[4];
        decode<64>(m.trellis + offset * 64, lane, pairs);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = n + (lane >> 2) + (j / 2) * 8;
            const int col = k + (lane & 3) * 2 + (j % 2) * 8;
            tile[row][col] = __half2float(__ushort_as_half(pairs[j] & 0xffffu));
            tile[row][col + 1] = __half2float(__ushort_as_half(pairs[j] >> 16));
        }
    }
    __syncthreads();
    for (int k = warp; k < 128; k += warps) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = tile[lane + 32 * j][k];
        hadamard(x);
#pragma unroll
        for (int j = 0; j < 4; ++j) tile[lane + 32 * j][k] = x[j];
    }
    __syncthreads();
    for (int n = warp; n < 128 && n_base + n < output_rows; n += warps) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = tile[n][lane + 32 * j];
        hadamard(x);
        const float scale = __half2float(__ushort_as_half(m.svh[n_base + n]));
        const auto row = static_cast<std::size_t>(n_base + n) * m.inputs;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = k_base + lane + 32 * j;
            const float y = x[j] * scale * __half2float(__ushort_as_half(m.suh[k]));
            out[row + k] = __float2bfloat16_rn(y);
        }
    }
}

struct Tile {
    int expert;
    int begin;
    int count;
    const int32_t* slots;

    __device__ int index(int i) const {
        if (i >= count) return -1;
        return slots ? slots[begin + i] : begin + i;
    }
};

__device__ __forceinline__ Tile select_tile(int row, int rows, const int32_t* ids,
                                            const routing::RouteWork& work) {
    if (!ids) return {0, row * 16, min(16, rows - row * 16), nullptr};
    if (!work.tiles) return {ids[row], row, 1, nullptr};
    const int index = row * 16 / work.tile_rows;
    if (index >= *work.tiles_n) return {};
    const auto tile = work.tiles[index];
    const int offset = row * 16 % work.tile_rows;
    return {tile.expert, tile.pair_begin + offset, min(16, tile.pairs - offset), work.pair_dst};
}

template <int Words, int Warps>
__global__ void __launch_bounds__(32 * Warps)
product(const uint32_t* __restrict__ q, const uint32_t* __restrict__ x,
        float* __restrict__ y, int kt, int nt, int rows, const int32_t* __restrict__ ids,
        routing::RouteWork work) {
    const Tile tile = select_tile(blockIdx.y, rows, ids, work);
    if (tile.count <= 0) return;
    const int n = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = tile.index(lane >> 2);
    const int r1 = tile.index((lane >> 2) + 8);
    const int stride = kt * 8;
    const int j = lane & 3;
    const uint32_t* bank = q + (static_cast<std::size_t>(tile.expert) * kt * nt + n) * Words;
    float d0[4] = {};
    float d1[4] = {};
#pragma unroll 2
    for (int k = warp; k < kt; k += Warps) {
        const int base = k * 8 + j;
        const uint32_t a[4] = {
            r0 < 0 ? 0u : x[r0 * stride + base],
            r1 < 0 ? 0u : x[r1 * stride + base],
            r0 < 0 ? 0u : x[r0 * stride + base + 4],
            r1 < 0 ? 0u : x[r1 * stride + base + 4],
        };
        uint32_t b[4];
        decode<Words>(bank + static_cast<std::size_t>(k) * nt * Words, lane, b);
        mma_m16n8k16_f16(d0, a, b[0], b[1]);
        mma_m16n8k16_f16(d1, a, b[2], b[3]);
    }
    if constexpr (Warps > 1) {
        __shared__ float partial[Warps - 1][8][32];
        if (warp != 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                partial[warp - 1][i][lane] = d0[i];
                partial[warp - 1][i + 4][lane] = d1[i];
            }
        }
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int w = 0; w < Warps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0[i] += partial[w][i][lane];
                d1[i] += partial[w][i + 4][lane];
            }
        }
    }
    const int col = n * 16 + j * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = i == 0 ? r0 : r1;
        if (r >= 0) {
            auto* dst = reinterpret_cast<float2*>(
                y + static_cast<std::size_t>(r) * nt * 16 + col);
            dst[0] = make_float2(d0[i * 2], d0[i * 2 + 1]);
            dst[4] = make_float2(d1[i * 2], d1[i * 2 + 1]);
        }
    }
}

template <int Words>
void launch(const Matrix& matrix, int rows, const Routing& routing, const uint16_t* rotated,
            float* sums, Stream stream) {
    const int kt = matrix.inputs / 16;
    const int nt = matrix.outputs / 16;
    const auto work = routing.grouped ? *routing.grouped : routing::RouteWork{};
    const int tiles = routing.grouped ? work.max_tiles * (work.tile_rows / 16)
                                     : routing.expert_ids ? rows : (rows + 15) / 16;
    const dim3 grid(nt, tiles);
    const auto* x = reinterpret_cast<const uint32_t*>(rotated);
    if (nt * tiles < 2048 || routing.match_decode) {
        product<Words, 8><<<grid, 256, 0, stream>>>(matrix.trellis, x, sums, kt, nt, rows,
                                                     routing.expert_ids, work);
    } else {
        product<Words, 1><<<grid, 32, 0, stream>>>(matrix.trellis, x, sums, kt, nt, rows,
                                                    routing.expert_ids, work);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void expand8(const Matrix& m, int output_rows, __nv_bfloat16* output, Stream stream) {
    SEPPIA_CHECK(m.inputs > 0 && m.outputs > 0 && m.inputs % 128 == 0 && m.outputs % 128 == 0 &&
                     m.outputs / 128 <= 65535 && output_rows > m.outputs - 128 &&
                     output_rows <= m.outputs && m.tile_words == 64 && m.suh && m.svh &&
                     m.trellis && output,
                 "mul1: invalid 8-bit expansion");
    constexpr std::size_t k_smem_bytes = 128 * k_expansion_stride * sizeof(float);
    set_dynamic_smem_once(expand_tile, k_smem_bytes);
    const dim3 grid(m.inputs / 128, m.outputs / 128);
    expand_tile<<<grid, 256, k_smem_bytes, stream>>>(m, output_rows, output);
    CUDA_CHECK(cudaGetLastError());
}

void project(const Matrix& m, const __nv_bfloat16* x, int rows, const Routing& routing,
             uint16_t* rotated, float* sums, __nv_bfloat16* output, int relu2_width, Stream stream) {
    SEPPIA_CHECK(rows > 0 && m.inputs > 0 && m.outputs > 0 && m.inputs % 128 == 0 &&
                     m.outputs % 128 == 0 && routing.input_repeat > 0 &&
                     rows % routing.input_repeat == 0 && relu2_width >= 0 &&
                     rows <= (INT_MAX - 511) / m.inputs && rows <= (INT_MAX - 511) / m.outputs &&
                     relu2_width <= m.outputs && x && m.suh && m.svh && m.trellis && rotated && sums,
                 "mul1: invalid projection");
    SEPPIA_CHECK(m.tile_words == 28 || m.tile_words == 32 || m.tile_words == 40 || m.tile_words == 64,
                 "mul1: invalid tile size");
    if (const auto* w = routing.grouped) {
        SEPPIA_CHECK(routing.expert_ids && w->tiles && w->tiles_n && w->pair_dst &&
                         w->max_tiles > 0 && w->tile_rows > 0 && w->tile_rows % 16 == 0 &&
                         w->max_tiles <= 65535 / (w->tile_rows / 16),
                     "mul1: invalid expert routing");
    } else {
        SEPPIA_CHECK(rows <= (routing.expert_ids ? 65535 : 65535 * 16),
                     "mul1: too many projection rows");
    }
    rotate_in<<<(rows * m.inputs + 511) / 512, 128, 0, stream>>>(
        x, m.inputs, rows, reinterpret_cast<const __half*>(m.suh), routing.expert_ids,
        routing.input_repeat, reinterpret_cast<__half*>(rotated));
    CUDA_CHECK(cudaGetLastError());
    switch (m.tile_words) {
        case 28: launch<28>(m, rows, routing, rotated, sums, stream); break;
        case 32: launch<32>(m, rows, routing, rotated, sums, stream); break;
        case 40: launch<40>(m, rows, routing, rotated, sums, stream); break;
        case 64: launch<64>(m, rows, routing, rotated, sums, stream); break;
        default: SEPPIA_CHECK(false, "mul1: invalid tile size");
    }
    rotate_out<<<(rows * m.outputs + 511) / 512, 128, 0, stream>>>(
        sums, m.outputs, rows, reinterpret_cast<const __half*>(m.svh), routing.expert_ids, output,
        relu2_width);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::mul1
