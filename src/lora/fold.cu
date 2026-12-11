#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/uploader.h"
#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia::lora {
namespace {

constexpr int k_threads = 256;
constexpr std::size_t k_default_scratch_bytes = std::size_t{64} << 20;

unsigned blocks_for(std::size_t n, int threads = k_threads) noexcept {
    return static_cast<unsigned>(math::ceil_div(n, static_cast<std::size_t>(threads)));
}

template <class WeightT>
__device__ __forceinline__ float load_weight(const WeightT* p, std::size_t i) {
    if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
        return __bfloat162float(p[i]);
    } else {
        return p[i];
    }
}

template <class WeightT>
__device__ __forceinline__ void store_weight(WeightT* p, std::size_t i, float v) {
    if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
        p[i] = __float2bfloat16_rn(v);
    } else {
        p[i] = v;
    }
}

// 32x32 output tile with K=16 SMEM staging (+1 padding avoids 32-way bank conflicts); 0 spills.
__global__ void __launch_bounds__(256)
tiled_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                       __nv_bfloat16* __restrict__ y, int m, int n, int k) {
    __shared__ float sx[32][17];
    __shared__ float sw[16][33];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * 16 + tx;
    const int row0 = static_cast<int>(blockIdx.y) * 32;
    const int col0 = static_cast<int>(blockIdx.x) * 32;

    float a00 = 0.0f;
    float a01 = 0.0f;
    float a10 = 0.0f;
    float a11 = 0.0f;

    for (int k0 = 0; k0 < k; k0 += 16) {
#pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gr = row0 + r;
            const int gk = k0 + c;
            sx[r][c] = (gr < m && gk < k)
                           ? __bfloat162float(x[static_cast<std::size_t>(gr) * k + gk])
                           : 0.0f;
        }
#pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 256) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gk = k0 + r;
            const int gc = col0 + c;
            sw[r][c] = (gk < k && gc < n)
                           ? __bfloat162float(w[static_cast<std::size_t>(gk) * n + gc])
                           : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float x0 = sx[ty][kk];
            const float x1 = sx[ty + 16][kk];
            const float w0 = sw[kk][tx];
            const float w1 = sw[kk][tx + 16];
            a00 = fmaf(x0, w0, a00);
            a01 = fmaf(x0, w1, a01);
            a10 = fmaf(x1, w0, a10);
            a11 = fmaf(x1, w1, a11);
        }
        __syncthreads();
    }

    const int r0 = row0 + ty;
    const int r1 = r0 + 16;
    const int c0 = col0 + tx;
    const int c1 = c0 + 16;
    if (r0 < m && c0 < n) y[static_cast<std::size_t>(r0) * n + c0] = __float2bfloat16_rn(a00);
    if (r0 < m && c1 < n) y[static_cast<std::size_t>(r0) * n + c1] = __float2bfloat16_rn(a01);
    if (r1 < m && c0 < n) y[static_cast<std::size_t>(r1) * n + c0] = __float2bfloat16_rn(a10);
    if (r1 < m && c1 < n) y[static_cast<std::size_t>(r1) * n + c1] = __float2bfloat16_rn(a11);
}

void bf16_gemm_nt(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n,
                  int k, void* ws, std::size_t ws_bytes, Stream stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const bool aligned16 = ((k % 8) == 0) && ((n % 8) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0);
    if (aligned16) {
        if (kernels::blas::try_bf16_gemm(x, k, w, n, y, n, false, m, n, k, ws, ws_bytes, stream,
                                         false)) {
            return;
        }
        perf::state().note("lora_tiled_gemm", "cublasLt heuristic missed; tiled SMEM GEMM");
    }
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>((m + 31) / 32));
    tiled_gemm_bf16_kernel<<<grid, block, 0, stream>>>(x, w, y, m, n, k);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
mul_bf16_inplace_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                        std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16_rn(__bfloat162float(a[i]) * __bfloat162float(b[i]));
}

__global__ void __launch_bounds__(k_threads)
kron_strip_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ w1,
                  const __nv_bfloat16* __restrict__ w2, int r0, int m, int eff_rows, int cols,
                  int c1, int r2, int c2, int row_shift) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(m) * static_cast<std::size_t>(cols)) return;
    const int row = r0 + static_cast<int>(i / static_cast<std::size_t>(cols));
    const int col = static_cast<int>(i % static_cast<std::size_t>(cols));
    const int src_row =
        row < eff_rows - row_shift ? (row + row_shift) : (row - (eff_rows - row_shift));
    const float v = __bfloat162float(w1[static_cast<std::size_t>(src_row / r2) * c1 + col / c2]) *
                    __bfloat162float(w2[static_cast<std::size_t>(src_row % r2) * c2 + col % c2]);
    out[i] = __float2bfloat16_rn(v);
}

template <class WeightT>
__global__ void __launch_bounds__(k_threads)
apply_delta_kernel(WeightT* __restrict__ w, const __nv_bfloat16* __restrict__ delta, std::size_t n,
                   float scale, bool aligned_vec4) {
    if (aligned_vec4) {
        const std::size_t idx4 = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::size_t base = idx4 * 4;
        if (base + 3 < n) {
            const float4 d = kernels::load_bf16x4(delta + base);
            if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
                float4 wv = kernels::load_bf16x4(w + base);
                wv.x = fmaf(scale, d.x, wv.x);
                wv.y = fmaf(scale, d.y, wv.y);
                wv.z = fmaf(scale, d.z, wv.z);
                wv.w = fmaf(scale, d.w, wv.w);
                kernels::store_bf16x4(w + base, wv);
            } else {
                float4 wv = reinterpret_cast<const float4*>(w)[idx4];
                wv.x = fmaf(scale, d.x, wv.x);
                wv.y = fmaf(scale, d.y, wv.y);
                wv.z = fmaf(scale, d.z, wv.z);
                wv.w = fmaf(scale, d.w, wv.w);
                reinterpret_cast<float4*>(w)[idx4] = wv;
            }
        } else {
            for (std::size_t i = base; i < n; ++i) {
                store_weight(w, i, fmaf(scale, __bfloat162float(delta[i]), load_weight(w, i)));
            }
        }
        return;
    }
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        store_weight(w, i, fmaf(scale, __bfloat162float(delta[i]), load_weight(w, i)));
    }
}

template <class WeightT>
__global__ void __launch_bounds__(k_threads)
apply_dora_row_kernel(WeightT* __restrict__ w, const __nv_bfloat16* __restrict__ delta,
                      const float* __restrict__ dora_scale, int r0, int m, int cols,
                      float alpha_scale, float strength) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= m) return;
    __shared__ float smem[8];
    WeightT* wr = w + static_cast<std::size_t>(r) * cols;
    const __nv_bfloat16* dr = delta + static_cast<std::size_t>(r) * cols;
    float ss = 0.0f;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_threads) {
        const float v = fmaf(alpha_scale, __bfloat162float(dr[c]), load_weight(wr, c));
        ss = fmaf(v, v, ss);
    }
    const float norm = sqrtf(kernels::block_reduce_sum_256(ss, smem));
    const float inv = (norm > 1e-12f) ? (dora_scale[r0 + r] / norm) : 0.0f;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_threads) {
        const float wv = load_weight(wr, c);
        const float v = fmaf(alpha_scale, __bfloat162float(dr[c]), wv);
        store_weight(wr, c, fmaf(strength, fmaf(v, inv, -wv), wv));
    }
}

template <class WeightT>
__global__ void __launch_bounds__(k_threads)
dora_col_norm_accum_kernel(const WeightT* __restrict__ w, const __nv_bfloat16* __restrict__ delta,
                           float* __restrict__ col_sq, int m, int cols, float alpha_scale) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= cols) return;
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int r = static_cast<int>(threadIdx.x); r < m; r += k_threads) {
        const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
        const float v = fmaf(alpha_scale, __bfloat162float(delta[idx]), load_weight(w, idx));
        ss = fmaf(v, v, ss);
    }
    const float total = kernels::block_reduce_sum_256(ss, smem);
    if (threadIdx.x == 0) col_sq[c] += total;
}

template <class WeightT>
__global__ void __launch_bounds__(k_threads)
apply_dora_col_kernel(WeightT* __restrict__ w, const __nv_bfloat16* __restrict__ delta,
                      const float* __restrict__ col_sq, const float* __restrict__ dora_scale, int m,
                      int cols, float alpha_scale, float strength) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(m) * static_cast<std::size_t>(cols)) return;
    const int c = static_cast<int>(i % static_cast<std::size_t>(cols));
    const float norm = sqrtf(col_sq[c]);
    const float inv = (norm > 1e-12f) ? (dora_scale[c] / norm) : 0.0f;
    const float wv = load_weight(w, i);
    const float v = fmaf(alpha_scale, __bfloat162float(delta[i]), wv);
    store_weight(w, i, fmaf(strength, fmaf(v, inv, -wv), wv));
}

void validate_factor(const Factors& f, int eff_rows, int cols) {
    switch (f.kind) {
        case AdapterKind::lora:
            SEPPIA_CHECK(f.lora.rank >= 1 && f.lora.a != nullptr && f.lora.b != nullptr,
                         "lora fold: invalid lora factor (rank=" + std::to_string(f.lora.rank) +
                             ")");
            return;
        case AdapterKind::kron:
            SEPPIA_CHECK(f.kron.w1 != nullptr && f.kron.w2 != nullptr && f.kron.r1 >= 1 &&
                             f.kron.c1 >= 1 && f.kron.r2 >= 1 && f.kron.c2 >= 1 &&
                             static_cast<int64_t>(f.kron.r1) * f.kron.r2 == eff_rows &&
                             static_cast<int64_t>(f.kron.c1) * f.kron.c2 == cols &&
                             (!f.kron.swap_halves || (eff_rows % 2) == 0),
                         "lora fold: invalid kron factor shape");
            return;
        case AdapterKind::loha:
            SEPPIA_CHECK(f.loha.w1_a != nullptr && f.loha.w1_b != nullptr &&
                             f.loha.w2_a != nullptr && f.loha.w2_b != nullptr && f.loha.r1 >= 1 &&
                             f.loha.r2 >= 1,
                         "lora fold: invalid loha factor");
            return;
        case AdapterKind::diff:
            SEPPIA_CHECK(f.diff.delta != nullptr, "lora fold: null diff delta pointer");
            return;
    }
    throw std::runtime_error("lora fold: unknown adapter kind");
}

const __nv_bfloat16* materialize_strip(const Factors& f, int r0, int m, int eff_rows, int cols,
                                       __nv_bfloat16* d1, __nv_bfloat16* d2, void* blas_ws,
                                       std::size_t blas_ws_bytes, Stream stream) {
    switch (f.kind) {
        case AdapterKind::lora: {
            const auto* a = reinterpret_cast<const __nv_bfloat16*>(f.lora.a);
            const auto* b =
                reinterpret_cast<const __nv_bfloat16*>(f.lora.b) +
                static_cast<std::size_t>(r0) * static_cast<std::size_t>(f.lora.rank);
            bf16_gemm_nt(b, a, d1, m, cols, f.lora.rank, blas_ws, blas_ws_bytes, stream);
            return d1;
        }
        case AdapterKind::loha: {
            const auto* w1_a =
                reinterpret_cast<const __nv_bfloat16*>(f.loha.w1_a) +
                static_cast<std::size_t>(r0) * static_cast<std::size_t>(f.loha.r1);
            const auto* w1_b = reinterpret_cast<const __nv_bfloat16*>(f.loha.w1_b);
            const auto* w2_a =
                reinterpret_cast<const __nv_bfloat16*>(f.loha.w2_a) +
                static_cast<std::size_t>(r0) * static_cast<std::size_t>(f.loha.r2);
            const auto* w2_b = reinterpret_cast<const __nv_bfloat16*>(f.loha.w2_b);
            bf16_gemm_nt(w1_a, w1_b, d1, m, cols, f.loha.r1, blas_ws, blas_ws_bytes, stream);
            bf16_gemm_nt(w2_a, w2_b, d2, m, cols, f.loha.r2, blas_ws, blas_ws_bytes, stream);
            const std::size_t n = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
            mul_bf16_inplace_kernel<<<blocks_for(n), k_threads, 0, stream>>>(d1, d2, n);
            CUDA_CHECK(cudaGetLastError());
            return d1;
        }
        case AdapterKind::kron: {
            const int row_shift = f.kron.swap_halves ? (eff_rows / 2) : 0;
            const std::size_t n = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
            kron_strip_kernel<<<blocks_for(n), k_threads, 0, stream>>>(
                d1, reinterpret_cast<const __nv_bfloat16*>(f.kron.w1),
                reinterpret_cast<const __nv_bfloat16*>(f.kron.w2), r0, m, eff_rows, cols,
                f.kron.c1, f.kron.r2, f.kron.c2, row_shift);
            CUDA_CHECK(cudaGetLastError());
            return d1;
        }
        case AdapterKind::diff:
            return reinterpret_cast<const __nv_bfloat16*>(f.diff.delta) +
                   static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols);
    }
    return nullptr;
}

template <class WeightT>
void fold_impl(WeightT* w, int rows, int cols, std::span<const Factors> factors, Stream stream,
               void* scratch, std::size_t scratch_bytes) {
    if (factors.empty() || rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(w != nullptr, "lora fold: null weight pointer");

    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
    const std::size_t col_sq_bytes =
        math::align_up(static_cast<std::size_t>(cols) * sizeof(float), detail::k_align_bytes);
    std::size_t min_need = 0;
    std::size_t ideal_need = 0;
    for (const Factors& f : factors) {
        if (f.strength == 0.0f || (f.dora_scale == nullptr && f.scale == 0.0f)) continue;
        const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
        const std::size_t strips =
            (f.kind == AdapterKind::loha) ? 2 : (f.kind == AdapterKind::diff ? 0 : 1);
        const std::size_t ws =
            (f.kind == AdapterKind::lora || f.kind == AdapterKind::loha) ? detail::k_blas_ws_bytes
                                                                         : 0;
        const std::size_t cs = (f.dora_scale && f.dora_input_axis) ? col_sq_bytes : 0;
        const std::size_t one_strip =
            strips > 0 ? (strips * math::align_up(row_bytes, detail::k_align_bytes)) : 0;
        const std::size_t full_strip =
            strips > 0
                ? (strips *
                   math::align_up(static_cast<std::size_t>(std::max(1, eff_rows)) * row_bytes,
                                  detail::k_align_bytes))
                : 0;
        min_need = std::max(min_need, ws + cs + one_strip);
        ideal_need = std::max(ideal_need, ws + cs + full_strip);
    }

    cuda::Arena local_arena;
    auto* work = static_cast<std::byte*>(scratch);
    std::size_t work_bytes = scratch_bytes;
    if (min_need > 0 && (work == nullptr || work_bytes < min_need)) {
        const std::size_t alloc_bytes =
            std::max(min_need, std::min(k_default_scratch_bytes, ideal_need));
        local_arena.resize(alloc_bytes);
        work = local_arena.at(0);
        work_bytes = local_arena.capacity_bytes();
    }

    constexpr std::uintptr_t k_w_vec_mask = sizeof(WeightT) * 4 - 1;
    for (const Factors& f : factors) {
        if (f.strength == 0.0f || (f.dora_scale == nullptr && f.scale == 0.0f)) continue;
        const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
        const int64_t end = static_cast<int64_t>(f.row_offset) + eff_rows;
        if (f.row_offset < 0 || eff_rows <= 0 || end > rows) {
            throw std::out_of_range("lora fold: row slice [" + std::to_string(f.row_offset) +
                                    ", " + std::to_string(end) + ") exceeds rows " +
                                    std::to_string(rows));
        }
        validate_factor(f, eff_rows, cols);

        WeightT* dst = w + static_cast<std::size_t>(f.row_offset) * static_cast<std::size_t>(cols);
        std::byte* cur = work;
        std::size_t rem = work_bytes;
        void* blas_ws = nullptr;
        std::size_t blas_ws_bytes = 0;
        if ((f.kind == AdapterKind::lora || f.kind == AdapterKind::loha) &&
            rem >= detail::k_blas_ws_bytes + row_bytes) {
            blas_ws = cur;
            blas_ws_bytes = detail::k_blas_ws_bytes;
            cur += detail::k_blas_ws_bytes;
            rem -= detail::k_blas_ws_bytes;
        }
        float* col_sq = nullptr;
        if (f.dora_scale != nullptr && f.dora_input_axis) {
            col_sq = reinterpret_cast<float*>(cur);
            cur += col_sq_bytes;
            rem -= col_sq_bytes;
            CUDA_CHECK(cudaMemsetAsync(col_sq, 0, static_cast<std::size_t>(cols) * sizeof(float),
                                       stream));
        }

        int strip = eff_rows;
        __nv_bfloat16* d1 = nullptr;
        __nv_bfloat16* d2 = nullptr;
        if (f.kind != AdapterKind::diff) {
            const std::size_t n_strips = (f.kind == AdapterKind::loha) ? 2 : 1;
            const std::size_t per_strip_bytes = (rem / n_strips) & ~(detail::k_align_bytes - 1);
            strip = static_cast<int>(
                std::min<std::size_t>(static_cast<std::size_t>(eff_rows), per_strip_bytes / row_bytes));
            SEPPIA_CHECK(strip >= 1, "lora fold: insufficient scratch for single row strip");
            d1 = reinterpret_cast<__nv_bfloat16*>(cur);
            if (n_strips == 2) d2 = reinterpret_cast<__nv_bfloat16*>(cur + per_strip_bytes);
        }

        if (f.dora_scale != nullptr && f.dora_input_axis) {
            for (int r0 = 0; r0 < eff_rows; r0 += strip) {
                const int m = std::min(strip, eff_rows - r0);
                const __nv_bfloat16* delta = materialize_strip(f, r0, m, eff_rows, cols, d1, d2,
                                                               blas_ws, blas_ws_bytes, stream);
                dora_col_norm_accum_kernel<WeightT><<<static_cast<unsigned>(cols), k_threads, 0,
                                                      stream>>>(
                    dst + static_cast<std::size_t>(r0) * cols, delta, col_sq, m, cols,
                    f.alpha_scale);
                CUDA_CHECK(cudaGetLastError());
            }
            for (int r0 = 0; r0 < eff_rows; r0 += strip) {
                const int m = std::min(strip, eff_rows - r0);
                const __nv_bfloat16* delta = materialize_strip(f, r0, m, eff_rows, cols, d1, d2,
                                                               blas_ws, blas_ws_bytes, stream);
                const std::size_t n = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
                apply_dora_col_kernel<WeightT><<<blocks_for(n), k_threads, 0, stream>>>(
                    dst + static_cast<std::size_t>(r0) * cols, delta, col_sq, f.dora_scale, m, cols,
                    f.alpha_scale, f.strength);
                CUDA_CHECK(cudaGetLastError());
            }
            continue;
        }

        for (int r0 = 0; r0 < eff_rows; r0 += strip) {
            const int m = std::min(strip, eff_rows - r0);
            const __nv_bfloat16* delta = materialize_strip(f, r0, m, eff_rows, cols, d1, d2,
                                                           blas_ws, blas_ws_bytes, stream);
            WeightT* dst_r = dst + static_cast<std::size_t>(r0) * cols;
            if (f.dora_scale != nullptr) {
                apply_dora_row_kernel<WeightT><<<static_cast<unsigned>(m), k_threads, 0, stream>>>(
                    dst_r, delta, f.dora_scale, r0, m, cols, f.alpha_scale, f.strength);
            } else {
                const std::size_t n = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols);
                const bool vec4 = ((reinterpret_cast<std::uintptr_t>(dst_r) & k_w_vec_mask) == 0) &&
                                  ((reinterpret_cast<std::uintptr_t>(delta) & 7u) == 0);
                const std::size_t count = vec4 ? math::ceil_div(n, std::size_t{4}) : n;
                apply_delta_kernel<WeightT><<<blocks_for(count), k_threads, 0, stream>>>(
                    dst_r, delta, n, f.scale, vec4);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (local_arena.capacity_bytes() > 0) cuda::sync_setup(stream);
}

}  // namespace

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key,
                                  void* memory, Stream stream, cuda::Uploader* uploader) {
    const std::size_t bytes = factor_bytes(stack, apply, key);
    if (bytes == 0) return {};
    SEPPIA_CHECK(memory != nullptr, "lora::read_factors: null device memory");
    std::vector<std::byte> stage(bytes);
    std::vector<Factors> items =
        read_factors_host(stack, apply, key, stage.data(), reinterpret_cast<std::uintptr_t>(memory));
    if (uploader != nullptr) {
        const cuda::UploadSlice sl{nullptr, 0, bytes, memory, stage.data()};
        uploader->upload(std::span<const cuda::UploadSlice>(&sl, 1), stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(memory, stage.data(), bytes, cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    }
    return items;
}

std::vector<MoeFactors> read_moe_factors(const Stack& stack, Apply apply, std::string_view key,
                                         void* memory, Stream stream, cuda::Uploader* uploader) {
    const std::size_t bytes = moe_factor_bytes(stack, apply, key);
    if (bytes == 0) return {};
    SEPPIA_CHECK(memory != nullptr, "lora::read_moe_factors: null device memory");
    std::vector<std::byte> stage(bytes);
    std::vector<MoeFactors> items = read_moe_factors_host(
        stack, apply, key, stage.data(), reinterpret_cast<std::uintptr_t>(memory));
    if (uploader != nullptr) {
        const cuda::UploadSlice sl{nullptr, 0, bytes, memory, stage.data()};
        uploader->upload(std::span<const cuda::UploadSlice>(&sl, 1), stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(memory, stage.data(), bytes, cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    }
    return items;
}

void fold_f32(float* w, int rows, int cols, std::span<const Factors> factors, Stream stream,
              void* scratch, std::size_t scratch_bytes) {
    fold_impl<float>(w, rows, cols, factors, stream, scratch, scratch_bytes);
}

void fold_bf16(void* w_bf16, int rows, int cols, std::span<const Factors> factors, Stream stream,
               void* scratch, std::size_t scratch_bytes) {
    fold_impl<__nv_bfloat16>(static_cast<__nv_bfloat16*>(w_bf16), rows, cols, factors, stream,
                             scratch, scratch_bytes);
}

}  // namespace seppia::lora
