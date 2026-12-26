#include "models/nemotronh/mamba.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "models/nemotronh/arch.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace seppia::models::nemotronh {
namespace {

constexpr int k_group_cols = k_mamba_output_cols / k_mamba_groups;
constexpr int k_threads = 128;
constexpr int k_cols_per_warp = 4;
constexpr int k_conv_tile_rows = 16;
constexpr int k_conv_blocks = k_mamba_conv_cols / k_threads;
constexpr int k_scan_blocks = k_mamba_output_cols / (k_threads / 32 * k_cols_per_warp);
constexpr int k_dt_offset = k_mamba_output_cols + k_mamba_conv_cols;
static_assert(k_group_cols == k_threads * 4);
static_assert(k_mamba_conv_cols % k_threads == 0 && k_mamba_heads <= k_threads);
static_assert(k_mamba_head_dim % k_cols_per_warp == 0);
static_assert(k_mamba_state_dim == 32 * 4);
static_assert(k_dt_offset + k_mamba_heads <= k_mamba_projection_cols);

__global__ void __launch_bounds__(k_threads)
mamba_prepare_kernel(MambaWeights w, const __nv_bfloat16* __restrict__ projected, int rows,
                     __nv_bfloat16* __restrict__ history, __nv_bfloat16* __restrict__ mixed,
                     float2* __restrict__ steps) {
    const int first = static_cast<int>(blockIdx.y) * k_conv_tile_rows;
    const int end = min(first + k_conv_tile_rows, rows);
    const int lane = static_cast<int>(threadIdx.x);
    if (blockIdx.x == k_conv_blocks) {
        if (lane >= k_mamba_heads) return;
        const float a = -expf(kernels::to_f32(w.a_log[lane]));
        const float bias = kernels::to_f32(w.dt_bias[lane]);
        for (int t = first; t < end; ++t) {
            const float raw = kernels::to_f32(projected[t * k_mamba_projection_cols + k_dt_offset + lane]);
            const float dt = kernels::softplus_f32(raw + bias);
            steps[t * k_mamba_heads + lane] = make_float2(dt, expf(a * dt));
        }
        return;
    }

    const int col = static_cast<int>(blockIdx.x) * k_threads + lane;
    const auto* x = projected + k_mamba_output_cols + col;
    const float4 coeff = kernels::load_bf16x4(w.conv + col * 4);
    const float bias = kernels::to_f32(w.bias[col]);
    float prev[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        prev[i] = kernels::to_f32(first == 0 ? history[i * k_mamba_conv_cols + col]
                                             : x[(first - 3 + i) * k_mamba_projection_cols]);
    }
    for (int t = first; t < end; ++t) {
        const float value = kernels::to_f32(x[t * k_mamba_projection_cols]);
        const float sum = fmaf(coeff.w, value, fmaf(coeff.z, prev[2],
                              fmaf(coeff.y, prev[1], fmaf(coeff.x, prev[0], bias))));
        mixed[t * k_mamba_conv_cols + col] = __float2bfloat16_rn(kernels::silu_f32(sum));
        prev[0] = prev[1];
        prev[1] = prev[2];
        prev[2] = value;
    }
    // Letting the last tile advance history would race the first tile's reads.
    if (first == 0) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            history[i * k_mamba_conv_cols + col] = rows <= k_conv_tile_rows
                ? __float2bfloat16_rn(prev[i])
                : x[(rows - 3 + i) * k_mamba_projection_cols];
        }
    }
}

__global__ void __launch_bounds__(k_threads)
mamba_scan_kernel(const __nv_bfloat16* __restrict__ mixed, const float2* __restrict__ steps,
                  const __nv_bfloat16* __restrict__ skip, float* __restrict__ temporal,
                  float* __restrict__ output, int rows) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = (static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x)) / 32;
    const int col = warp * k_cols_per_warp;
    const int head = col / k_mamba_head_dim;
    const int group = col / k_group_cols;
    const int key = k_mamba_output_cols + group * k_mamba_state_dim + lane * 4;
    const int query = key + k_mamba_groups * k_mamba_state_dim;
    const float d = kernels::to_f32(skip[head]);
    auto* state = reinterpret_cast<float4*>(temporal + col * k_mamba_state_dim) + lane;
    float4 values[k_cols_per_warp];
#pragma unroll
    for (int i = 0; i < k_cols_per_warp; ++i) values[i] = state[i * 32];

    for (int t = 0; t < rows; ++t) {
        const auto* row = mixed + t * k_mamba_conv_cols;
        const float2 step = steps[t * k_mamba_heads + head];
        const float4 b = kernels::load_bf16x4(row + key);
        const float4 c = kernels::load_bf16x4(row + query);
        float x[k_cols_per_warp];
        kernels::load_bf16x4(row + col, x);
        float y[k_cols_per_warp];
#pragma unroll
        for (int i = 0; i < k_cols_per_warp; ++i) {
            float4& s = values[i];
            const float u = x[i] * step.x;
            s.x = fmaf(s.x, step.y, b.x * u);
            s.y = fmaf(s.y, step.y, b.y * u);
            s.z = fmaf(s.z, step.y, b.z * u);
            s.w = fmaf(s.w, step.y, b.w * u);
            y[i] = fmaf(d, x[i], kernels::warp_reduce_sum(kernels::dot4(s, c)));
        }
        if (lane == 0) {
            float* dst = output + t * k_mamba_output_cols + col;
            *reinterpret_cast<float4*>(dst) = make_float4(y[0], y[1], y[2], y[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < k_cols_per_warp; ++i) state[i * 32] = values[i];
}

__global__ void __launch_bounds__(k_threads)
mamba_gate_norm_kernel(const float* __restrict__ scanned, const __nv_bfloat16* __restrict__ z,
                       const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x) / k_mamba_groups;
    const int col = static_cast<int>(blockIdx.x) % k_mamba_groups * k_group_cols +
                    static_cast<int>(threadIdx.x) * 4;
    const int offset = row * k_mamba_output_cols + col;
    const float4 x = *reinterpret_cast<const float4*>(scanned + offset);
    const float4 gate = kernels::load_bf16x4(z + row * k_mamba_projection_cols + col);
    const float4 w = kernels::load_bf16x4(weight + col);
    const float4 y = make_float4(x.x * kernels::silu_f32(gate.x),
                                 x.y * kernels::silu_f32(gate.y),
                                 x.z * kernels::silu_f32(gate.z),
                                 x.w * kernels::silu_f32(gate.w));
    __shared__ float partial[k_threads / 32];
    const float sum = kernels::block_reduce_sum<k_threads>(kernels::dot4(y, y), partial);
    const float scale = rsqrtf(sum / k_group_cols + k_eps);
    kernels::store_bf16x4(out + offset, make_float4(y.x * scale * w.x, y.y * scale * w.y,
                                                    y.z * scale * w.z, y.w * scale * w.w));
}

}  // namespace

void mamba(nn::Ctx& c, const MambaWeights& w, MambaState state,
           const __nv_bfloat16* projected, __nv_bfloat16* out, int rows) {
    SEPPIA_CHECK(rows > 0 && rows <= k_max_chunk, "mamba: invalid row count");
    auto scope = c.scope();
    const auto mixed = c.alloc<__nv_bfloat16>(rows, k_mamba_conv_cols);
    const auto steps = c.alloc<float2>(rows, k_mamba_heads);
    const auto scanned = c.alloc<float>(rows, k_mamba_output_cols);
    if (c.is_measuring()) return;
    SEPPIA_CHECK(projected && out && state.history && state.temporal, "mamba: missing input or state");
    SEPPIA_CHECK(w.conv && w.bias && w.a_log && w.d && w.dt_bias && w.norm, "mamba: missing weights");

    const dim3 grid(k_conv_blocks + 1, (rows + k_conv_tile_rows - 1) / k_conv_tile_rows);
    mamba_prepare_kernel<<<grid, k_threads, 0, c.stream>>>(
        w, projected, rows, state.history, mixed.data, steps.data);
    CUDA_CHECK(cudaGetLastError());

    mamba_scan_kernel<<<k_scan_blocks, k_threads, 0, c.stream>>>(
        mixed.data, steps.data, w.d, state.temporal, scanned.data, rows);
    CUDA_CHECK(cudaGetLastError());

    mamba_gate_norm_kernel<<<rows * k_mamba_groups, k_threads, 0, c.stream>>>(
        scanned.data, projected, w.norm, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemotronh
