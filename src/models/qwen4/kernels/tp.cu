#include "models/qwen4/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

__global__ void __launch_bounds__(k_threads)
tp_mask_experts_kernel(int32_t* __restrict__ top_idx, float* __restrict__ top_wts, int count,
                       int expert_begin, int expert_end) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int e = top_idx[i];
    if (e < expert_begin || e >= expert_end) {
        top_idx[i] = -1;
        top_wts[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(k_threads)
tp_moe_partial_kernel(const float* __restrict__ slots_f32, const int32_t* __restrict__ slot_idx,
                      int top_k, int experts, const float* __restrict__ acc_f32,
                      float* __restrict__ out, int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    const std::size_t row = static_cast<std::size_t>(t) * hidden;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float y = 0.0f;
        if (slots_f32 != nullptr) {
            const int base = t * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = slot_idx[base + k];
                if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
                    y += slots_f32[static_cast<std::size_t>(base + k) * hidden + d];
                }
            }
        } else if (acc_f32 != nullptr) {
            y = acc_f32[row + d];
        }
        out[row + d] = y;
    }
}

__global__ void __launch_bounds__(k_threads)
tp_scatter_cols_kernel(const __nv_bfloat16* __restrict__ local, int local_cols, TpColSpans spans,
                       __nv_bfloat16* __restrict__ full, int full_cols) {
    const std::size_t r = blockIdx.y;
    const __nv_bfloat16* src = local + r * static_cast<std::size_t>(local_cols);
    __nv_bfloat16* dst = full + r * static_cast<std::size_t>(full_cols);
    const int j = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (j >= full_cols) return;
    __nv_bfloat16 v = __float2bfloat16_rn(0.0f);
    int off = 0;
#pragma unroll
    for (int s = 0; s < k_tp_max_col_spans; ++s) {
        const int rel = j - spans.begin[s];
        if (s < spans.count && rel >= 0 && rel < spans.width[s]) v = src[off + rel];
        off += spans.width[s];
    }
    dst[j] = v;
}

__global__ void __launch_bounds__(k_threads)
tp_topk_pack_kernel(const int32_t* __restrict__ ids, const float* __restrict__ vals, int rows,
                    int top_k, int rank, int ranks, int id_offset, float* __restrict__ gather) {
    const int width = ranks * top_k;
    const int total = rows * width;
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const int row = i / width;
    const int j = i - row * width;
    float v = 0.0f;
    float id = 0.0f;
    if (j / top_k == rank) {
        const int src = row * top_k + (j - rank * top_k);
        v = vals[src];
        const int32_t raw = ids[src];
        id = raw < 0 ? -1.0f : static_cast<float>(raw + id_offset);
    }
    gather[i] = v;
    gather[total + i] = id;
}

__global__ void __launch_bounds__(k_threads)
tp_topk_unpack_ids_kernel(const float* __restrict__ gather_ids, int count,
                          int32_t* __restrict__ ids) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const float f = gather_ids[i];
    ids[i] = f < 0.0f ? 0x7FFFFFFF : static_cast<int32_t>(f);
}

}  // namespace

void tp_topk_pack(const int32_t* ids, const float* vals, int rows, int top_k, int rank, int ranks,
                  int id_offset, float* gather, cudaStream_t stream) {
    const int total = rows * ranks * top_k;
    if (total <= 0) return;
    SEPPIA_CHECK(ids != nullptr && vals != nullptr && gather != nullptr && rank >= 0 &&
                     rank < ranks && id_offset >= 0,
                 "kernels_q4::tp_topk_pack: invalid args");
    tp_topk_pack_kernel<<<static_cast<unsigned>(math::ceil_div(total, k_threads)), k_threads, 0,
                          stream>>>(ids, vals, rows, top_k, rank, ranks, id_offset, gather);
    CUDA_CHECK(cudaGetLastError());
}

void tp_topk_unpack_ids(const float* gather_ids, int count, int32_t* ids, cudaStream_t stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(gather_ids != nullptr && ids != nullptr, "kernels_q4::tp_topk_unpack_ids: null");
    tp_topk_unpack_ids_kernel<<<static_cast<unsigned>(math::ceil_div(count, k_threads)),
                                k_threads, 0, stream>>>(gather_ids, count, ids);
    CUDA_CHECK(cudaGetLastError());
}

void tp_mask_experts(int32_t* top_idx, float* top_wts, int count, int expert_begin,
                     int expert_end, cudaStream_t stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(top_idx != nullptr && top_wts != nullptr && expert_begin <= expert_end,
                 "kernels_q4::tp_mask_experts: invalid args");
    const auto grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    tp_mask_experts_kernel<<<grid, k_threads, 0, stream>>>(top_idx, top_wts, count, expert_begin,
                                                           expert_end);
    CUDA_CHECK(cudaGetLastError());
}

void tp_moe_partial(const TpMoePartialArgs& a, cudaStream_t stream) {
    if (a.tokens <= 0) return;
    SEPPIA_CHECK(a.out != nullptr && a.hidden > 0 &&
                     (a.slots_f32 == nullptr || (a.slot_idx != nullptr && a.top_k > 0)),
                 "kernels_q4::tp_moe_partial: invalid args");
    tp_moe_partial_kernel<<<static_cast<unsigned>(a.tokens), k_threads, 0, stream>>>(
        a.slots_f32, a.slot_idx, a.top_k, a.experts, a.acc_f32, a.out, a.hidden);
    CUDA_CHECK(cudaGetLastError());
}

void tp_scatter_cols(const __nv_bfloat16* local, int rows, int local_cols, const TpColSpans& spans,
                     __nv_bfloat16* full, int full_cols, cudaStream_t stream) {
    if (rows <= 0) return;
    int total = 0;
    bool ok = spans.count > 0 && spans.count <= k_tp_max_col_spans;
    for (int s = 0; ok && s < spans.count; ++s) {
        ok = spans.begin[s] >= 0 && spans.width[s] > 0 &&
             spans.begin[s] + spans.width[s] <= full_cols;
        total += spans.width[s];
    }
    SEPPIA_CHECK(ok && total == local_cols && local != nullptr && full != nullptr &&
                     rows <= 65535,
                 "kernels_q4::tp_scatter_cols: invalid args");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(full_cols, k_threads)),
                    static_cast<unsigned>(rows));
    tp_scatter_cols_kernel<<<grid, k_threads, 0, stream>>>(local, local_cols, spans, full,
                                                           full_cols);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
