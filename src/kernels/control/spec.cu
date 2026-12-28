#include "kernels/control/spec.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/common/norm_rope.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/head/head_device.cuh"

#include <climits>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::control {
namespace {

constexpr int k_threads = 256;

using seppia::kernels::detail::Bf16x8;
using seppia::kernels::detail::is_aligned_16;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_ldg_dep_i32;

__global__ void __launch_bounds__(k_threads)
compact_rows_u16_kernel(uint16_t* __restrict__ buf, int row_elems,
                        const kernels::TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= row_elems) return;
    const uint64_t stride = static_cast<uint64_t>(static_cast<uint32_t>(row_elems));
    const uint64_t col = static_cast<uint64_t>(static_cast<uint32_t>(c));
    // #pragma unroll 1 prevents sm_120 ptxas 4x-unroll speculative indexed stores past row n-1.
#pragma unroll 1
    for (int i = 1; i < n; ++i) {
        const int src = static_cast<int>(commit_dev->path[i]);
        if (src != i) {
            const uint64_t dst_off = static_cast<uint64_t>(static_cast<uint32_t>(i)) * stride + col;
            const uint64_t src_off =
                static_cast<uint64_t>(static_cast<uint32_t>(src)) * stride + col;
            buf[dst_off] = buf[src_off];
        }
    }
}

__global__ void __launch_bounds__(k_threads)
compact_batch_rows_u16_kernel(uint16_t* const* __restrict__ bufs_dev, int row_elems,
                              const kernels::TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= row_elems) return;
    uint16_t* const buf = bufs_dev[blockIdx.y];
    if (buf == nullptr) return;
    const uint64_t stride = static_cast<uint64_t>(static_cast<uint32_t>(row_elems));
    const uint64_t col = static_cast<uint64_t>(static_cast<uint32_t>(c));
    // #pragma unroll 1 prevents sm_120 ptxas 4x-unroll speculative indexed stores past row n-1.
#pragma unroll 1
    for (int i = 1; i < n; ++i) {
        const int src = static_cast<int>(commit_dev->path[i]);
        if (src != i) {
            const uint64_t dst_off = static_cast<uint64_t>(static_cast<uint32_t>(i)) * stride + col;
            const uint64_t src_off =
                static_cast<uint64_t>(static_cast<uint32_t>(src)) * stride + col;
            buf[dst_off] = buf[src_off];
        }
    }
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_kernel(const VecT* __restrict__ e_norm, const VecT* __restrict__ h_norm,
                     VecT* __restrict__ out, int total_rows, int width, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(width);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(width));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(width));
    const int t = row / hc_count;
    const std::size_t out_row = static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * width);
    seppia::kernels::pdl_wait();
    out[out_row + static_cast<std::size_t>(d)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(width) +
               static_cast<std::size_t>(d)];
    out[out_row + static_cast<std::size_t>(width + d)] = h_norm[idx];
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
mask_inactive_router_rows_kernel(int32_t* __restrict__ top_idx, float* __restrict__ top_wts,
                                 int tokens, int top_k, const int32_t* __restrict__ active_rows_dev) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int total = tokens * top_k;
    if (idx >= total) return;
    seppia::kernels::pdl_wait();
    const int active = pdl_ldg_dep_i32(active_rows_dev);
    const int row = idx / top_k;
    if (row >= active) {
        top_idx[idx] = -1;
        top_wts[idx] = 0.0f;
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(32)
apply_solo_step_args_kernel(const SoloStepArgs* __restrict__ args, int64_t* __restrict__ dev_pos,
                            int32_t* __restrict__ dev_ple_prev, int ple_prev_cap,
                            uint32_t zero_opaque) {
    kernels::pdl_wait_fenced(zero_opaque);
    if (threadIdx.x == 0) {
        if (dev_pos != nullptr) {
            dev_pos[0] = args->verify_pos[0];
            dev_pos[1] = args->verify_pos[1];
        }
        if (dev_ple_prev != nullptr && ple_prev_cap > 0) {
            const int n = min(args->ple_prev_count, min(ple_prev_cap, k_max_ple_ngram));
            for (int i = 0; i < n; ++i) {
                dev_ple_prev[i] = args->ple_prev[i];
            }
        }
    }
    kernels::pdl_launch_dependents();
}

__device__ __forceinline__ void solo_compute_sorted_topk_probs(const float* vals, int k,
                                                               float temperature, float top_p,
                                                               float min_p, float softcap,
                                                               float* probs) {
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const float zmax = kernels::head::detail::transform_logit(vals[0], softcap, inv_sc, inv_t);
    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax)) : -CUDART_INF_F;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float z = kernels::head::detail::transform_logit(vals[i], softcap, inv_sc, inv_t);
        const float w = (i == 0 || z >= min_z) ? expf(z - zmax) : 0.0f;
        probs[i] = w;
        sum += w;
    }
    if (sum > 0.0f && sum == sum) {
        const float inv_sum = 1.0f / sum;
        for (int i = 0; i < k; ++i) probs[i] *= inv_sum;
    } else {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cdf = 0.0f;
        float kept_sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = probs[i];
            const bool keep = (i == 0) || (p > 0.0f && cdf < top_p);
            cdf += p;
            if (keep) {
                kept_sum += p;
            } else {
                probs[i] = 0.0f;
            }
        }
        if (kept_sum > 0.0f && kept_sum == kept_sum) {
            const float inv_k = 1.0f / kept_sum;
            for (int i = 0; i < k; ++i) probs[i] *= inv_k;
        } else {
            probs[0] = 1.0f;
            for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        }
    }
}

__device__ __forceinline__ int32_t solo_sample_cdf_topk(const int32_t* ids, const float* probs,
                                                        int k, float u) {
    float cdf = 0.0f;
    int32_t last_valid = -1;
    for (int i = 0; i < k; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id == 0x7FFFFFFF) continue;
        const float p = probs[i];
        if (p > 0.0f) {
            last_valid = id;
            cdf += p;
            if (cdf > u) return id;
        }
    }
    return last_valid;
}

__global__ void __launch_bounds__(32)
verify_accept_tree_topk_dev_kernel(const int32_t* __restrict__ topk_ids,
                                   const float* __restrict__ topk_vals, int row_stride,
                                   const kernels::TreeSpec* __restrict__ tree_spec,
                                   const SoloStepArgs* __restrict__ args,
                                   kernels::head::AcceptResult* __restrict__ accept_out,
                                   kernels::TreeCommit* __restrict__ commit_out,
                                   int32_t* __restrict__ emitted_out) {
    __shared__ float probs[kernels::head::k_max_pruned_topk];
    if (threadIdx.x != 0) return;
    const int n_nodes = tree_spec->num_nodes;
    const int eff_k = kernels::common::effective_top_k(args->top_k, row_stride);
    const float temperature = args->temperature;
    const float top_p = args->top_p;
    const float min_p = args->min_p;
    const float softcap = args->softcap;
    const unsigned long long seed = static_cast<unsigned long long>(args->rng_seed);
    const unsigned long long counter = static_cast<unsigned long long>(args->rng_counter);
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(cur) * row_stride;
        const float* vals = topk_vals + static_cast<std::size_t>(cur) * row_stride;
        solo_compute_sorted_topk_probs(vals, eff_k, temperature, top_p, min_p, softcap, probs);
        const float u =
            static_cast<float>(kernels::head::detail::random_bits(
                seed, counter + static_cast<unsigned long long>(accepted), 0x544F504Bu, 0u)) *
            (1.0f / 16777216.0f);
        const int32_t pred = solo_sample_cdf_topk(ids, probs, eff_k, u);
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint64_t cm =
            (pred >= 0) ? (tree_spec->child_mask[cur] & kernels::prefix_bitmask_u64(n_nodes)) : 0ULL;
        while (cm != 0ULL) {
            const int c = __ffsll(static_cast<long long>(cm)) - 1;
            cm &= (cm - 1ULL);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

__global__ void __launch_bounds__(32)
patch_batch_draft_tokens_kernel(int32_t* __restrict__ batch_tokens,
                                int32_t* __restrict__ sampler_draft_tokens,
                                const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                                const int32_t* const* __restrict__ src_tokens_ptr_dev,
                                const int32_t* __restrict__ src_stride_dev,
                                const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const int32_t* const src_tokens = *src_tokens_ptr_dev;
    if (src_tokens == nullptr) return;
    const int stride = *src_stride_dev;
    if (stride <= 0) return;
    const int lane = static_cast<int>(threadIdx.x);
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0 || s.draft_tokens <= 0) continue;
        const int draft_base = s.offset_rows - b;
        const int32_t* const src_row =
            src_tokens + static_cast<std::size_t>(src_idx) * static_cast<std::size_t>(stride);
        for (int j = lane; j < s.draft_tokens; j += 32) {
            const int32_t tok = src_row[j];
            if (s.offset_rows + 1 + j < max_rows) {
                batch_tokens[s.offset_rows + 1 + j] = tok;
            }
            if (sampler_draft_tokens != nullptr && draft_base + j >= 0 &&
                draft_base + j < max_rows) {
                sampler_draft_tokens[draft_base + j] = tok;
            }
        }
    }
}

__global__ void __launch_bounds__(32)
patch_batch_tree_specs_kernel(int32_t* __restrict__ batch_tokens,
                              kernels::TreeSpec* __restrict__ dst_trees,
                              const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                              const kernels::TreeSpec* const* __restrict__ src_trees_ptr_dev,
                              const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const kernels::TreeSpec* const src_trees = *src_trees_ptr_dev;
    if (src_trees == nullptr) return;
    const int lane = static_cast<int>(threadIdx.x);
    constexpr int k_vecs = static_cast<int>(sizeof(kernels::TreeSpec) / sizeof(uint4));
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0) continue;
        const auto* const src_u4 = reinterpret_cast<const uint4*>(src_trees + src_idx);
        auto* const dst_u4 = reinterpret_cast<uint4*>(dst_trees + b);
        for (int w = lane; w < k_vecs; w += 32) dst_u4[w] = src_u4[w];
        __syncwarp();
        if (lane == 0) {
            const int n_nodes = max(
                1, min(dst_trees[b].num_nodes,
                       min(1 + max(0, s.draft_tokens), kernels::k_max_tree_nodes)));
            dst_trees[b].num_nodes = n_nodes;
            const uint64_t keep_mask = kernels::prefix_bitmask_u64(n_nodes);
            int max_dep = 0;
            for (int j = 0; j < n_nodes; ++j) {
                dst_trees[b].child_mask[j] &= keep_mask;
                dst_trees[b].attn_mask[j] &= keep_mask;
                max_dep = max(max_dep, static_cast<int>(dst_trees[b].depth[j]));
            }
            dst_trees[b].max_depth = max_dep;
            if (s.offset_rows >= 0 && s.offset_rows < max_rows) {
                dst_trees[b].tokens[0] = batch_tokens[s.offset_rows];
            }
            for (int j = 1; j < n_nodes; ++j) {
                if (s.offset_rows + j < max_rows) {
                    batch_tokens[s.offset_rows + j] = dst_trees[b].tokens[j];
                }
            }
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(k_threads)
mtp_gather_slot_hc_vec8_kernel(const __nv_bfloat16* __restrict__ pool,
                               const int32_t* __restrict__ slot_ids, int exec_slots, int hc_dim8,
                               __nv_bfloat16* __restrict__ out) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= exec_slots) return;
    const int idx8 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx8 >= hc_dim8) return;
    const int32_t sid = slot_ids[b];
    auto* dst = reinterpret_cast<uint4*>(out) + static_cast<std::size_t>(b) * hc_dim8 + idx8;
    if (sid < 0) {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    } else {
        const auto* src =
            reinterpret_cast<const uint4*>(pool) + static_cast<std::size_t>(sid) * hc_dim8 + idx8;
        *dst = *src;
    }
}

__global__ void __launch_bounds__(k_threads)
mtp_gather_slot_hc_scalar_kernel(const __nv_bfloat16* __restrict__ pool,
                                 const int32_t* __restrict__ slot_ids, int exec_slots, int hc_dim,
                                 __nv_bfloat16* __restrict__ out) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= exec_slots) return;
    const int col = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (col >= hc_dim) return;
    const int32_t sid = slot_ids[b];
    __nv_bfloat16* dst = out + static_cast<std::size_t>(b) * hc_dim + col;
    *dst = (sid < 0) ? __float2bfloat16_rn(0.0f)
                     : pool[static_cast<std::size_t>(sid) * hc_dim + col];
}

__global__ void __launch_bounds__(64)
mtp_gather_step_tokens_kernel(const int32_t* __restrict__ draft_tokens_mat, int exec_slots,
                              int stride, int src_step, int32_t* __restrict__ out_step_toks) {
    const int b = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (b < exec_slots) {
        out_step_toks[b] = draft_tokens_mat[b * stride + src_step];
    }
}

__global__ void __launch_bounds__(64)
mtp_scatter_draft_step_tokens_kernel(const int32_t* __restrict__ step_toks, int exec_slots,
                                     int stride, int dst_step,
                                     int32_t* __restrict__ draft_tokens_mat) {
    const int b = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (b < exec_slots) {
        draft_tokens_mat[b * stride + dst_step] = step_toks[b];
    }
}

__global__ void __launch_bounds__(32)
mtp_sample_batch_step_tokens_kernel(const int32_t* __restrict__ cand_ids,
                                    const float* __restrict__ cand_logits, int k_elems,
                                    const float* __restrict__ temp_dev,
                                    const int32_t* __restrict__ top_k_dev,
                                    const float* __restrict__ top_p_dev,
                                    const uint64_t* __restrict__ seed_dev, int step_idx, int stride,
                                    int32_t* __restrict__ draft_tokens_mat) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float temp = temp_dev[b];
    const int32_t* const row_ids = cand_ids + static_cast<std::size_t>(b) * k_elems;
    const float* const row_logits = cand_logits + static_cast<std::size_t>(b) * k_elems;
    if (!(temp > 0.0f)) {
        if (lane == 0) draft_tokens_mat[b * stride + step_idx] = (k_elems > 0) ? row_ids[0] : 0;
        return;
    }
    const float val = (lane < k_elems) ? row_logits[lane] : -CUDART_INF_F;
    const int32_t cid = (lane < k_elems) ? row_ids[lane] : INT_MAX;
    float u = 0.0f;
    if (lane == 0) {
        const unsigned long long seed = static_cast<unsigned long long>(seed_dev[b]);
        u = static_cast<float>(kernels::head::detail::random_bits(
                seed, static_cast<unsigned long long>(step_idx), 0x53504152u, 0u)) *
            (1.0f / 16777216.0f);
    }
    u = __shfl_sync(0xFFFFFFFFu, u, 0);
    float top_p0 = 0.0f;
    const int32_t chosen = kernels::head::detail::warp_sample_sparse_topk(
        val, cid, k_elems, temp, top_k_dev[b], top_p_dev[b], u, lane, nullptr, nullptr, &top_p0);
    if (lane == 0) draft_tokens_mat[b * stride + step_idx] = chosen;
}

}  // namespace

void compact_rows_u16(uint16_t* buf, int row_elems, const kernels::TreeCommit* commit_dev,
                      cudaStream_t stream) {
    if (buf == nullptr || row_elems <= 0 || commit_dev == nullptr) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(row_elems, k_threads));
    compact_rows_u16_kernel<<<grid, k_threads, 0, stream>>>(buf, row_elems, commit_dev);
    CUDA_CHECK(cudaGetLastError());
}

void compact_batch_rows_u16(uint16_t* const* bufs_dev, int num_bufs, int row_elems,
                            const kernels::TreeCommit* commit_dev, cudaStream_t stream) {
    if (bufs_dev == nullptr || num_bufs <= 0 || row_elems <= 0 || commit_dev == nullptr) return;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(row_elems, k_threads)),
                    static_cast<unsigned>(num_bufs));
    compact_batch_rows_u16_kernel<<<grid, k_threads, 0, stream>>>(bufs_dev, row_elems, commit_dev);
    CUDA_CHECK(cudaGetLastError());
}

void mask_inactive_router_rows(int32_t* top_idx, float* top_wts, int tokens, int top_k,
                               const int32_t* active_rows_dev, cudaStream_t stream) {
    if (tokens <= 0 || top_k <= 0) return;
    SEPPIA_CHECK(top_idx != nullptr && top_wts != nullptr && active_rows_dev != nullptr,
                 "kernels::control::mask_inactive_router_rows: null pointer");
    const int total = tokens * top_k;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    const bool use_pdl = pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(mask_inactive_router_rows_kernel, dim3(grid),
                                           dim3(k_threads), 0, stream, use_pdl, top_idx, top_wts,
                                           tokens, top_k, active_rows_dev));
}

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(e_norm != nullptr && h_norm != nullptr && out != nullptr,
                 "kernels::control::mtp_concat_eh_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if ((hidden & 7) == 0 && is_aligned_16(e_norm) && is_aligned_16(h_norm) &&
        is_aligned_16(out)) {
        const int n_vec = hidden >> 3;
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            mtp_concat_eh_kernel<Bf16x8>, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(e_norm), reinterpret_cast<const Bf16x8*>(h_norm),
            reinterpret_cast<Bf16x8*>(out), total_rows, n_vec, hc_count));
    } else {
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(mtp_concat_eh_kernel<__nv_bfloat16>, dim3(grid),
                                               dim3(k_threads), 0, stream, use_pdl, e_norm, h_norm,
                                               out, total_rows, hidden, hc_count));
    }
}

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream) {
    SEPPIA_CHECK(args_dev != nullptr, "kernels::control::apply_solo_step_args: null args");
    CUDA_CHECK(kernels::pdl_launch(apply_solo_step_args_kernel, dim3(1), dim3(32), 0, stream,
                                   kernels::pdl_device_enabled(), args_dev, dev_pos, dev_ple_prev,
                                   ple_prev_cap, 0u));
}

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::AcceptResult* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream) {
    SEPPIA_CHECK(topk_ids != nullptr && topk_vals != nullptr && tree_spec_dev != nullptr &&
                     args_dev != nullptr && accept_out != nullptr && commit_out != nullptr &&
                     emitted_out != nullptr && top_k > 0 &&
                     top_k <= kernels::head::k_max_pruned_topk,
                 "kernels::control::verify_accept_tree_topk_dev: invalid arguments");
    verify_accept_tree_topk_dev_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_vals, top_k, tree_spec_dev, args_dev, accept_out, commit_out, emitted_out);
    CUDA_CHECK(cudaGetLastError());
}

void patch_batch_draft_tokens(int32_t* batch_tokens, int32_t* sampler_draft_tokens,
                              const kernels::SlotInput* slots_dev, int bucket_slots,
                              const int32_t* const* src_tokens_ptr_dev,
                              const int32_t* src_stride_dev, const int8_t* src_slot_idx_dev,
                              int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && slots_dev != nullptr &&
                     src_tokens_ptr_dev != nullptr && src_stride_dev != nullptr &&
                     src_slot_idx_dev != nullptr,
                 "kernels::control::patch_batch_draft_tokens: null pointer");
    patch_batch_draft_tokens_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, sampler_draft_tokens, slots_dev, bucket_slots, src_tokens_ptr_dev,
        src_stride_dev, src_slot_idx_dev, max_rows);
    CUDA_CHECK(cudaGetLastError());
}

void patch_batch_tree_specs(int32_t* batch_tokens, kernels::TreeSpec* dst_trees_dev,
                            const kernels::SlotInput* slots_dev, int bucket_slots,
                            const kernels::TreeSpec* const* src_trees_ptr_dev,
                            const int8_t* src_slot_idx_dev, int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && dst_trees_dev != nullptr && slots_dev != nullptr &&
                     src_trees_ptr_dev != nullptr && src_slot_idx_dev != nullptr,
                 "kernels::control::patch_batch_tree_specs: null pointer");
    patch_batch_tree_specs_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, dst_trees_dev, slots_dev, bucket_slots, src_trees_ptr_dev, src_slot_idx_dev,
        max_rows);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_gather_slot_hc(const __nv_bfloat16* pool, const int32_t* slot_ids_dev, int exec_slots,
                        int hc_dim, __nv_bfloat16* out, cudaStream_t stream) {
    if (exec_slots <= 0 || hc_dim <= 0) return;
    SEPPIA_CHECK(pool != nullptr && slot_ids_dev != nullptr && out != nullptr,
                 "kernels::control::mtp_gather_slot_hc: null pointer");
    if ((hc_dim & 7) == 0 && ((reinterpret_cast<std::uintptr_t>(pool) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u)) {
        const int hc_dim8 = hc_dim >> 3;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(hc_dim8, k_threads)),
                        static_cast<unsigned>(exec_slots));
        mtp_gather_slot_hc_vec8_kernel<<<grid, k_threads, 0, stream>>>(pool, slot_ids_dev,
                                                                       exec_slots, hc_dim8, out);
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(hc_dim, k_threads)),
                        static_cast<unsigned>(exec_slots));
        mtp_gather_slot_hc_scalar_kernel<<<grid, k_threads, 0, stream>>>(pool, slot_ids_dev,
                                                                         exec_slots, hc_dim, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void mtp_gather_step_tokens(const int32_t* draft_tokens_mat, int exec_slots, int stride,
                            int src_step, int32_t* out_step_toks, cudaStream_t stream) {
    if (exec_slots <= 0) return;
    SEPPIA_CHECK(draft_tokens_mat != nullptr && out_step_toks != nullptr && src_step >= 0 &&
                     src_step < stride,
                 "kernels::control::mtp_gather_step_tokens: invalid arguments");
    const unsigned blocks = static_cast<unsigned>(math::ceil_div(exec_slots, 64));
    mtp_gather_step_tokens_kernel<<<blocks, 64, 0, stream>>>(draft_tokens_mat, exec_slots, stride,
                                                             src_step, out_step_toks);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_scatter_draft_step_tokens(const int32_t* step_toks, int exec_slots, int stride,
                                   int dst_step, int32_t* draft_tokens_mat, cudaStream_t stream) {
    if (exec_slots <= 0) return;
    SEPPIA_CHECK(step_toks != nullptr && draft_tokens_mat != nullptr && dst_step >= 0 &&
                     dst_step < stride,
                 "kernels::control::mtp_scatter_draft_step_tokens: invalid arguments");
    const unsigned blocks = static_cast<unsigned>(math::ceil_div(exec_slots, 64));
    mtp_scatter_draft_step_tokens_kernel<<<blocks, 64, 0, stream>>>(step_toks, exec_slots, stride,
                                                                    dst_step, draft_tokens_mat);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_sample_batch_step_tokens(const int32_t* cand_ids, const float* cand_logits, int exec_slots,
                                  int k_elems, const float* temp_dev, const int32_t* top_k_dev,
                                  const float* top_p_dev, const uint64_t* seed_dev, int step_idx,
                                  int stride, int32_t* draft_tokens_mat, cudaStream_t stream) {
    if (exec_slots <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && cand_logits != nullptr && temp_dev != nullptr &&
                     top_k_dev != nullptr && top_p_dev != nullptr && seed_dev != nullptr &&
                     draft_tokens_mat != nullptr && k_elems >= 1 && k_elems <= 32 &&
                     step_idx >= 0 && step_idx < stride,
                 "kernels::control::mtp_sample_batch_step_tokens: invalid arguments");
    mtp_sample_batch_step_tokens_kernel<<<static_cast<unsigned>(exec_slots), 32, 0, stream>>>(
        cand_ids, cand_logits, k_elems, temp_dev, top_k_dev, top_p_dev, seed_dev, step_idx, stride,
        draft_tokens_mat);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::control
