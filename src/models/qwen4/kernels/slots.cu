#include "models/qwen4/kernels.h"
#include "models/qwen4/kernels/ple_dequant.cuh"
#include "models/qwen4/kernels/ple_tree.h"
#include "kernels/common/norm_rope.cuh"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/head/head_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels {
namespace {

constexpr int k_threads = 256;
constexpr int k_idx_threads = 128;
constexpr int k_ple_uva_warps = 4;
constexpr int k_ple_uva_threads = k_ple_uva_warps * 32;
using seppia::kernels::detail::find_slot_row;
using seppia::kernels::detail::slot_rmsnorm_neox_rope;

__device__ __forceinline__ float select_slot9(int slot, float o0, float o1, float o2, float o3,
                                              float o4, float o5, float o6, float o7, float o8) {
    if (slot <= 3) {
        if (slot <= 1) return slot == 0 ? o0 : o1;
        return slot == 2 ? o2 : o3;
    }
    if (slot <= 5) return slot == 4 ? o4 : o5;
    if (slot <= 7) return slot == 6 ? o6 : o7;
    return o8;
}

template <bool k_tree>
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_deferred_slots_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                       const __nv_bfloat16* __restrict__ gated_val,
                                       const float* __restrict__ conv_w,
                                       const float* __restrict__ state_base,
                                       int64_t state_slot_stride_elems,
                                       __nv_bfloat16* __restrict__ hc_state,
                                       __nv_bfloat16* __restrict__ conv_in_stash,
                                       const seppia::kernels::SlotInput* __restrict__ slots,
                                       const seppia::kernels::TreeSpec* __restrict__ slot_trees,
                                       int channels, uint32_t zero_opaque) {
    const int tx = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * k_threads + tx;
    const int b = static_cast<int>(blockIdx.y);

    seppia::kernels::pdl_wait_fenced(zero_opaque);
    const seppia::kernels::SlotInput s = slots[b];
    if (s.slot_id < 0) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const int n_tok = 1 + s.draft_tokens;
    const int64_t ch = static_cast<int64_t>(channels);
    const float* const st = state_base + static_cast<int64_t>(s.slot_id) * state_slot_stride_elems;

    if constexpr (k_tree) {
        __shared__ float s_hist[9 + k_qwen4_max_tree_nodes][k_threads];
        __shared__ int8_t s_par[k_qwen4_max_tree_nodes];
        __shared__ int8_t s_ple_anc[k_qwen4_max_tree_nodes][3];
        const int nt = min(n_tok, k_qwen4_max_tree_nodes);
        if (tx == 0) {
            const seppia::kernels::TreeSpec& ts = slot_trees[b];
            for (int t = 0; t < nt; ++t) {
                s_par[t] = (t == 0)
                               ? int8_t{-1}
                               : static_cast<int8_t>(seppia::kernels::pdl_load_gpu_relaxed_u8(
                                     reinterpret_cast<const uint8_t*>(&ts.parent[t])));
            }
            for (int t = 0; t < nt; ++t) {
                resolve_ple_anc(s_par, t, s_ple_anc[t]);
            }
        }
        __syncthreads();
        if (c >= channels) {
            seppia::kernels::pdl_launch_dependents();
            return;
        }
        const float w0 = conv_w[static_cast<int64_t>(c) * 4 + 0];
        const float w1 = conv_w[static_cast<int64_t>(c) * 4 + 1];
        const float w2 = conv_w[static_cast<int64_t>(c) * 4 + 2];
        const float w3 = conv_w[static_cast<int64_t>(c) * 4 + 3];
#pragma unroll
        for (int i = 0; i < 9; ++i) s_hist[i][tx] = st[i * ch + c];
        for (int t = 0; t < nt; ++t) {
            const int64_t off = static_cast<int64_t>(s.offset_rows + t) * ch + c;
            const __nv_bfloat16 x_raw = x_norm[off];
            if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
            const float xt = __bfloat162float(x_raw);
            s_hist[9 + t][tx] = xt;
            const float a0 = s_hist[static_cast<int>(s_ple_anc[t][0]) + 9][tx];
            const float a1 = s_hist[static_cast<int>(s_ple_anc[t][1]) + 9][tx];
            const float a2 = s_hist[static_cast<int>(s_ple_anc[t][2]) + 9][tx];
            const float acc = fmaf(w3, xt, fmaf(w2, a2, fmaf(w1, a1, w0 * a0)));
            const float gv = __bfloat162float(gated_val[off]);
            const float h = __bfloat162float(hc_state[off]);
            hc_state[off] = __float2bfloat16_rn(h + gv + seppia::kernels::silu_f32(acc));
        }
    } else {
        (void)slot_trees;
        if (c >= channels) {
            seppia::kernels::pdl_launch_dependents();
            return;
        }
        const float w0 = conv_w[static_cast<int64_t>(c) * 4 + 0];
        const float w1 = conv_w[static_cast<int64_t>(c) * 4 + 1];
        const float w2 = conv_w[static_cast<int64_t>(c) * 4 + 2];
        const float w3 = conv_w[static_cast<int64_t>(c) * 4 + 3];
        float s0 = st[0 * ch + c];
        float s1 = st[1 * ch + c];
        float s2 = st[2 * ch + c];
        float s3 = st[3 * ch + c];
        float s4 = st[4 * ch + c];
        float s5 = st[5 * ch + c];
        float s6 = st[6 * ch + c];
        float s7 = st[7 * ch + c];
        float s8 = st[8 * ch + c];

        for (int t = 0; t < n_tok; ++t) {
            const int64_t off = static_cast<int64_t>(s.offset_rows + t) * ch + c;
            const __nv_bfloat16 x_raw = x_norm[off];
            if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
            const float xt = __bfloat162float(x_raw);
            const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
            const float gv = __bfloat162float(gated_val[off]);
            const float h = __bfloat162float(hc_state[off]);
            hc_state[off] = __float2bfloat16_rn(h + gv + seppia::kernels::silu_f32(acc));

            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = s6;
            s6 = s7;
            s7 = s8;
            s8 = xt;
        }
    }
    seppia::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_commit_slots_kernel(const __nv_bfloat16* __restrict__ conv_in_stash,
                                     float* state_base, int64_t state_slot_stride_elems,
                                     int channels, const seppia::kernels::SlotInput* __restrict__ slots,
                                     const int32_t* __restrict__ slot_accepted,
                                     const seppia::kernels::SlotTreeCommit* __restrict__ slot_commits,
                                     uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);

    seppia::kernels::pdl_wait_fenced(zero_opaque);
    const seppia::kernels::SlotInput s = slots[b];
    const int acc = (s.slot_id >= 0) ? slot_accepted[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens || c >= channels) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const int64_t ch = static_cast<int64_t>(channels);
    float* const st = state_base + static_cast<int64_t>(s.slot_id) * state_slot_stride_elems;
    const float o0 = st[0 * ch + c];
    const float o1 = st[1 * ch + c];
    const float o2 = st[2 * ch + c];
    const float o3 = st[3 * ch + c];
    const float o4 = st[4 * ch + c];
    const float o5 = st[5 * ch + c];
    const float o6 = st[6 * ch + c];
    const float o7 = st[7 * ch + c];
    const float o8 = st[8 * ch + c];

    auto resolve = [&](int j) -> float {
        const int src_i = acc - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int src_dt = (slot_commits != nullptr && src_i < seppia::kernels::k_max_tree_nodes)
                               ? static_cast<int>(slot_commits[b].path[src_i])
                               : src_i;
        const int64_t row = static_cast<int64_t>(s.offset_rows + src_dt);
        return __bfloat162float(conv_in_stash[row * ch + c]);
    };

    st[0 * ch + c] = resolve(0);
    st[1 * ch + c] = resolve(1);
    st[2 * ch + c] = resolve(2);
    st[3 * ch + c] = resolve(3);
    st[4 * ch + c] = resolve(4);
    st[5 * ch + c] = resolve(5);
    st[6 * ch + c] = resolve(6);
    st[7 * ch + c] = resolve(7);
    st[8 * ch + c] = resolve(8);
    seppia::kernels::pdl_launch_dependents();
}

__device__ __forceinline__ uint64_t ple_hash_slot_row(const PleDeviceParams& p,
                                                      const int32_t* __restrict__ tokens,
                                                      const int32_t* __restrict__ prev_tokens,
                                                      const int8_t* __restrict__ tree_parent,
                                                      int row0, int dt, int head) {
    const int n_prev = p.ngram_size - 1;
    const int target_n = (head / p.heads_per_ngram) + 2;
    const int32_t eos = p.eos_token_id;
    const int32_t cur = tokens[row0 + dt];
    const uint64_t c0 = static_cast<uint64_t>(
        cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(p.fallback_token_id));
    uint64_t mixed = c0 * p.multipliers[0];
    bool cut = false;
    int node = dt;
    int prev_back = 0;
    for (int s = 1; s < target_n; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                node = (tree_parent != nullptr && node < seppia::kernels::k_max_tree_nodes)
                           ? static_cast<int>(tree_parent[node])
                           : (node - 1);
            }
            if (node >= 0) {
                t = tokens[row0 + node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) {
                    t = prev_tokens[pi];
                }
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * p.multipliers[s];
    }
    return (mixed % static_cast<uint64_t>(p.head_vocab_sizes[head])) +
           static_cast<uint64_t>(p.head_offsets[head]);
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_slots_kernel(PleUvaView table, PleDeviceParams params,
                                    const int32_t* __restrict__ tokens_dev,
                                    const int32_t* __restrict__ slot_prev_tokens_dev,
                                    int prev_stride_elems,
                                    const seppia::kernels::SlotInput* __restrict__ slots_dev,
                                    const seppia::kernels::TreeSpec* __restrict__ slot_trees_dev,
                                    int bucket_slots, int max_rows,
                                    __nv_bfloat16* __restrict__ out_bf16, uint32_t zero_opaque) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();
    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = max_rows * params.n_heads;

    seppia::kernels::pdl_wait_fenced(zero_opaque);
    if (row_linear >= total_out_rows) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const int row_idx = row_linear / params.n_heads;
    const int head = row_linear - row_idx * params.n_heads;

    int b = -1;
    if (lane == 0) b = find_slot_row(slots_dev, bucket_slots, row_idx);
    b = __shfl_sync(0xFFFFFFFFu, b, 0);
    if (b < 0) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const seppia::kernels::SlotInput s = slots_dev[b];
    const int32_t* const prev =
        slot_prev_tokens_dev
            ? (slot_prev_tokens_dev + static_cast<int64_t>(s.slot_id) * prev_stride_elems)
            : nullptr;
    const int8_t* const tree_parent =
        slot_trees_dev != nullptr ? slot_trees_dev[b].parent : nullptr;
    const int blocks_per_row = params.head_dim >> 5;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks_per_row) * k_block_bytes;
    std::uintptr_t src_addr = 0;
    if (lane == 0) {
        const uint64_t row_id = ple_hash_slot_row(params, tokens_dev, prev, tree_parent,
                                                  s.offset_rows, row_idx - s.offset_rows, head);
        if (row_id < params.total_rows) {
            src_addr = resolve_uva_row_addr(table, row_id, row_bytes);
        }
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr >> 32), 0);
    src_addr = (static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo);
    if (src_addr == 0) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const auto* src_row = reinterpret_cast<const uint8_t*>(src_addr);
    __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(row_linear) * params.head_dim;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* src_blk = src_row + static_cast<std::size_t>(blk) * k_block_bytes;
        for (int i = lane; i < k_block_bytes; i += 32) smem_blk[warp][i] = src_blk[i];
        __syncwarp();
        dst[blk * 32 + lane] = ple_dequant_elem<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
    seppia::kernels::pdl_launch_dependents();
}


__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_slots_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                          const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                          __nv_bfloat16* __restrict__ k_out,
                          const seppia::kernels::SlotInput* __restrict__ slots_dev,
                          const seppia::kernels::TreeSpec* __restrict__ slot_trees_dev, int bucket_slots,
                          int idx_q_heads, int idx_kv_heads, int q_slots, int total_slots,
                          int head_dim, int rotary_dim, float eps, double neg_2_log2_theta_over_d,
                          uint32_t zero_opaque) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];
    __shared__ int64_t s_pos;

    const int blk = static_cast<int>(blockIdx.x);
    const int row_idx = blk / total_slots;
    const int slot = blk - row_idx * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    seppia::kernels::pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = find_slot_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const seppia::kernels::SlotInput si = slots_dev[b];
            const int dt = row_idx - si.offset_rows;
            const int pos_off =
                (slot_trees_dev != nullptr && dt >= 0 && dt < seppia::kernels::k_max_tree_nodes)
                    ? static_cast<int>(slot_trees_dev[b].depth[dt])
                    : dt;
            s_pos = static_cast<int64_t>(si.seq_tokens) + pos_off;
        } else {
            s_pos = -1;
        }
    }
    __syncthreads();
    if (s_pos < 0) {
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const int64_t src_off = static_cast<int64_t>(row_idx) * src_row_stride +
                                    static_cast<int64_t>(idx_q_heads + kh) * head_dim + tid;
            const int64_t dst_off =
                (static_cast<int64_t>(row_idx) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        seppia::kernels::pdl_launch_dependents();
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<int64_t>(row_idx) * src_row_stride +
                               static_cast<int64_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(row_idx) * idx_q_heads + slot) * head_dim;
    slot_rmsnorm_neox_rope<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log2_theta_over_d, s_pos, true, smem, s_rot);
    seppia::kernels::pdl_launch_dependents();
}

}  // namespace

void ple_dilated_conv1d_deferred_slots(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                       const float* conv_w, const float* state_base,
                                       int64_t state_slot_stride_elems, __nv_bfloat16* hc_state,
                                       __nv_bfloat16* conv_in_stash,
                                       const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                                       int channels, int conv_k, int dilation, cudaStream_t stream,
                                       const seppia::kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_deferred_slots: requires conv_k=4, dilation=3");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)),
                    static_cast<unsigned>(bucket_slots));
    if (slot_trees_dev != nullptr) {
        CUDA_CHECK(seppia::kernels::pdl_launch(ple_dilated_conv_deferred_slots_kernel<true>, grid,
                                       dim3(k_threads), 0, stream, seppia::kernels::pdl_device_enabled(),
                                       x_norm, gated_val, conv_w, state_base,
                                       state_slot_stride_elems, hc_state, conv_in_stash, slots_dev,
                                       slot_trees_dev, channels, 0u));
    } else {
        CUDA_CHECK(seppia::kernels::pdl_launch(ple_dilated_conv_deferred_slots_kernel<false>, grid,
                                       dim3(k_threads), 0, stream, seppia::kernels::pdl_device_enabled(),
                                       x_norm, gated_val, conv_w, state_base,
                                       state_slot_stride_elems, hc_state, conv_in_stash, slots_dev,
                                       static_cast<const seppia::kernels::TreeSpec*>(nullptr), channels,
                                       0u));
    }
}

void ple_dilated_conv1d_commit_slots(const __nv_bfloat16* conv_in_stash, float* state_base,
                                     int64_t state_slot_stride_elems, int channels,
                                     const seppia::kernels::SlotInput* slots_dev,
                                     const int32_t* slot_accepted_dev, int bucket_slots,
                                     cudaStream_t stream,
                                     const seppia::kernels::SlotTreeCommit* slot_commits_dev) {
    if (bucket_slots <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_in_stash && state_base && slots_dev && slot_accepted_dev,
                 "qwen4::ple_dilated_conv1d_commit_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)),
                    static_cast<unsigned>(bucket_slots));
    CUDA_CHECK(seppia::kernels::pdl_launch(ple_dilated_conv_commit_slots_kernel, grid, dim3(k_threads), 0,
                                   stream, seppia::kernels::pdl_device_enabled(), conv_in_stash, state_base,
                                   state_slot_stride_elems, channels, slots_dev, slot_accepted_dev,
                                   slot_commits_dev, 0u));
}

namespace {

struct PleUvaSlotsLauncher {
    dim3 grid;
    cudaStream_t stream;
    bool use_pdl;
    const PleUvaView& table;
    const PleDeviceParams& params;
    const int32_t* tokens_dev;
    const int32_t* slot_prev_tokens_dev;
    int prev_stride_elems;
    const seppia::kernels::SlotInput* slots_dev;
    const seppia::kernels::TreeSpec* slot_trees_dev;
    int bucket_slots;
    int max_rows;
    __nv_bfloat16* out_bf16;

    template <weights::Storage k_fmt>
    void operator()() const {
        CUDA_CHECK(seppia::kernels::pdl_launch(
            ple_uva_gather_dequant_slots_kernel<k_fmt>, grid, dim3(k_ple_uva_threads), 0, stream,
            use_pdl, table, params, tokens_dev, slot_prev_tokens_dev, prev_stride_elems, slots_dev,
            slot_trees_dev, bucket_slots, max_rows, out_bf16, 0u));
    }
};

}  // namespace

void ple_uva_gather_dequant_slots(weights::Storage storage, const PleUvaView& table,
                                  const PleDeviceParams& params, const int32_t* tokens_dev,
                                  const int32_t* slot_prev_tokens_dev, int prev_stride_elems,
                                  const seppia::kernels::SlotInput* slots_dev, int bucket_slots,
                                  int max_rows, __nv_bfloat16* out_bf16, cudaStream_t stream,
                                  const seppia::kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(table.active() && tokens_dev && slots_dev && out_bf16,
                 "qwen4::ple_uva_gather_dequant_slots: null pointer");
    for (uint32_t s = 0; s < table.slice_count; ++s) {
        SEPPIA_CHECK(table.slice_ptrs[s] != nullptr,
                     "qwen4::ple_uva_gather_dequant_slots: null UVA slice pointer");
    }
    SEPPIA_CHECK(params.ngram_size >= 2 && params.ngram_size <= k_max_ple_ngram &&
                     params.n_heads > 0 && params.n_heads <= k_max_ple_heads &&
                     params.heads_per_ngram > 0 && params.head_dim > 0 &&
                     (params.head_dim % 32) == 0,
                 "qwen4::ple_uva_gather_dequant_slots: invalid PleDeviceParams");
    if (storage == weights::Storage::fp8_e4m3) {
        SEPPIA_CHECK(std::isfinite(params.fp8_scale) && params.fp8_scale > 0.0f,
                     "qwen4::ple_uva_gather_dequant_slots: invalid fp8_scale");
    }
    const int total_out_rows = max_rows * params.n_heads;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps)));
    const bool use_pdl = seppia::kernels::pdl_device_enabled();
    const bool dispatched = dispatch_ple_uva_storage(
        storage, PleUvaSlotsLauncher{grid, stream, use_pdl, table, params, tokens_dev,
                                     slot_prev_tokens_dev, prev_stride_elems, slots_dev,
                                     slot_trees_dev, bucket_slots, max_rows, out_bf16});
    SEPPIA_CHECK(dispatched, "qwen4::ple_uva_gather_dequant_slots: unsupported PLE storage");
}


void qsa_idx_prep_slots_bf16(const __nv_bfloat16* qk_src, int src_row_stride,
                             const float* q_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                             int idx_q_heads, int idx_kv_heads, int head_dim, int rotary_dim,
                             float eps, float rope_theta, bool prepare_q, bool copy_k,
                             cudaStream_t stream, const seppia::kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || max_rows <= 0 || (!prepare_q && !copy_k)) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int total_slots = q_slots + (copy_k ? idx_kv_heads : 0);
    const double neg_2_log2_theta_over_d =
        rotary_dim > 0 ? (-2.0 * std::log2(static_cast<double>(rope_theta)) /
                          static_cast<double>(rotary_dim))
                       : 0.0;
    const dim3 grid(static_cast<unsigned>(max_rows * total_slots));
    CUDA_CHECK(seppia::kernels::pdl_launch(qsa_idx_prep_slots_kernel, grid, dim3(k_idx_threads), 0, stream,
                                   seppia::kernels::pdl_device_enabled(), qk_src, src_row_stride, q_norm_w,
                                   q_out, k_out, slots_dev, slot_trees_dev, bucket_slots,
                                   idx_q_heads, idx_kv_heads, q_slots, total_slots, head_dim,
                                   rotary_dim, eps, neg_2_log2_theta_over_d, 0u));
}

}  // namespace seppia::models::qwen4::kernels
