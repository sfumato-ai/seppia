#include "models/common/dflash2/kernels/select_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::dflash2::kernels {
namespace {

using weights::QuantFormat;
using detail::dispatch_codebook_fmt;
using detail::dot_succ_warp;
using detail::load_pred_h_to_smem;
using seppia::kernels::k_max_batch_tree_slots;
using seppia::kernels::k_max_tree_nodes;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_wait_fenced;

template <int MaxNodes>
__device__ __forceinline__ void pack_dfs_tree_spec(
    int n_nodes, const int32_t (&sm_raw_tok)[MaxNodes], const int8_t (&sm_raw_par)[MaxNodes],
    const int8_t (&sm_raw_dep)[MaxNodes], int8_t (&sm_first_ch)[MaxNodes],
    int8_t (&sm_next_sib)[MaxNodes], int8_t (&sm_sub_sz)[MaxNodes], int8_t (&sm_stk)[MaxNodes],
    int8_t (&sm_raw_to_dfs)[MaxNodes], int8_t (&sm_dfs_to_raw)[MaxNodes],
    seppia::kernels::TreeSpec& ts, int32_t* draft_tokens_out) {
    for (int i = 0; i < MaxNodes; ++i) {
        sm_first_ch[i] = -1;
        sm_next_sib[i] = -1;
        sm_sub_sz[i] = 1;
    }
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        ts.parent[i] = -1;
        ts.depth[i] = 0;
        ts.attn_mask[i] = 0ULL;
        ts.child_mask[i] = 0ULL;
        ts.tokens[i] = 0;
    }
    ts.pad[0] = 0u;
    ts.pad[1] = 0u;

    for (int r = n_nodes - 1; r >= 1; --r) {
        const int p = static_cast<int>(sm_raw_par[r]);
        sm_sub_sz[p] =
            static_cast<int8_t>(static_cast<int>(sm_sub_sz[p]) + static_cast<int>(sm_sub_sz[r]));
        sm_next_sib[r] = sm_first_ch[p];
        sm_first_ch[p] = static_cast<int8_t>(r);
    }

    int top = 0;
    int n_dfs = 0;
    sm_stk[top++] = 0;
    while (top > 0) {
        const int r = static_cast<int>(sm_stk[--top]);
        sm_raw_to_dfs[r] = static_cast<int8_t>(n_dfs);
        sm_dfs_to_raw[n_dfs] = static_cast<int8_t>(r);
        ++n_dfs;

        const int base = top;
        for (int c = static_cast<int>(sm_first_ch[r]); c >= 0;
             c = static_cast<int>(sm_next_sib[c])) {
            sm_stk[top++] = static_cast<int8_t>(c);
        }
        for (int i = base + 1; i < top; ++i) {
            const int8_t key = sm_stk[i];
            const int key_sz = static_cast<int>(sm_sub_sz[key]);
            int j = i - 1;
            while (j >= base &&
                   (static_cast<int>(sm_sub_sz[sm_stk[j]]) < key_sz ||
                    (static_cast<int>(sm_sub_sz[sm_stk[j]]) == key_sz && sm_stk[j] > key))) {
                sm_stk[j + 1] = sm_stk[j];
                --j;
            }
            sm_stk[j + 1] = key;
        }
    }

    ts.num_nodes = n_nodes;
    int max_dep = 0;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        ts.tokens[b] = sm_raw_tok[r];
        if (b > 0 && b <= k_max_block_size && draft_tokens_out != nullptr) {
            draft_tokens_out[b - 1] = sm_raw_tok[r];
        }
        const int par =
            (b == 0) ? -1 : static_cast<int>(sm_raw_to_dfs[static_cast<int>(sm_raw_par[r])]);
        const int dep = static_cast<int>(sm_raw_dep[r]);
        ts.parent[b] = static_cast<int8_t>(par);
        ts.depth[b] = static_cast<int8_t>(dep);
        if (dep > max_dep) max_dep = dep;
        if (b > 0) {
            ts.child_mask[par] |= (uint64_t{1} << b);
            ts.attn_mask[b] = ts.attn_mask[par] | (uint64_t{1} << b);
        } else {
            ts.attn_mask[0] = 1ULL;
        }
    }
    ts.max_depth = max_dep;
}

__device__ __forceinline__ void write_linear_tree_spec(seppia::kernels::TreeSpec& ts,
                                                       int n_nodes, int32_t anchor) {
    ts.num_nodes = n_nodes;
    ts.max_depth = (n_nodes > 0) ? (n_nodes - 1) : 0;
    ts.pad[0] = 0u;
    ts.pad[1] = 0u;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        if (i < n_nodes) {
            ts.parent[i] = (i == 0) ? int8_t{-1} : static_cast<int8_t>(i - 1);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = seppia::kernels::prefix_bitmask_u64(i + 1);
            ts.child_mask[i] = (i + 1 < n_nodes) ? (uint64_t{1} << (i + 1)) : 0ULL;
            ts.tokens[i] = (i == 0) ? anchor : 0;
        } else {
            ts.parent[i] = -1;
            ts.depth[i] = 0;
            ts.attn_mask[i] = 0ULL;
            ts.child_mask[i] = 0ULL;
            ts.tokens[i] = 0;
        }
    }
}

__device__ __forceinline__ void copy_tree_spec(seppia::kernels::TreeSpec& dst,
                                               const seppia::kernels::TreeSpec& src) {
    dst.num_nodes = src.num_nodes;
    dst.max_depth = src.max_depth;
    dst.pad[0] = src.pad[0];
    dst.pad[1] = src.pad[1];
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        dst.parent[i] = src.parent[i];
        dst.depth[i] = src.depth[i];
        dst.attn_mask[i] = src.attn_mask[i];
        dst.child_mask[i] = src.child_mask[i];
        dst.tokens[i] = src.tokens[i];
    }
}

__device__ __forceinline__ void zero_tree_meta(draft::TreeDraftMeta& meta) {
    meta.probe_count = 0;
    meta.spine_len = 0;
    meta.deep_prob = 0.0f;
    meta.exp_spine = 0.0f;
    for (int i = 0; i < draft::k_max_tree_probes; ++i) {
        meta.probe_nodes[i] = 0;
        meta.probe_exp_tokens[i] = 0.0f;
    }
    for (int i = 0; i < k_max_tree_nodes; ++i) meta.spine_tokens[i] = 0;
}

template <int MaxNodes>
__device__ __forceinline__ void fill_tree_meta(int actual_nodes, int evict_nodes,
                                               const int32_t (&sm_raw_tok)[MaxNodes],
                                               const int8_t (&sm_raw_par)[MaxNodes],
                                               const int8_t (&sm_raw_dep)[MaxNodes],
                                               const float (&sm_true_prob)[MaxNodes],
                                               int (&sm_probes)[draft::k_max_tree_probes],
                                               draft::TreeDraftMeta& meta) {
    zero_tree_meta(meta);
    int pcnt = 0;
    auto push_probe = [&](int k) {
        if (k < 1 || k > actual_nodes) return;
        for (int i = 0; i < pcnt; ++i) {
            if (sm_probes[i] == k) return;
        }
        if (pcnt < draft::k_max_tree_probes) sm_probes[pcnt++] = k;
    };

    if (actual_nodes <= 4) {
        push_probe(actual_nodes);
    } else if (actual_nodes <= 8) {
        const int p0 = (evict_nodes >= 4 && evict_nodes < actual_nodes)
                           ? evict_nodes
                           : max(4, (actual_nodes * 5) / 8);
        push_probe(p0);
        push_probe(actual_nodes);
    } else {
        int q0 = max(4, actual_nodes / 4);
        int q1 = max(q0 + 1, actual_nodes / 2);
        int q2 = max(q1 + 1, (actual_nodes * 3) / 4);
        if (evict_nodes >= 4 && evict_nodes < actual_nodes) {
            const int d0 = abs(evict_nodes - q0);
            const int d1 = abs(evict_nodes - q1);
            const int d2 = abs(evict_nodes - q2);
            if (d0 <= d1 && d0 <= d2) q0 = evict_nodes;
            else if (d1 <= d2) q1 = evict_nodes;
            else q2 = evict_nodes;
        }
        push_probe(q0);
        push_probe(q1);
        push_probe(q2);
        push_probe(actual_nodes);
        for (int i = 1; i < pcnt; ++i) {
            const int key = sm_probes[i];
            int j = i - 1;
            while (j >= 0 && sm_probes[j] > key) {
                sm_probes[j + 1] = sm_probes[j];
                --j;
            }
            sm_probes[j + 1] = key;
        }
    }

    meta.probe_count = static_cast<int8_t>(pcnt);
    float cum_e = 1.0f;
    int r = 1;
    for (int pi = 0; pi < pcnt; ++pi) {
        const int k = sm_probes[pi];
        while (r < k) {
            cum_e += sm_true_prob[r];
            ++r;
        }
        meta.probe_nodes[pi] = static_cast<int8_t>(k);
        meta.probe_exp_tokens[pi] = cum_e;
    }

    const int min_cascade_depth = min(5, max(1, actual_nodes - 1));
    int best_leaf = -1;
    int best_depth = 0;
    float best_leaf_prob = 0.0f;
    for (int i = 1; i < actual_nodes; ++i) {
        const int dep = static_cast<int>(sm_raw_dep[i]);
        if (dep < min_cascade_depth) continue;
        const float p = sm_true_prob[i];
        const bool better_high = (p >= 0.35f && best_leaf_prob < 0.35f);
        const bool both_high = (p >= 0.35f && best_leaf_prob >= 0.35f);
        const bool deeper = (dep > best_depth);
        if (best_leaf < 0 || better_high ||
            (both_high && (deeper || (dep == best_depth && p > best_leaf_prob))) ||
            (!both_high && best_leaf_prob < 0.35f &&
             (deeper || (dep == best_depth && p > best_leaf_prob)))) {
            best_leaf = i;
            best_depth = dep;
            best_leaf_prob = p;
        }
    }
    meta.deep_prob = best_leaf_prob;
    if (best_leaf >= 0) {
        meta.spine_len = best_depth + 1;
        float spine_e = 0.0f;
        int cur = best_leaf;
        for (int d = best_depth; d >= 0; --d) {
            meta.spine_tokens[d] = sm_raw_tok[cur];
            spine_e += sm_true_prob[cur];
            cur = static_cast<int>(sm_raw_par[cur]);
        }
        meta.exp_spine = spine_e;
    } else {
        meta.spine_len = 0;
        meta.exp_spine = 0.0f;
    }
}

template <QuantFormat Fmt, int MaxNodes, bool IsSolo>
__device__ __forceinline__ void selector_tree_impl(
    const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
    const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
    const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
    DeviceParams* __restrict__ solo_params, BatchDeviceParams* __restrict__ batch_params,
    int pred_slots, int top_k, int rank, float post_softcap, uint32_t zero_opaque) {
    const int bi = IsSolo ? 0 : static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ float sm_cand_prob[MaxNodes][k_max_top_k];
    __shared__ float sm_cand_true_prob[MaxNodes][k_max_top_k];
    __shared__ uint8_t sm_cand_used[MaxNodes][k_max_top_k];
    __shared__ int32_t sm_raw_tok[MaxNodes];
    __shared__ float sm_raw_prob[MaxNodes];
    __shared__ float sm_true_prob[MaxNodes];
    __shared__ int8_t sm_raw_par[MaxNodes];
    __shared__ int8_t sm_raw_dep[MaxNodes];
    __shared__ int8_t sm_raw_nch[MaxNodes];
    __shared__ int8_t sm_raw_on_suf[MaxNodes];
    __shared__ int8_t sm_suf_slot[MaxNodes];
    __shared__ int8_t sm_suf_inj[MaxNodes];
    __shared__ float sm_wbest_p[16];
    __shared__ int sm_wbest_i[16];
    __shared__ int sm_expand_u;
    __shared__ int sm_actual_nodes;
    __shared__ int sm_exhausted;
    __shared__ int8_t sm_first_ch[MaxNodes];
    __shared__ int8_t sm_next_sib[MaxNodes];
    __shared__ int8_t sm_sub_sz[MaxNodes];
    __shared__ int8_t sm_stk[MaxNodes];
    __shared__ int8_t sm_raw_to_dfs[MaxNodes];
    __shared__ int8_t sm_dfs_to_raw[MaxNodes];
    __shared__ int sm_probes[draft::k_max_tree_probes];

    pdl_wait_fenced(zero_opaque);

    const float raw_temp = IsSolo ? pdl_ldg_dep_f32(&solo_params->temperature)
                                  : pdl_ldg_dep_f32(&batch_params->in.temperatures[bi]);
    const float tree_temp =
        IsSolo ? pdl_ldg_dep_f32(&solo_params->tree_temp) : ((raw_temp <= 0.0f) ? 1.25f : 1.60f);
    const float depth_decay =
        IsSolo ? pdl_ldg_dep_f32(&solo_params->tree_depth_decay) : 0.95f;
    const int max_width =
        IsSolo ? min(top_k, max(1, static_cast<int>(pdl_ldg_dep_i32(&solo_params->tree_max_width))))
               : min(top_k, 4);
    const int req_target = IsSolo ? static_cast<int>(pdl_ldg_dep_i32(&solo_params->tree_target_nodes))
                                  : static_cast<int>(pdl_ldg_dep_i32(&batch_params->in.tree_target_nodes));
    const int default_target = min(MaxNodes, pred_slots + 1);
    const int target_nodes =
        (req_target > 0) ? min(MaxNodes, max(1, req_target)) : default_target;
    const int req_evict =
        IsSolo ? static_cast<int>(pdl_ldg_dep_i32(&solo_params->tree_evict_nodes)) : 0;
    const int suf_ml = IsSolo ? pdl_ldg_dep_i32(&solo_params->suffix_hint.match_len) : 0;
    const int suf_cnt = IsSolo ? pdl_ldg_dep_i32(&solo_params->suffix_hint.count) : 0;

    const std::size_t slot_c_base =
        IsSolo ? std::size_t{0}
               : static_cast<std::size_t>(bi * pred_slots) * static_cast<std::size_t>(top_k);
    const std::size_t slot_h_base =
        IsSolo ? std::size_t{0}
               : static_cast<std::size_t>(bi * pred_slots) * static_cast<std::size_t>(rank);

    if constexpr (IsSolo) {
        if (tree_temp <= 0.0f || max_width <= 1) {
            const int lin_nodes = min(target_nodes, pred_slots + 1);
            const int lin_slots = lin_nodes - 1;
            const int evict_n = (req_evict >= 4) ? min(req_evict, lin_nodes) : 0;
            if (tid == 0) {
                const int32_t anchor = solo_params->block_ids[0];
                sm_raw_tok[0] = anchor;
                write_linear_tree_spec(solo_params->tree_spec, lin_nodes, anchor);
                if (evict_n >= 4 && evict_n < lin_nodes) {
                    write_linear_tree_spec(solo_params->tree_spec_evict, evict_n, anchor);
                } else {
                    write_linear_tree_spec(solo_params->tree_spec_evict, lin_nodes, anchor);
                }
                zero_tree_meta(solo_params->tree_meta);
                if (evict_n >= 4 && evict_n < lin_nodes) {
                    solo_params->tree_meta.probe_count = 2;
                    solo_params->tree_meta.probe_nodes[0] = static_cast<int8_t>(evict_n);
                    solo_params->tree_meta.probe_nodes[1] = static_cast<int8_t>(lin_nodes);
                    solo_params->tree_meta.probe_exp_tokens[0] = static_cast<float>(evict_n);
                    solo_params->tree_meta.probe_exp_tokens[1] = static_cast<float>(lin_nodes);
                } else {
                    solo_params->tree_meta.probe_count = 1;
                    solo_params->tree_meta.probe_nodes[0] = static_cast<int8_t>(lin_nodes);
                    solo_params->tree_meta.probe_exp_tokens[0] = static_cast<float>(lin_nodes);
                }
                solo_params->draft_count = lin_slots;
                solo_params->tree_exhausted = (lin_nodes < target_nodes) ? 1 : 0;
            }
            __syncthreads();
            for (int s = 0; s < lin_slots; ++s) {
                const int32_t pred_tok = sm_raw_tok[s];
                const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
                load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                         rank, tid, sm_ph);
                __syncthreads();
                for (int c = warp; c < top_k; c += 16) {
                    const std::size_t c_idx =
                        static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                        static_cast<std::size_t>(c);
                    const float dot = dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph,
                                                         pdl_ldg_dep_i32(cand_ids + c_idx),
                                                         succ_vocab, rank, lane);
                    if (lane == 0) {
                        float sc = pdl_ldg_dep_f32(unary_logits + c_idx) + dot;
                        if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                        sm_scores[c] = sc;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int best_c = 0;
                    float best_v = sm_scores[0];
                    for (int k = 1; k < top_k; ++k) {
                        if (sm_scores[k] > best_v) {
                            best_v = sm_scores[k];
                            best_c = k;
                        }
                    }
                    const int32_t chosen =
                        cand_ids[static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                                 static_cast<std::size_t>(best_c)];
                    sm_raw_tok[s + 1] = chosen;
                    solo_params->tree_spec.tokens[s + 1] = chosen;
                    if (s + 1 < solo_params->tree_spec_evict.num_nodes) {
                        solo_params->tree_spec_evict.tokens[s + 1] = chosen;
                    }
                    if (s < k_max_block_size) solo_params->draft_tokens[s] = chosen;
                }
                __syncthreads();
            }
            pdl_launch_dependents();
            return;
        }
    }

    if (tid == 0) {
        sm_raw_tok[0] =
            IsSolo ? solo_params->block_ids[0] : pdl_ldg_dep_i32(&batch_params->in.anchor_tokens[bi]);
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_raw_on_suf[0] = (IsSolo && suf_ml >= 6 && suf_cnt > 0) ? 1 : 0;
        sm_expand_u = (pred_slots > 0 && target_nodes > 1) ? 0 : -1;
        sm_actual_nodes = target_nodes;
        sm_exhausted = 0;
        for (int i = 0; i < MaxNodes; ++i) {
            sm_suf_slot[i] = -1;
            sm_suf_inj[i] = 0;
        }
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float eff_raw_temp = (raw_temp > 0.0f) ? (raw_temp * k_draft_temp_scale) : 0.0f;
    const float inv_t_raw = (eff_raw_temp > 0.0f) ? (1.0f / fmaxf(eff_raw_temp, 1e-6f)) : 1.0f;

    const int max_steps = target_nodes - 1;
    for (int step = 0; step < max_steps; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off =
                slot_h_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                     rank, tid, sm_ph);
            __syncthreads();

            for (int c = warp; c < top_k; c += 16) {
                const std::size_t c_idx =
                    slot_c_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(c);
                const float dot = dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph,
                                                     pdl_ldg_dep_i32(cand_ids + c_idx), succ_vocab,
                                                     rank, lane);
                if (lane == 0) {
                    float sc = pdl_ldg_dep_f32(unary_logits + c_idx) + dot;
                    if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                    sm_scores[c] = sc;
                }
            }
            __syncthreads();

            const bool on_suf = IsSolo && (sm_raw_on_suf[u] != 0) && (suf_ml >= 6) && (s < suf_cnt);
            if constexpr (IsSolo) {
                if (on_suf && tid == 0) {
                    const int32_t st = solo_params->suffix_hint.tokens[s];
                    const std::size_t c_base =
                        static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k);
                    int hit = -1;
                    for (int k = 0; k < top_k; ++k) {
                        if (cand_ids[c_base + static_cast<std::size_t>(k)] == st) {
                            hit = k;
                            break;
                        }
                    }
                    if (hit >= 0) {
                        sm_scores[hit] += 0.35f * static_cast<float>(suf_ml - 5);
                        sm_suf_slot[u] = static_cast<int8_t>(hit);
                        sm_suf_inj[u] = 0;
                    } else {
                        int kmin = 0;
                        float vmin = sm_scores[0];
                        for (int k = 1; k < top_k; ++k) {
                            if (sm_scores[k] < vmin) {
                                vmin = sm_scores[k];
                                kmin = k;
                            }
                        }
                        sm_suf_slot[u] = static_cast<int8_t>(kmin);
                        sm_suf_inj[u] = 1;
                    }
                }
                __syncthreads();
            }

            if (tid < 32) {
                const bool valid_k = tid < top_k;
                const float sc = valid_k ? sm_scores[tid] : -INFINITY;
                float mx = sc;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                }
                const float e = valid_k ? __expf((sc - mx) * inv_t) : 0.0f;
                const float e_raw = valid_k ? __expf((sc - mx) * inv_t_raw) : 0.0f;
                float sum_e = e;
                float sum_e_raw = e_raw;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
                    sum_e_raw += __shfl_xor_sync(0xFFFFFFFFu, sum_e_raw, off);
                }
                float prob = e * ((sm_raw_prob[u] * depth_decay) / fmaxf(sum_e, 1e-30f));
                float true_prob = sm_true_prob[u] * (e_raw / fmaxf(sum_e_raw, 1e-30f));
                if constexpr (IsSolo) {
                    if (on_suf && sm_suf_inj[u] != 0 && tid == static_cast<int>(sm_suf_slot[u])) {
                        const float p_cond =
                            (u == 0) ? fminf(0.50f, 0.08f * static_cast<float>(suf_ml - 4)) : 0.80f;
                        prob = sm_raw_prob[u] * p_cond;
                        true_prob = sm_true_prob[u] * p_cond;
                    }
                }
                sm_cand_prob[u][tid] = prob;
                sm_cand_true_prob[u][tid] = true_prob;
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        float my_p = -1.0f;
        int my_idx = 0;
        for (int ui = warp; ui <= step; ui += 16) {
            if (static_cast<int>(sm_raw_dep[ui]) < pred_slots &&
                static_cast<int>(sm_raw_nch[ui]) < max_width && sm_cand_used[ui][lane] == 0) {
                const float cp = sm_cand_prob[ui][lane];
                const int ci = (ui << 5) | lane;
                if (cp > my_p || (cp == my_p && ci < my_idx)) {
                    my_p = cp;
                    my_idx = ci;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float op = __shfl_down_sync(0xFFFFFFFFu, my_p, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, my_idx, off);
            if (op > my_p || (op == my_p && oi < my_idx)) {
                my_p = op;
                my_idx = oi;
            }
        }
        if (lane == 0) {
            sm_wbest_p[warp] = my_p;
            sm_wbest_i[warp] = my_idx;
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 16; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            if (best_p < 0.0f) {
                sm_actual_nodes = step + 1;
                sm_exhausted = 1;
                sm_expand_u = -1;
            } else {
                const int best_u = best_idx >> 5;
                const int best_c = best_idx & 31;
                const int v = step + 1;
                const int s_par = static_cast<int>(sm_raw_dep[best_u]);
                sm_cand_used[best_u][best_c] = 1;
                sm_raw_nch[best_u]++;
                const bool picked_suf =
                    IsSolo && (sm_raw_on_suf[best_u] != 0) &&
                    (best_c == static_cast<int>(sm_suf_slot[best_u]));
                sm_raw_tok[v] =
                    (IsSolo && picked_suf && sm_suf_inj[best_u] != 0)
                        ? solo_params->suffix_hint.tokens[s_par]
                        : cand_ids[slot_c_base +
                                   static_cast<std::size_t>(s_par) * static_cast<std::size_t>(top_k) +
                                   static_cast<std::size_t>(best_c)];
                sm_raw_par[v] = static_cast<int8_t>(best_u);
                sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
                sm_raw_nch[v] = 0;
                sm_raw_prob[v] = best_p;
                sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
                sm_raw_on_suf[v] = picked_suf ? 1 : 0;
                sm_expand_u =
                    (static_cast<int>(sm_raw_dep[v]) < pred_slots && step + 1 < max_steps) ? v : -1;
            }
        }
        __syncthreads();
        if (sm_exhausted != 0) break;
    }

    if (tid == 0) {
        const int actual_nodes = sm_actual_nodes;
        if constexpr (IsSolo) {
            pack_dfs_tree_spec<MaxNodes>(actual_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                         sm_first_ch, sm_next_sib, sm_sub_sz, sm_stk,
                                         sm_raw_to_dfs, sm_dfs_to_raw, solo_params->tree_spec,
                                         solo_params->draft_tokens);
            const int evict_nodes = (req_evict >= 4) ? min(req_evict, actual_nodes) : 0;
            if (evict_nodes >= 4 && evict_nodes < actual_nodes) {
                pack_dfs_tree_spec<MaxNodes>(evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                             sm_first_ch, sm_next_sib, sm_sub_sz, sm_stk,
                                             sm_raw_to_dfs, sm_dfs_to_raw,
                                             solo_params->tree_spec_evict, nullptr);
            } else {
                copy_tree_spec(solo_params->tree_spec_evict, solo_params->tree_spec);
            }
            fill_tree_meta<MaxNodes>(actual_nodes, evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                     sm_true_prob, sm_probes, solo_params->tree_meta);
            solo_params->draft_count = actual_nodes - 1;
            solo_params->tree_exhausted = (actual_nodes < target_nodes) ? 1 : 0;
        } else {
            int32_t* tok_out = batch_params->out.draft_tokens + bi * k_max_block_size;
            float* conf_out = batch_params->out.draft_confidences + bi * k_max_block_size;
            pack_dfs_tree_spec<MaxNodes>(actual_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep,
                                         sm_first_ch, sm_next_sib, sm_sub_sz, sm_stk,
                                         sm_raw_to_dfs, sm_dfs_to_raw,
                                         batch_params->out.slot_trees[bi], tok_out);
            const int copy_c = min(actual_nodes - 1, k_max_block_size);
            for (int s = 0; s < copy_c; ++s) {
                conf_out[s] = sm_true_prob[static_cast<int>(sm_dfs_to_raw[s + 1])];
            }
            batch_params->out.draft_counts[bi] = actual_nodes - 1;
        }
    }
    pdl_launch_dependents();
}

template <QuantFormat Fmt, int MaxNodes>
__global__ void __launch_bounds__(512, 1)
selector_tree_solo_kernel(const int32_t* __restrict__ cand_ids,
                          const float* __restrict__ unary_logits,
                          const __nv_bfloat16* __restrict__ h_sel,
                          const void* __restrict__ pred_data,
                          const void* __restrict__ pred_scales,
                          const void* __restrict__ succ_data,
                          const void* __restrict__ succ_scales, int32_t pred_vocab,
                          int32_t succ_vocab, DeviceParams* __restrict__ params, int pred_slots,
                          int top_k, int rank, float post_softcap, uint32_t zero_opaque) {
    selector_tree_impl<Fmt, MaxNodes, true>(cand_ids, unary_logits, h_sel, pred_data, pred_scales,
                                            succ_data, succ_scales, pred_vocab, succ_vocab, params,
                                            nullptr, pred_slots, top_k, rank, post_softcap,
                                            zero_opaque);
}

template <QuantFormat Fmt, int MaxNodes>
__global__ void __launch_bounds__(512, 1)
selector_tree_slots_kernel(const int32_t* __restrict__ cand_ids,
                           const float* __restrict__ unary_logits,
                           const __nv_bfloat16* __restrict__ h_sel,
                           const void* __restrict__ pred_data,
                           const void* __restrict__ pred_scales,
                           const void* __restrict__ succ_data,
                           const void* __restrict__ succ_scales, int32_t pred_vocab,
                           int32_t succ_vocab, BatchDeviceParams* __restrict__ params,
                           int pred_slots, int top_k, int rank, float post_softcap,
                           uint32_t zero_opaque) {
    selector_tree_impl<Fmt, MaxNodes, false>(cand_ids, unary_logits, h_sel, pred_data, pred_scales,
                                             succ_data, succ_scales, pred_vocab, succ_vocab,
                                             nullptr, params, pred_slots, top_k, rank,
                                             post_softcap, zero_opaque);
}

}  // namespace

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int pred_slots, int top_k, int rank,
                   float post_softcap, Stream stream, int max_nodes_tier) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree: null pointer");
    SEPPIA_CHECK(pred_slots >= 1 && pred_slots < k_max_block_size && top_k >= 1 &&
                     top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree: invalid shape");
    const bool pdl = pdl_device_enabled();
    const bool wide = (max_nodes_tier > 16);
    dispatch_codebook_fmt(
        pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
            constexpr QuantFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
            if (wide) {
                CUDA_CHECK(pdl_launch(selector_tree_solo_kernel<k_fmt, 64>, dim3(1), dim3(512), 0,
                                      stream, pdl, cand_ids, unary_logits, h_sel,
                                      pred_codebook.data, ps, succ_codebook.data, ss,
                                      pred_codebook.rows, succ_codebook.rows, params_dev,
                                      pred_slots, top_k, rank, post_softcap, 0u));
            } else {
                CUDA_CHECK(pdl_launch(selector_tree_solo_kernel<k_fmt, 16>, dim3(1), dim3(512), 0,
                                      stream, pdl, cand_ids, unary_logits, h_sel,
                                      pred_codebook.data, ps, succ_codebook.data, ss,
                                      pred_codebook.rows, succ_codebook.rows, params_dev,
                                      pred_slots, top_k, rank, post_softcap, 0u));
            }
        });
}

void selector_tree_slots(const int32_t* cand_ids, const float* unary_logits,
                         const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                         const weights::Dense& succ_codebook, BatchDeviceParams* params_dev,
                         int num_slots, int pred_slots_per_req, int top_k, int rank,
                         float post_softcap, Stream stream, int max_nodes_tier) {
    if (num_slots <= 0 || pred_slots_per_req <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree_slots: null pointer");
    SEPPIA_CHECK(num_slots <= k_max_batch_tree_slots && pred_slots_per_req < k_max_block_size &&
                     top_k >= 1 && top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree_slots: invalid shape");
    const bool pdl = pdl_device_enabled();
    const bool wide = (max_nodes_tier > 16);
    dispatch_codebook_fmt(
        pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
            constexpr QuantFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
            if (wide) {
                CUDA_CHECK(pdl_launch(selector_tree_slots_kernel<k_fmt, 64>,
                                      dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream,
                                      pdl, cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                                      succ_codebook.data, ss, pred_codebook.rows,
                                      succ_codebook.rows, params_dev, pred_slots_per_req, top_k,
                                      rank, post_softcap, 0u));
            } else {
                CUDA_CHECK(pdl_launch(selector_tree_slots_kernel<k_fmt, 16>,
                                      dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream,
                                      pdl, cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                                      succ_codebook.data, ss, pred_codebook.rows,
                                      succ_codebook.rows, params_dev, pred_slots_per_req, top_k,
                                      rank, post_softcap, 0u));
            }
        });
}

}  // namespace seppia::dflash2::kernels
