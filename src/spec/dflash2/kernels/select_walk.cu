#include "spec/dflash2/kernels/select.cuh"
#include "kernels/head/head_device.cuh"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::spec::dflash2::kernels {
namespace {

using weights::QuantFormat;
using detail::dispatch_codebook_fmt;
using detail::dot_succ_warp;
using detail::load_pred_h_to_smem;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_sum;

__device__ __forceinline__ void bellman_step(float step_prob, int slot, float step_cost_ratio,
                                             float min_cum_prob, float& cum_surv, float& exp_toks,
                                             float& best_rate, int& best_k, int& sm_stop) {
    cum_surv *= step_prob;
    if (!(cum_surv >= 0.0f) || (min_cum_prob > 0.0f && cum_surv < min_cum_prob)) {
        sm_stop = 1;
        return;
    }
    exp_toks += cum_surv;
    const int k = slot + 1;
    if (step_cost_ratio > 0.0f) {
        const float rate = exp_toks / (1.0f + static_cast<float>(k - 1) * step_cost_ratio);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
        if (cum_surv <= best_rate * step_cost_ratio) sm_stop = 1;
    } else if (min_cum_prob > 0.0f) {
        best_k = k;
    }
}

__device__ __forceinline__ bool warp_argmax_scores(const float* sm_scores, int top_k, int lane,
                                                   float val, float& best_val, int& best_idx) {
    const bool any_nan = (__any_sync(0xFFFFFFFFu, (lane < top_k) && (val != val)) != 0);
    if (any_nan) {
        best_idx = 0;
        best_val = -INFINITY;
        if (lane == 0) {
            for (int c = 0; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) {
                    best_idx = c;
                    best_val = v;
                    break;
                }
            }
        }
        return true;
    }
    best_val = val;
    best_idx = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    return false;
}

template <QuantFormat Fmt>
__global__ void __launch_bounds__(512, 1)
selector_walk_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
                     const int32_t* __restrict__ anchor_dev, int32_t anchor_scalar,
                     const float* __restrict__ temp_dev, float temp_scalar, int slots, int top_k,
                     int rank, float post_softcap, int32_t* __restrict__ draft_tokens_out,
                     int32_t* __restrict__ draft_count_out, float* __restrict__ draft_confidences_out,
                     float conf_threshold, const int32_t* __restrict__ top_k_dev,
                     const float* __restrict__ top_p_dev, const uint64_t* __restrict__ seed_dev,
                     int32_t* __restrict__ sparse_ids_out, float* __restrict__ sparse_probs_out,
                     float step_cost_ratio, float c0_ratio,
                     const spec::TreeCut* __restrict__ tree_cut_dev, uint32_t zero_opaque) {
    constexpr int k_warps = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;
    __shared__ int sm_stop;

    pdl_wait_fenced(zero_opaque);

    const float eff_step_cost =
        (tree_cut_dev != nullptr) ? pdl_ldg_dep_f32(&tree_cut_dev->walk_step_cost)
                                  : step_cost_ratio;
    const float eff_c0 =
        (tree_cut_dev != nullptr) ? pdl_ldg_dep_f32(&tree_cut_dev->walk_c0) : c0_ratio;
    const float eff_min_cum =
        (tree_cut_dev != nullptr) ? pdl_ldg_dep_f32(&tree_cut_dev->walk_min_cum_prob) : 0.0f;

    float cum_surv = 1.0f;
    float exp_toks = 1.0f;
    const bool adaptive = (eff_step_cost > 0.0f) || (eff_min_cum > 0.0f);
    int best_k = (eff_step_cost > 0.0f && eff_c0 > 0.0f) ? 0
                                                         : ((eff_min_cum > 0.0f) ? 0 : slots);
    float best_rate = (eff_step_cost > 0.0f && eff_c0 > 0.0f) ? (1.0f / eff_c0) : 0.0f;

    if (tid == 0) {
        sm_pred_tok = anchor_dev != nullptr ? pdl_ldg_dep_i32(anchor_dev) : anchor_scalar;
        sm_stop = 0;
    }

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const std::size_t h_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank,
                                 tid, sm_ph);
        __syncthreads();

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += k_warps) {
            const int32_t cand_tok =
                pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float s =
                    pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
                if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                sm_scores[c] = s;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const float raw_temp =
                temp_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_f32(temp_dev)
                                    : temp_scalar;
            const float slot_scale =
                fminf(4.0f, fmaxf(0.05f, k_draft_temp_scale +
                                             static_cast<float>(slot) * k_slot_tau_slope));
            const float temperature = (raw_temp > 0.0f) ? (raw_temp * slot_scale) : 0.0f;
            const bool stochastic =
                (temperature > 0.0f) && (sparse_ids_out != nullptr) && (sparse_probs_out != nullptr);
            if (stochastic) {
                const int top_k_req =
                    top_k_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_i32(top_k_dev) : 0;
                const float top_p =
                    top_p_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_f32(top_p_dev)
                                         : 1.0f;
                const uint64_t seed =
                    seed_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_u64(seed_dev) : 0ULL;
                const float s_val = (lane < top_k) ? sm_scores[lane] : -INFINITY;
                const int32_t s_cid =
                    (lane < top_k) ? cand_ids[c_base + static_cast<std::size_t>(lane)] : INT_MAX;
                float u = 0.0f;
                if (lane == 0) {
                    uint64_t x = seed ^ (static_cast<uint64_t>(slot) * 0xD1B54A32D192ED03ULL);
                    x += 0x9E3779B97F4A7C15ULL;
                    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
                    x ^= (x >> 31);
                    u = static_cast<float>(static_cast<uint32_t>(x >> 40)) * (1.0f / 16777216.0f);
                }
                u = __shfl_sync(0xFFFFFFFFu, u, 0);

                const std::size_t slot_off =
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(k_max_top_k);
                float top_p0 = 0.0f;
                const int32_t chosen = seppia::kernels::head::detail::warp_sample_sparse_topk(
                    s_val, s_cid, top_k, temperature, top_k_req, top_p, u, lane,
                    sparse_ids_out + slot_off, sparse_probs_out + slot_off, &top_p0);
                if (lane == 0) {
                    if (draft_confidences_out != nullptr) {
                        draft_confidences_out[slot] =
                            (conf_threshold > 0.0f) ? ((top_p0 > conf_threshold) ? 1.0f : 0.0f)
                                                    : top_p0;
                    }
                    draft_tokens_out[slot] = chosen;
                    sm_pred_tok = chosen;
                    if (adaptive) {
                        bellman_step(0.90f * top_p0, slot, eff_step_cost, eff_min_cum, cum_surv,
                                     exp_toks, best_rate, best_k, sm_stop);
                    }
                }
            } else {
                const float val = (lane < top_k) ? sm_scores[lane] : -INFINITY;
                int best_idx = 0;
                float best_val = -INFINITY;
                (void)warp_argmax_scores(sm_scores, top_k, lane, val, best_val, best_idx);
                float max_prob = 0.0f;
                if (draft_confidences_out != nullptr || adaptive) {
                    const float inv_t =
                        (temperature > 0.0f) ? (1.0f / fmaxf(temperature, 1e-6f)) : 1.0f;
                    const float p = (lane < top_k) ? expf((val - best_val) * inv_t) : 0.0f;
                    const float sum_p = warp_reduce_sum(p);
                    if (lane == 0) {
                        max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                        if (draft_confidences_out != nullptr) {
                            draft_confidences_out[slot] =
                                (conf_threshold > 0.0f)
                                    ? ((max_prob > conf_threshold) ? 1.0f : 0.0f)
                                    : max_prob;
                        }
                    }
                }
                if (lane == 0) {
                    const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
                    draft_tokens_out[slot] = chosen;
                    sm_pred_tok = chosen;
                    if (adaptive) {
                        bellman_step(max_prob, slot, eff_step_cost, eff_min_cum, cum_surv, exp_toks,
                                     best_rate, best_k, sm_stop);
                    }
                }
            }
        }
        if (adaptive) {
            __syncthreads();
            if (sm_stop != 0) break;
        }
    }

    pdl_launch_dependents();
    if (tid == 0 && draft_count_out != nullptr) *draft_count_out = adaptive ? best_k : slots;
}

template <QuantFormat Fmt>
__global__ void __launch_bounds__(512, 1)
selector_walk_segs_kernel(const int32_t* __restrict__ cand_ids,
                          const float* __restrict__ unary_logits,
                          const __nv_bfloat16* __restrict__ h_sel,
                          const void* __restrict__ pred_data,
                          const void* __restrict__ pred_scales,
                          const void* __restrict__ succ_data,
                          const void* __restrict__ succ_scales, int32_t pred_vocab,
                          int32_t succ_vocab, BatchDeviceParams* __restrict__ params,
                          int draft_slots_per_req, int top_k, int rank, float post_softcap,
                          uint32_t zero_opaque) {
    constexpr int k_warps = 16;
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) sm_pred_tok = pdl_ldg_dep_i32(&params->in.anchor_tokens[bi]);

    int32_t* tok_out = params->out.draft_tokens + bi * k_max_block_size;
    float* conf_out = params->out.draft_confidences + bi * k_max_block_size;
    const float raw_temp = pdl_ldg_dep_f32(&params->in.temperatures[bi]);
    const bool use_gumbel = (params->in.has_gumbel[bi] != 0u) && (raw_temp > 0.0f);
    const unsigned long long seed = static_cast<unsigned long long>(params->in.rng_seeds[bi]);
    const unsigned long long counter0 = static_cast<unsigned long long>(params->in.rng_counters[bi]);
    const int eff_k = top_k;

    for (int s = 0; s < draft_slots_per_req; ++s) {
        const float slot_scale =
            use_gumbel ? 1.0f
                       : fminf(4.0f, fmaxf(0.05f, k_draft_temp_scale +
                                                      static_cast<float>(s) * k_slot_tau_slope));
        const float slot_temp = (raw_temp > 0.0f) ? (raw_temp * slot_scale) : 0.0f;
        const float inv_t = (slot_temp > 0.0f) ? (1.0f / fmaxf(slot_temp, 1e-6f)) : 1.0f;
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const int global_row = bi * draft_slots_per_req + s;
        const std::size_t h_off =
            static_cast<std::size_t>(global_row) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank,
                                 tid, sm_ph);
        __syncthreads();

        const std::size_t c_base =
            static_cast<std::size_t>(global_row) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += k_warps) {
            const int32_t cand_tok =
                pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float sc =
                    pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
                if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                sm_scores[c] = sc;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const bool active_c = (lane < eff_k);
            const float val = active_c ? sm_scores[lane] : -INFINITY;
            const int32_t my_tok = active_c ? cand_ids[c_base + static_cast<std::size_t>(lane)] : 0;
            int best_idx = 0;
            float best_val = -INFINITY;
            const bool any_nan = warp_argmax_scores(sm_scores, eff_k, lane, val, best_val, best_idx);
            const float p = active_c ? expf((val - best_val) * inv_t) : 0.0f;
            const float sum_p = warp_reduce_sum(p);
            int chosen_idx = best_idx;
            if (use_gumbel && !any_nan) {
                const float g =
                    active_c ? seppia::kernels::head::detail::gumbel(
                                   seed, counter0 + static_cast<unsigned long long>(s), 0u,
                                   static_cast<uint32_t>(my_tok))
                             : -INFINITY;
                float g_val = active_c ? __fadd_rn(val * inv_t, g) : -INFINITY;
                int g_idx = lane;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, g_val, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, g_idx, off);
                    if (ov > g_val || (ov == g_val && oi < g_idx)) {
                        g_val = ov;
                        g_idx = oi;
                    }
                }
                chosen_idx = g_idx;
            }
            if (lane == 0) {
                const float max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(chosen_idx)];
                tok_out[s] = chosen;
                conf_out[s] = max_prob;
                sm_pred_tok = chosen;
            }
        }
    }

    pdl_launch_dependents();
    if (tid == 0) params->out.draft_counts[bi] = draft_slots_per_req;
}

}  // namespace

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, int slots, int top_k, int rank, float post_softcap,
                   int32_t* draft_tokens_out, int32_t* draft_count_out,
                   float* draft_confidences_out, float conf_threshold, Stream stream,
                   const int32_t* top_k_dev, const float* top_p_dev, const uint64_t* seed_dev,
                   int32_t* sparse_ids_out, float* sparse_probs_out, float step_cost_ratio,
                   float c0_ratio, const spec::TreeCut* tree_cut_dev) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(
        pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
            constexpr QuantFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
            CUDA_CHECK(pdl_launch(selector_walk_kernel<k_fmt>, dim3(1), dim3(512), 0, stream, pdl,
                                  cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                                  succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                                  anchor_dev, anchor_token, temperature_dev, temperature, slots,
                                  top_k, rank, post_softcap, draft_tokens_out, draft_count_out,
                                  draft_confidences_out, conf_threshold, top_k_dev, top_p_dev,
                                  seed_dev, sparse_ids_out, sparse_probs_out, step_cost_ratio,
                                  c0_ratio, tree_cut_dev, 0u));
        });
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   BatchDeviceParams* params_dev, int num_slots, int draft_slots_per_req, int top_k,
                   int rank, float post_softcap, Stream stream) {
    if (num_slots <= 0 || draft_slots_per_req <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(num_slots <= k_max_batch_draft_slots && draft_slots_per_req <= k_max_block_size &&
                     top_k >= 1 && top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(
        pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
            constexpr QuantFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
            CUDA_CHECK(pdl_launch(selector_walk_segs_kernel<k_fmt>,
                                  dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream, pdl,
                                  cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                                  succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                                  params_dev, draft_slots_per_req, top_k, rank, post_softcap, 0u));
        });
}

}  // namespace seppia::spec::dflash2::kernels
