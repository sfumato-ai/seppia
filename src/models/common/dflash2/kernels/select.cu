#include "models/common/dflash2.h"
#include "models/common/dflash2/kernels/device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/head/head_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace seppia::dflash2::kernels {
namespace {

using detail::load_dep_u4;
using seppia::kernels::i8_sm_word_to_i8x4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::warp_reduce_sum;

enum class CodebookFmt : uint8_t { bf16, int8, int4 };

template <CodebookFmt Fmt>
__device__ __forceinline__ float read_codebook(const void* data, const void* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Fmt == CodebookFmt::int4) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const uint16_t*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 3) +
            static_cast<std::size_t>(col >> 3);
        const int q = static_cast<int>((qw[word_idx] >> ((col & 7) * 4)) & 0x0Fu) - 8;
        const std::size_t g_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 7) +
            static_cast<std::size_t>(col >> 7);
        return static_cast<float>(q) * __half2float(__ushort_as_half(sc[g_idx]));
    } else if constexpr (Fmt == CodebookFmt::int8) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const float*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * sc[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

__device__ __forceinline__ void bellman_step(float step_prob, int slot, float step_cost_ratio,
                                             float& cum_surv, float& exp_toks, float& best_rate,
                                             int& best_k, int& sm_stop) {
    cum_surv *= step_prob;
    exp_toks += cum_surv;
    const int k = slot + 1;
    const float rate = exp_toks / (1.0f + static_cast<float>(k - 1) * step_cost_ratio);
    if (rate > best_rate) {
        best_rate = rate;
        best_k = k;
    }
    if (cum_surv <= best_rate * step_cost_ratio) sm_stop = 1;
}

template <CodebookFmt Fmt>
__device__ __forceinline__ void load_pred_h_to_smem(const void* __restrict__ pred_data,
                                                    const void* __restrict__ pred_scales,
                                                    const __nv_bfloat16* __restrict__ h_sel,
                                                    int32_t pred_tok, int32_t pred_vocab,
                                                    std::size_t h_off, int rank, int tid,
                                                    float* __restrict__ sm_ph) {
    if (pred_tok < 0 || pred_tok >= pred_vocab) {
        for (int r = tid; r < rank; r += 512) sm_ph[r] = 0.0f;
        return;
    }
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ps =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(pred_scales) + pred_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(prow + (r >> 2)));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l0) * ps * hf[0],
                    seppia::kernels::bf16_hi_to_f32(l0) * ps * hf[1],
                    seppia::kernels::bf16_lo_to_f32(h0) * ps * hf[2],
                    seppia::kernels::bf16_hi_to_f32(h0) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l1) * ps * hf[4],
                    seppia::kernels::bf16_hi_to_f32(l1) * ps * hf[5],
                    seppia::kernels::bf16_lo_to_f32(h1) * ps * hf[6],
                    seppia::kernels::bf16_hi_to_f32(h1) * ps * hf[7]);
            }
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* prow = static_cast<const __nv_bfloat16*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                float pf[8], hf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(prow + r), pf);
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) =
                    make_float4(pf[0] * hf[0], pf[1] * hf[1], pf[2] * hf[2], pf[3] * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) =
                    make_float4(pf[4] * hf[4], pf[5] * hf[5], pf[6] * hf[6], pf[7] * hf[7]);
            }
        } else {
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* psc = static_cast<const uint16_t*>(pred_scales) +
                              static_cast<std::size_t>(pred_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(prow + (r >> 3));
                const float ps = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(psc + (r >> 7))));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    static_cast<float>(static_cast<int>(w & 0xFu) - 8) * ps * hf[0],
                    static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * ps * hf[1],
                    static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * ps * hf[2],
                    static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * ps * hf[4],
                    static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * ps * hf[5],
                    static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * ps * hf[6],
                    static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * ps * hf[7]);
            }
        }
    } else {
        for (int r = tid; r < rank; r += 512) {
            const float pv = read_codebook<Fmt>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv = __bfloat162float(pdl_ldg_dep_bf16(h_sel + h_off + static_cast<std::size_t>(r)));
            sm_ph[r] = pv * hv;
        }
    }
}

template <CodebookFmt Fmt>
__device__ __forceinline__ float dot_succ_warp(const void* __restrict__ succ_data,
                                               const void* __restrict__ succ_scales,
                                               const float* __restrict__ sm_ph, int32_t cand_tok,
                                               int32_t succ_vocab, int rank, int lane) {
    if (cand_tok < 0 || cand_tok >= succ_vocab) return 0.0f;
    float acc = 0.0f;
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ss =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(succ_scales) + cand_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(srow + (r >> 2)));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                acc = fmaf(ph0.x, seppia::kernels::bf16_lo_to_f32(l0), acc);
                acc = fmaf(ph0.y, seppia::kernels::bf16_hi_to_f32(l0), acc);
                acc = fmaf(ph0.z, seppia::kernels::bf16_lo_to_f32(h0), acc);
                acc = fmaf(ph0.w, seppia::kernels::bf16_hi_to_f32(h0), acc);
                acc = fmaf(ph1.x, seppia::kernels::bf16_lo_to_f32(l1), acc);
                acc = fmaf(ph1.y, seppia::kernels::bf16_hi_to_f32(l1), acc);
                acc = fmaf(ph1.z, seppia::kernels::bf16_lo_to_f32(h1), acc);
                acc = fmaf(ph1.w, seppia::kernels::bf16_hi_to_f32(h1), acc);
            }
            acc *= ss;
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* srow = static_cast<const __nv_bfloat16*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            for (int r = lane * 8; r < rank; r += 256) {
                float sf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(srow + r), sf);
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                acc = fmaf(ph0.x, sf[0], acc);
                acc = fmaf(ph0.y, sf[1], acc);
                acc = fmaf(ph0.z, sf[2], acc);
                acc = fmaf(ph0.w, sf[3], acc);
                acc = fmaf(ph1.x, sf[4], acc);
                acc = fmaf(ph1.y, sf[5], acc);
                acc = fmaf(ph1.z, sf[6], acc);
                acc = fmaf(ph1.w, sf[7], acc);
            }
        } else {
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* ssc = static_cast<const uint16_t*>(succ_scales) +
                              static_cast<std::size_t>(cand_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(srow + (r >> 3));
                const float ss = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(ssc + (r >> 7))));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                float gacc = ph0.x * static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                gacc = fmaf(ph0.y, static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.z, static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.w, static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.x, static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.y, static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.z, static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.w, static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8), gacc);
                acc = fmaf(gacc, ss, acc);
            }
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            acc = fmaf(sm_ph[r], read_codebook<Fmt>(succ_data, succ_scales, cand_tok, r, rank), acc);
        }
    }
    return warp_reduce_sum(acc);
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

template <CodebookFmt Fmt>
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
                     float step_cost_ratio, float c0_ratio, uint32_t zero_opaque) {
    constexpr int k_warps = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;
    __shared__ int sm_stop;

    float cum_surv = 1.0f;
    float exp_toks = 1.0f;
    const bool adaptive = (step_cost_ratio > 0.0f);
    int best_k = (adaptive && c0_ratio > 0.0f) ? 0 : slots;
    float best_rate = (adaptive && c0_ratio > 0.0f) ? (1.0f / c0_ratio) : 0.0f;
    pdl_wait_fenced(zero_opaque);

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
            const int32_t cand_tok = pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float s = pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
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
                        bellman_step(0.90f * top_p0, slot, step_cost_ratio, cum_surv, exp_toks,
                                     best_rate, best_k, sm_stop);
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
                        bellman_step(max_prob, slot, step_cost_ratio, cum_surv, exp_toks, best_rate,
                                     best_k, sm_stop);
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

template <int k_nodes>
__device__ __forceinline__ void pack_dfs_tree_spec(
    int n_nodes, const int32_t (&sm_raw_tok)[k_nodes], const int8_t (&sm_raw_par)[k_nodes],
    const int8_t (&sm_raw_dep)[k_nodes], int8_t (&sm_ch)[k_nodes][k_nodes],
    int8_t (&sm_ch_cnt)[k_nodes], int8_t (&sm_stk)[k_nodes], int8_t (&sm_raw_to_dfs)[k_nodes],
    int8_t (&sm_dfs_to_raw)[k_nodes], int8_t (&sm_anc)[k_nodes][k_nodes],
    int8_t (&sm_node_slot)[k_nodes], int8_t (&sm_last_child_dfs)[k_nodes],
    seppia::kernels::TreeSpec& ts, int32_t* draft_tokens_out) {
#pragma unroll
    for (int i = 0; i < k_nodes; ++i) {
        sm_ch_cnt[i] = 0;
        ts.parent[i] = -1;
        ts.depth[i] = 0;
        ts.load_slot[i] = -1;
        ts.save_slot[i] = -1;
        ts.attn_mask[i] = 0u;
        ts.child_mask[i] = 0u;
        ts.tokens[i] = 0;
        ts.gdn_anc[i][0] = -3;
        ts.gdn_anc[i][1] = -2;
        ts.gdn_anc[i][2] = -1;
        ts.ple_anc[i][0] = -9;
        ts.ple_anc[i][1] = -6;
        ts.ple_anc[i][2] = -3;
    }
    for (int r = 1; r < n_nodes; ++r) {
        const int p = static_cast<int>(sm_raw_par[r]);
        const int cnt = static_cast<int>(sm_ch_cnt[p]);
        sm_ch[p][cnt] = static_cast<int8_t>(r);
        sm_ch_cnt[p] = static_cast<int8_t>(cnt + 1);
    }

    int top = 0;
    int n_dfs = 0;
    sm_stk[top++] = 0;
    while (top > 0) {
        const int r = static_cast<int>(sm_stk[--top]);
        sm_raw_to_dfs[r] = static_cast<int8_t>(n_dfs);
        sm_dfs_to_raw[n_dfs] = static_cast<int8_t>(r);
        ++n_dfs;
        for (int i = static_cast<int>(sm_ch_cnt[r]) - 1; i >= 0; --i) {
            sm_stk[top++] = sm_ch[r][i];
        }
    }

    ts.num_nodes = n_nodes;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        ts.tokens[b] = sm_raw_tok[r];
        if (b > 0 && draft_tokens_out != nullptr) draft_tokens_out[b - 1] = sm_raw_tok[r];
        const int par =
            (b == 0) ? -1 : static_cast<int>(sm_raw_to_dfs[static_cast<int>(sm_raw_par[r])]);
        const int dep = static_cast<int>(sm_raw_dep[r]);
        ts.parent[b] = static_cast<int8_t>(par);
        ts.depth[b] = static_cast<int8_t>(dep);
        if (b > 0) {
            ts.child_mask[par] |= static_cast<uint8_t>(1u << b);
            ts.attn_mask[b] = static_cast<uint8_t>(ts.attn_mask[par] | (1u << b));
            for (int k = 0; k < dep; ++k) sm_anc[b][k] = sm_anc[par][k];
            sm_anc[b][dep] = static_cast<int8_t>(b);
        } else {
            ts.attn_mask[0] = 1u;
            sm_anc[0][0] = 0;
        }
        ts.gdn_anc[b][0] = (dep >= 3) ? sm_anc[b][dep - 3] : static_cast<int8_t>(dep - 3);
        ts.gdn_anc[b][1] = (dep >= 2) ? sm_anc[b][dep - 2] : static_cast<int8_t>(dep - 2);
        ts.gdn_anc[b][2] = (dep >= 1) ? sm_anc[b][dep - 1] : static_cast<int8_t>(dep - 1);
        ts.ple_anc[b][0] = static_cast<int8_t>(dep - 9);
        ts.ple_anc[b][1] = (dep >= 6) ? sm_anc[b][dep - 6] : static_cast<int8_t>(dep - 6);
        ts.ple_anc[b][2] = (dep >= 3) ? sm_anc[b][dep - 3] : static_cast<int8_t>(dep - 3);
    }

    for (int b = 0; b < n_nodes; ++b) {
        sm_node_slot[b] = -1;
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        const int cnt = static_cast<int>(sm_ch_cnt[r]);
        sm_last_child_dfs[b] =
            (cnt > 0) ? sm_raw_to_dfs[static_cast<int>(sm_ch[r][cnt - 1])] : int8_t{-1};
    }
    int sp = 0;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        const int par = static_cast<int>(ts.parent[b]);
        if (b == 0 || par == b - 1) {
            ts.load_slot[b] = -1;
        } else {
            ts.load_slot[b] = sm_node_slot[par];
            if (b == static_cast<int>(sm_last_child_dfs[par])) --sp;
        }
        if (static_cast<int>(sm_ch_cnt[r]) >= 2) {
            ts.save_slot[b] = static_cast<int8_t>(sp);
            sm_node_slot[b] = static_cast<int8_t>(sp);
            ++sp;
        } else {
            ts.save_slot[b] = -1;
        }
    }
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_tree_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
                     DeviceParams* __restrict__ params, int top_k, int rank, float post_softcap,
                     uint32_t zero_opaque) {
    constexpr int k_nodes = seppia::kernels::k_max_tree_nodes;
    constexpr int k_evict_nodes = 5;
    constexpr int k_slots = k_nodes - 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ float sm_cand_prob[k_nodes][k_max_top_k];
    __shared__ float sm_cand_true_prob[k_nodes][k_max_top_k];
    __shared__ uint8_t sm_cand_used[k_nodes][k_max_top_k];
    __shared__ int32_t sm_raw_tok[k_nodes];
    __shared__ float sm_raw_prob[k_nodes];
    __shared__ float sm_true_prob[k_nodes];
    __shared__ int8_t sm_raw_par[k_nodes];
    __shared__ int8_t sm_raw_dep[k_nodes];
    __shared__ int8_t sm_raw_nch[k_nodes];
    __shared__ int8_t sm_raw_on_suf[k_nodes];
    __shared__ int8_t sm_suf_slot[k_nodes];
    __shared__ int8_t sm_suf_inj[k_nodes];
    __shared__ float sm_wbest_p[8];
    __shared__ int sm_wbest_i[8];
    __shared__ int sm_expand_u;
    __shared__ int8_t sm_ch[k_nodes][k_nodes];
    __shared__ int8_t sm_ch_cnt[k_nodes];
    __shared__ int8_t sm_stk[k_nodes];
    __shared__ int8_t sm_raw_to_dfs[k_nodes];
    __shared__ int8_t sm_dfs_to_raw[k_nodes];
    __shared__ int8_t sm_anc[k_nodes][k_nodes];
    __shared__ int8_t sm_node_slot[k_nodes];
    __shared__ int8_t sm_last_child_dfs[k_nodes];

    pdl_wait_fenced(zero_opaque);
    const float raw_temp = pdl_ldg_dep_f32(&params->temperature);
    const float tree_temp = pdl_ldg_dep_f32(&params->tree_temp);
    const float depth_decay = pdl_ldg_dep_f32(&params->tree_depth_decay);
    const int max_width = min(top_k, max(1, static_cast<int>(pdl_ldg_dep_i32(&params->tree_max_width))));
    const int suf_ml = pdl_ldg_dep_i32(&params->suffix_hint.match_len);
    const int suf_cnt = pdl_ldg_dep_i32(&params->suffix_hint.count);

    if (tree_temp <= 0.0f || max_width <= 1) {
        if (tid == 0) {
            const int32_t anchor = params->block_ids[0];
            sm_raw_tok[0] = anchor;
            seppia::kernels::TreeSpec& ts = params->tree_spec;
            seppia::kernels::TreeSpec& ts5 = params->tree_spec_5;
            ts.num_nodes = k_nodes;
            ts5.num_nodes = k_evict_nodes;
            ts.tokens[0] = anchor;
            ts5.tokens[0] = anchor;
#pragma unroll
            for (int b = 0; b < k_nodes; ++b) {
                ts.parent[b] = static_cast<int8_t>(b - 1);
                ts.depth[b] = static_cast<int8_t>(b);
                ts.load_slot[b] = -1;
                ts.save_slot[b] = -1;
                ts.gdn_anc[b][0] = static_cast<int8_t>(b - 3);
                ts.gdn_anc[b][1] = static_cast<int8_t>(b - 2);
                ts.gdn_anc[b][2] = static_cast<int8_t>(b - 1);
                ts.ple_anc[b][0] = static_cast<int8_t>(b - 9);
                ts.ple_anc[b][1] = static_cast<int8_t>(b - 6);
                ts.ple_anc[b][2] = static_cast<int8_t>(b - 3);
                ts.attn_mask[b] = static_cast<uint8_t>((1u << (b + 1)) - 1u);
                ts.child_mask[b] = (b + 1 < k_nodes) ? static_cast<uint8_t>(1u << (b + 1)) : uint8_t{0};

                ts5.parent[b] = (b < k_evict_nodes) ? static_cast<int8_t>(b - 1) : int8_t{-1};
                ts5.depth[b] = (b < k_evict_nodes) ? static_cast<int8_t>(b) : int8_t{0};
                ts5.load_slot[b] = -1;
                ts5.save_slot[b] = -1;
                ts5.gdn_anc[b][0] = static_cast<int8_t>(b - 3);
                ts5.gdn_anc[b][1] = static_cast<int8_t>(b - 2);
                ts5.gdn_anc[b][2] = static_cast<int8_t>(b - 1);
                ts5.ple_anc[b][0] = static_cast<int8_t>(b - 9);
                ts5.ple_anc[b][1] = static_cast<int8_t>(b - 6);
                ts5.ple_anc[b][2] = static_cast<int8_t>(b - 3);
                ts5.attn_mask[b] =
                    (b < k_evict_nodes) ? static_cast<uint8_t>((1u << (b + 1)) - 1u) : uint8_t{0};
                ts5.child_mask[b] =
                    (b + 1 < k_evict_nodes) ? static_cast<uint8_t>(1u << (b + 1)) : uint8_t{0};
            }
            params->tree_meta.exp_tokens_5 = static_cast<float>(k_evict_nodes);
            params->tree_meta.exp_tokens_8 = static_cast<float>(k_nodes);
            params->tree_meta.depth7_prob = 0.0f;
            params->tree_meta.spine_len = 0;
            params->draft_count = k_slots;
        }
        __syncthreads();
        for (int s = 0; s < k_slots; ++s) {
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
                                                     pdl_ldg_dep_i32(cand_ids + c_idx), succ_vocab,
                                                     rank, lane);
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
                    cand_ids[static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) + best_c];
                sm_raw_tok[s + 1] = chosen;
                params->tree_spec.tokens[s + 1] = chosen;
                if (s + 1 < k_evict_nodes) params->tree_spec_5.tokens[s + 1] = chosen;
                params->draft_tokens[s] = chosen;
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        sm_raw_tok[0] = params->block_ids[0];
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_raw_on_suf[0] = (suf_ml >= 6 && suf_cnt > 0) ? 1 : 0;
        sm_expand_u = 0;
#pragma unroll
        for (int i = 0; i < k_nodes; ++i) {
            sm_suf_slot[i] = -1;
            sm_suf_inj[i] = 0;
        }
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float eff_raw_temp = (raw_temp > 0.0f) ? (raw_temp * k_draft_temp_scale) : 0.0f;
    const float inv_t_raw = (eff_raw_temp > 0.0f) ? (1.0f / fmaxf(eff_raw_temp, 1e-6f)) : 1.0f;

    for (int step = 0; step < k_slots; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                     rank, tid, sm_ph);
            __syncthreads();

            for (int c = warp; c < top_k; c += 16) {
                const std::size_t c_idx =
                    static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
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

            const bool on_suf = (sm_raw_on_suf[u] != 0) && (suf_ml >= 6) && (s < suf_cnt);
            if (on_suf && tid == 0) {
                const int32_t st = params->suffix_hint.tokens[s];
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
                if (on_suf && sm_suf_inj[u] != 0 && tid == static_cast<int>(sm_suf_slot[u])) {
                    const float p_cond =
                        (u == 0) ? fminf(0.50f, 0.08f * static_cast<float>(suf_ml - 4)) : 0.80f;
                    prob = sm_raw_prob[u] * p_cond;
                    true_prob = sm_true_prob[u] * p_cond;
                }
                sm_cand_prob[u][tid] = prob;
                sm_cand_true_prob[u][tid] = true_prob;
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        if (tid < 256) {
            const int ui = tid >> 5;
            const int k = tid & 31;
            float p = (ui <= step && sm_raw_dep[ui] < k_slots && sm_raw_nch[ui] < max_width &&
                       sm_cand_used[ui][k] == 0)
                          ? sm_cand_prob[ui][k]
                          : -1.0f;
            int idx = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (op > p || (op == p && oi < idx)) {
                    p = op;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sm_wbest_p[warp] = p;
                sm_wbest_i[warp] = idx;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            const int best_u = best_idx >> 5;
            const int best_c = best_idx & 31;
            const int v = step + 1;
            const int s_par = static_cast<int>(sm_raw_dep[best_u]);
            sm_cand_used[best_u][best_c] = 1;
            sm_raw_nch[best_u]++;
            const bool picked_suf =
                (sm_raw_on_suf[best_u] != 0) && (best_c == static_cast<int>(sm_suf_slot[best_u]));
            sm_raw_tok[v] = (picked_suf && sm_suf_inj[best_u] != 0)
                                ? params->suffix_hint.tokens[s_par]
                                : cand_ids[static_cast<std::size_t>(s_par) *
                                               static_cast<std::size_t>(top_k) +
                                           static_cast<std::size_t>(best_c)];
            sm_raw_par[v] = static_cast<int8_t>(best_u);
            sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
            sm_raw_nch[v] = 0;
            sm_raw_prob[v] = best_p;
            sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
            sm_raw_on_suf[v] = picked_suf ? 1 : 0;
            sm_expand_u = (sm_raw_dep[v] < k_slots && step < k_slots - 1) ? v : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        pack_dfs_tree_spec<k_nodes>(k_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch, sm_ch_cnt,
                                    sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc, sm_node_slot,
                                    sm_last_child_dfs, params->tree_spec, params->draft_tokens);
        pack_dfs_tree_spec<k_nodes>(k_evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch,
                                    sm_ch_cnt, sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc,
                                    sm_node_slot, sm_last_child_dfs, params->tree_spec_5, nullptr);

        float e5 = 1.0f;
#pragma unroll
        for (int r = 1; r < k_evict_nodes; ++r) e5 += sm_true_prob[r];
        float e8 = e5;
#pragma unroll
        for (int r = k_evict_nodes; r < k_nodes; ++r) e8 += sm_true_prob[r];

        constexpr int k_min_cascade_depth = 5;
        int best_leaf = -1;
        int best_depth = 0;
        float best_leaf_prob = 0.0f;
        for (int r = 1; r < k_nodes; ++r) {
            const int dep = static_cast<int>(sm_raw_dep[r]);
            if (dep < k_min_cascade_depth) continue;
            const float p = sm_true_prob[r];
            const bool better_high = (p >= 0.35f && best_leaf_prob < 0.35f);
            const bool both_high = (p >= 0.35f && best_leaf_prob >= 0.35f);
            const bool deeper = (dep > best_depth);
            if (best_leaf < 0 || better_high ||
                (both_high && (deeper || (dep == best_depth && p > best_leaf_prob))) ||
                (!both_high && best_leaf_prob < 0.35f &&
                 (deeper || (dep == best_depth && p > best_leaf_prob)))) {
                best_leaf = r;
                best_depth = dep;
                best_leaf_prob = p;
            }
        }
        params->tree_meta.exp_tokens_5 = e5;
        params->tree_meta.exp_tokens_8 = e8;
        params->tree_meta.depth7_prob = best_leaf_prob;
        if (best_leaf >= 0) {
            params->tree_meta.spine_len = best_depth + 1;
            float spine_e = 0.0f;
            int cur = best_leaf;
            for (int d = best_depth; d >= 0; --d) {
                params->tree_meta.spine_tokens[d] = sm_raw_tok[cur];
                spine_e += sm_true_prob[cur];
                cur = static_cast<int>(sm_raw_par[cur]);
            }
            params->tree_meta.exp_spine = spine_e;
        } else {
            params->tree_meta.spine_len = 0;
            params->tree_meta.exp_spine = 0.0f;
        }
        params->draft_count = k_slots;
    }
    pdl_launch_dependents();
}

template <CodebookFmt Fmt>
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
        const std::size_t h_off = static_cast<std::size_t>(global_row) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank,
                                 tid, sm_ph);
        __syncthreads();

        const std::size_t c_base =
            static_cast<std::size_t>(global_row) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += k_warps) {
            const int32_t cand_tok = pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float sc = pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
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

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_tree_slots_kernel(const int32_t* __restrict__ cand_ids,
                           const float* __restrict__ unary_logits,
                           const __nv_bfloat16* __restrict__ h_sel,
                           const void* __restrict__ pred_data,
                           const void* __restrict__ pred_scales,
                           const void* __restrict__ succ_data,
                           const void* __restrict__ succ_scales, int32_t pred_vocab,
                           int32_t succ_vocab, BatchDeviceParams* __restrict__ params,
                           int draft_slots_per_req, int top_k, int rank, float post_softcap,
                           uint32_t zero_opaque) {
    constexpr int k_nodes = seppia::kernels::k_max_tree_nodes;
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_slots = draft_slots_per_req;
    const int num_nodes = k_slots + 1;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ float sm_cand_prob[k_nodes][k_max_top_k];
    __shared__ float sm_cand_true_prob[k_nodes][k_max_top_k];
    __shared__ uint8_t sm_cand_used[k_nodes][k_max_top_k];
    __shared__ int32_t sm_raw_tok[k_nodes];
    __shared__ float sm_raw_prob[k_nodes];
    __shared__ float sm_true_prob[k_nodes];
    __shared__ int8_t sm_raw_par[k_nodes];
    __shared__ int8_t sm_raw_dep[k_nodes];
    __shared__ int8_t sm_raw_nch[k_nodes];
    __shared__ float sm_wbest_p[8];
    __shared__ int sm_wbest_i[8];
    __shared__ int sm_expand_u;
    __shared__ int8_t sm_ch[k_nodes][k_nodes];
    __shared__ int8_t sm_ch_cnt[k_nodes];
    __shared__ int8_t sm_stk[k_nodes];
    __shared__ int8_t sm_raw_to_dfs[k_nodes];
    __shared__ int8_t sm_dfs_to_raw[k_nodes];
    __shared__ int8_t sm_anc[k_nodes][k_nodes];
    __shared__ int8_t sm_node_slot[k_nodes];
    __shared__ int8_t sm_last_child_dfs[k_nodes];

    pdl_wait_fenced(zero_opaque);
    const float raw_temp = pdl_ldg_dep_f32(&params->in.temperatures[bi]);
    const float tree_temp = (raw_temp <= 0.0f) ? 1.25f : 1.60f;
    constexpr float k_depth_decay = 0.95f;
    const int max_width = min(top_k, 4);

    if (tid == 0) {
        sm_raw_tok[0] = pdl_ldg_dep_i32(&params->in.anchor_tokens[bi]);
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_expand_u = 0;
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float eff_raw_temp = (raw_temp > 0.0f) ? (raw_temp * k_draft_temp_scale) : 0.0f;
    const float inv_t_raw = (eff_raw_temp > 0.0f) ? (1.0f / fmaxf(eff_raw_temp, 1e-6f)) : 1.0f;
    const std::size_t slot_c_base =
        static_cast<std::size_t>(bi * k_slots) * static_cast<std::size_t>(top_k);
    const std::size_t slot_h_base =
        static_cast<std::size_t>(bi * k_slots) * static_cast<std::size_t>(rank);

    for (int step = 0; step < k_slots; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off = slot_h_base + static_cast<std::size_t>(s) *
                                                        static_cast<std::size_t>(rank);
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
                sm_cand_prob[u][tid] =
                    e * ((sm_raw_prob[u] * k_depth_decay) / fmaxf(sum_e, 1e-30f));
                sm_cand_true_prob[u][tid] = sm_true_prob[u] * (e_raw / fmaxf(sum_e_raw, 1e-30f));
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        if (tid < 256) {
            const int ui = tid >> 5;
            const int k = tid & 31;
            float p = (ui <= step && sm_raw_dep[ui] < k_slots && sm_raw_nch[ui] < max_width &&
                       sm_cand_used[ui][k] == 0)
                          ? sm_cand_prob[ui][k]
                          : -1.0f;
            int idx = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (op > p || (op == p && oi < idx)) {
                    p = op;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sm_wbest_p[warp] = p;
                sm_wbest_i[warp] = idx;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            const int best_u = best_idx >> 5;
            const int best_c = best_idx & 31;
            const int v = step + 1;
            const int s_par = static_cast<int>(sm_raw_dep[best_u]);
            sm_cand_used[best_u][best_c] = 1;
            sm_raw_nch[best_u]++;
            sm_raw_tok[v] = cand_ids[slot_c_base +
                                     static_cast<std::size_t>(s_par) *
                                         static_cast<std::size_t>(top_k) +
                                     static_cast<std::size_t>(best_c)];
            sm_raw_par[v] = static_cast<int8_t>(best_u);
            sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
            sm_raw_nch[v] = 0;
            sm_raw_prob[v] = best_p;
            sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
            sm_expand_u = (sm_raw_dep[v] < k_slots && step < k_slots - 1) ? v : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t* tok_out = params->out.draft_tokens + bi * k_max_block_size;
        float* conf_out = params->out.draft_confidences + bi * k_max_block_size;
        pack_dfs_tree_spec<k_nodes>(num_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch, sm_ch_cnt,
                                    sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc, sm_node_slot,
                                    sm_last_child_dfs, params->out.slot_trees[bi], tok_out);
        for (int s = 0; s < k_slots; ++s) {
            conf_out[s] = sm_true_prob[static_cast<int>(sm_dfs_to_raw[s + 1])];
        }
        params->out.draft_counts[bi] = k_slots;
    }
    pdl_launch_dependents();
}

template <class Fn>
void dispatch_codebook_fmt(const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                           int rank, Fn&& launch) {
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector: int4 codebooks require group-128 scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int4>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector: int8 codebooks require scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int8>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        launch(std::integral_constant<CodebookFmt, CodebookFmt::bf16>{}, nullptr, nullptr);
    } else {
        throw std::invalid_argument("dflash2::selector: unsupported codebook format");
    }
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
                   float c0_ratio) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_walk_kernel<k_fmt>, dim3(1), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k,
                              rank, post_softcap, draft_tokens_out, draft_count_out,
                              draft_confidences_out, conf_threshold, top_k_dev, top_p_dev, seed_dev,
                              sparse_ids_out, sparse_probs_out, step_cost_ratio, c0_ratio, 0u));
    });
}

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int slots, int top_k, int rank, float post_softcap,
                   Stream stream) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree: null pointer");
    SEPPIA_CHECK(slots >= seppia::kernels::k_max_tree_nodes - 1 && top_k >= 1 &&
                     top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_tree_kernel<k_fmt>, dim3(1), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, top_k, rank, post_softcap, 0u));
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
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_walk_segs_kernel<k_fmt>,
                              dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, draft_slots_per_req, top_k, rank, post_softcap, 0u));
    });
}

void selector_tree_slots(const int32_t* cand_ids, const float* unary_logits,
                         const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                         const weights::Dense& succ_codebook, BatchDeviceParams* params_dev,
                         int num_slots, int draft_slots_per_req, int top_k, int rank,
                         float post_softcap, Stream stream) {
    if (num_slots <= 0 || draft_slots_per_req <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree_slots: null pointer");
    SEPPIA_CHECK(num_slots <= seppia::kernels::k_max_batch_tree_slots &&
                     draft_slots_per_req < seppia::kernels::k_max_tree_nodes && top_k >= 1 &&
                     top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree_slots: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_tree_slots_kernel<k_fmt>,
                              dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, draft_slots_per_req, top_k, rank, post_softcap, 0u));
    });
}


}  // namespace seppia::dflash2::kernels
