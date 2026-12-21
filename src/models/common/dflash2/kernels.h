#pragma once

#include "kernels/head/topk_lm_head.h"
#include "models/common/dflash2_config.h"
#include "seppia/gpu_facts.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace seppia::dflash2 {

struct DeviceParams;
struct BatchCommitRings;
struct BatchDeviceParams;

namespace kernels {

using seppia::kernels::head::prewarm_topk_attributes;
using seppia::kernels::head::q6k_lm_head_topk;
using seppia::kernels::head::supports_q6k_lm_head_topk;
using seppia::kernels::head::topk_candidates;
using seppia::kernels::head::topk_merge;

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                Stream stream, int32_t top_k = 0, float top_p = 1.0f, uint64_t seed = 0ULL,
                float tree_temp = 0.0f, float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                SuffixHint suffix_hint = {}, int64_t rope_pos_offset = 0, int32_t vocab_size = 0);

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream);

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        Stream stream, int32_t top_k = 0, float top_p = 1.0f,
                        uint64_t seed = 0ULL, float tree_temp = 0.0f,
                        float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                        SuffixHint suffix_hint = {}, int64_t rope_pos_offset = 0,
                        int32_t vocab_size = 0);

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept;

bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept;

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream);

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream);

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream);

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, const gpu::Facts& facts, const gpu::Paths& paths,
                           Stream stream);

bool supports_compact_q4_head(const weights::Dense& w) noexcept;

bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream);

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream);

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int block_size, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_lens_dev,
                         int64_t prefix_len, Stream stream, int num_slots = 1,
                         const int64_t* rope_offset_dev = nullptr, bool apply_rope = true);

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream, bool apply_rope = true);

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              const BatchCommitRings& rings, int total_rows, int kv_heads,
                              int head_dim, float rms_norm_eps, float rope_theta, int ring_slots,
                              Stream stream, bool apply_rope = true);

void fused_kv_norm_rope_store_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                  const BatchCommitRings* rings_dev, int total_rows, int kv_heads,
                                  int head_dim, float rms_norm_eps, float rope_theta,
                                  int ring_slots, Stream stream, bool apply_rope = true);

void gather_pred_rows_bf16(const __nv_bfloat16* h, __nv_bfloat16* out, int num_slots,
                           int block_size, int hidden, bool shift_label, Stream stream);

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream);

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream);

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim, int num_slots = 1) noexcept;

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream,
                     float* split_scratch = nullptr, std::size_t split_scratch_bytes = 0);

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* const* k_rings_dev,
                     const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out, int num_slots,
                     int block_size, int q_heads, int kv_heads, int head_dim,
                     const int64_t* prefix_lens_dev, int ring_slots, int sliding_window,
                     bool is_causal, Stream stream, float* split_scratch = nullptr,
                     std::size_t split_scratch_bytes = 0);

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, int slots, int top_k, int rank, float post_softcap,
                   int32_t* draft_tokens_out, int32_t* draft_count_out,
                   float* draft_confidences_out, float conf_threshold, Stream stream,
                   const int32_t* top_k_dev = nullptr, const float* top_p_dev = nullptr,
                   const uint64_t* seed_dev = nullptr, int32_t* sparse_ids_out = nullptr,
                   float* sparse_probs_out = nullptr, float step_cost_ratio = 0.0f,
                   float c0_ratio = 0.0f);

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int slots, int top_k, int rank, float post_softcap,
                   Stream stream);

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   BatchDeviceParams* params_dev, int num_slots, int draft_slots_per_req, int top_k,
                   int rank, float post_softcap, Stream stream);

void selector_tree_slots(const int32_t* cand_ids, const float* unary_logits,
                         const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                         const weights::Dense& succ_codebook, BatchDeviceParams* params_dev,
                         int num_slots, int draft_slots_per_req, int top_k, int rank,
                         float post_softcap, Stream stream);

}  // namespace kernels

}  // namespace seppia::dflash2
