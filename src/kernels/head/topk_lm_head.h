#pragma once

#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstdint>

namespace seppia::kernels::head {

inline constexpr int k_topk_max_k = 32;
inline constexpr int k_topk_chunks = 32;
inline constexpr int k_q6k_topk_max_blocks = 512;
inline constexpr int k_q6k_topk_max_m = 64;

constexpr int q6k_topk_blocks(int valid_vocab) noexcept {
    if (valid_vocab <= 0) return 0;
    const int tiles = (valid_vocab + 7) / 8;
    return tiles < k_q6k_topk_max_blocks ? tiles : k_q6k_topk_max_blocks;
}

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void prewarm_topk_attributes();

void q6k_lm_head_topk(const void* x_bf16, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream);

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map = nullptr);

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map = nullptr);

}  // namespace seppia::kernels::head
