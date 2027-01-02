#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::control {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_ple_ngram = 4;

struct SoloStepArgs {
    int64_t verify_pos[2]{};
    int64_t commit_pos0 = 0;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float softcap = 0.0f;
    int32_t ple_prev[k_max_ple_ngram]{};
    int32_t ple_prev_count = 0;
    int32_t top_k = 0;
};
static_assert(std::is_trivially_copyable_v<SoloStepArgs>);

struct SoloStepOut {
    kernels::head::Acceptance accept{};
    int32_t emitted[k_max_decode_m]{};
};
static_assert(std::is_trivially_copyable_v<SoloStepOut>);

void compact_rows_u16(uint16_t* buf, int row_elems, const kernels::TreeCommit* commit_dev,
                      cudaStream_t stream);

void compact_batch_rows_u16(uint16_t* const* bufs_dev, int num_bufs, int row_elems,
                            const kernels::TreeCommit* commit_dev, cudaStream_t stream);

void mask_inactive_router_rows(int32_t* top_idx, float* top_wts, int tokens, int top_k,
                               const int32_t* active_rows_dev, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void mtp_gather_slot_hc(const __nv_bfloat16* pool, const int32_t* slot_ids_dev, int exec_slots,
                        int hc_dim, __nv_bfloat16* out, cudaStream_t stream);

void mtp_gather_step_tokens(const int32_t* draft_tokens_mat, int exec_slots, int stride,
                            int src_step, int32_t* out_step_toks, cudaStream_t stream);

void mtp_scatter_draft_step_tokens(const int32_t* step_toks, int exec_slots, int stride,
                                   int dst_step, int32_t* draft_tokens_mat, cudaStream_t stream);

void mtp_sample_batch_step_tokens(const int32_t* cand_ids, const float* cand_logits, int exec_slots,
                                  int k_elems, const float* temp_dev, const int32_t* top_k_dev,
                                  const float* top_p_dev, const uint64_t* seed_dev, int step_idx,
                                  int stride, int32_t* draft_tokens_mat, cudaStream_t stream,
                                  const uint64_t* rng_counter_dev = nullptr);

void patch_batch_draft_tokens(int32_t* batch_tokens, int32_t* sampler_draft_tokens,
                              const kernels::SlotInput* slots_dev, int bucket_slots,
                              const int32_t* const* src_tokens_ptr_dev,
                              const int32_t* src_stride_dev, const int8_t* src_slot_idx_dev,
                              int max_rows, cudaStream_t stream);

void patch_batch_tree_specs(int32_t* batch_tokens, kernels::TreeSpec* dst_trees_dev,
                            const kernels::SlotInput* slots_dev, int bucket_slots,
                            const kernels::TreeSpec* const* src_trees_ptr_dev,
                            const int8_t* src_slot_idx_dev, int max_rows, cudaStream_t stream);

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream);

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::Acceptance* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream);

}  // namespace seppia::kernels::control
