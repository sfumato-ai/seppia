#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "seppia/edit_visit.h"
#include "seppia/types.h"

#include <cstdint>

namespace seppia::models::muse_glimmer::kernels {

void swa_ring_write_one(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_bf16,
                        void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int window,
                        int kv_heads, int head_dim, Stream stream);

void swa_ring_stage_tail_and_new(const void* k_ring_bf16, const void* v_ring_bf16,
                                 const void* k_new_bf16, const void* v_new_bf16,
                                 void* k_stage_bf16, void* v_stage_bf16, int64_t pos0,
                                 const int64_t* pos_dev, int64_t* staged_pos_dev, int tokens,
                                 int window, int kv_heads, int head_dim, Stream stream);

void swa_ring_commit_range(const void* k_new_bf16, const void* v_new_bf16, void* k_ring_bf16,
                           void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int count,
                           const seppia::kernels::TreeCommit* commit_dev, int window, int kv_heads,
                           int head_dim, Stream stream);

struct SwaLayerRingArgs {
    const void* k_stash = nullptr;
    const void* v_stash = nullptr;
    void* k_ring_base = nullptr;
    void* v_ring_base = nullptr;
};

void swa_ring_commit_layers(const SwaLayerRingArgs* descs_dev, int num_layers, int64_t pos0,
                            const int64_t* pos_dev, int count,
                            const seppia::kernels::TreeCommit* commit_dev, int window, int kv_heads,
                            int head_dim, Stream stream);

void swa_ring_write_slots(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_base_bf16,
                          void* v_ring_base_bf16, int64_t ring_slot_stride_bytes,
                          const seppia::kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                          int window, int kv_heads, int head_dim, Stream stream);

void swa_ring_commit_slots_layers(const SwaLayerRingArgs* descs_dev, int num_layers,
                                  int64_t ring_slot_stride_bytes,
                                  const seppia::kernels::SlotInput* slots_dev,
                                  const int32_t* slot_accepted_dev,
                                  const seppia::kernels::SlotTreeCommit* slot_commits_dev,
                                  int bucket_slots, int max_rows, int window, int kv_heads,
                                  int head_dim, Stream stream);

void apply_edit_bf16(void* x_bf16, int rows, int hidden, const weights::edit::Visit& visit, Stream stream);

void post_norm_add_pre_norm_bf16(const void* sub_bf16, void* residual_io_bf16,
                                 void* next_norm_out_bf16, const float* post_w, float post_eps,
                                 const float* pre_w, float pre_eps, int rows, int hidden,
                                 Stream stream);

void vit_patchify_bf16(const float* rgb_norm_f32, void* patches_bf16, int grid_h, int grid_w,
                       int patch_size, Stream stream);

void vit_add_pos_emb_bilinear_bf16(void* x_bf16, const void* pos_table_bf16, int grid_h, int grid_w,
                                   int table_side, int hidden, Stream stream);

void vit_rope_2d_axial_bf16(void* q_bf16, void* k_bf16, int grid_h, int grid_w, int heads,
                            int head_dim, float rope_theta, bool interleaved_rope, Stream stream,
                            int qkv_stride = 0);

void vit_attn_bf16_f32accum(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                            void* out_bf16, int grid_h, int grid_w, int heads, int head_dim,
                            int window_patches, Stream stream, int qkv_stride = 0);

void vit_pixel_shuffle_2x2_bf16(const void* src_bf16, void* dst_bf16, int grid_h, int grid_w,
                                int hidden, Stream stream);

}  // namespace seppia::models::muse_glimmer::kernels
