#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

struct QsaDirectKvStore {
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    kv::Format kv_fmt = kv::Format::bf16;
    int64_t kv_pos0 = 0;
    const int64_t* kv_pos_dev = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<QsaDirectKvStore>);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope, cudaStream_t stream,
                       const int8_t* tree_depth_dev = nullptr,
                       const QsaDirectKvStore* kv_store = nullptr, float q_scale = 1.0f,
                       RopeKind rope_kind = RopeKind::neox, int q_head_stride = 0);

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store = nullptr,
                             const kernels::TreeSpec* slot_trees_dev = nullptr,
                             const int64_t* slot_rope_deltas_dev = nullptr, float q_scale = 1.0f,
                             RopeKind rope_kind = RopeKind::neox, int q_head_stride = 0);

}  // namespace seppia::kernels::attn
