#pragma once

#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/grouped_proj.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct DualLatentCacheView;

struct MlaResidentHooks {
    virtual ~MlaResidentHooks() = default;
    virtual bool on_compressed_ready(const void* comp_bf16, int count, int prev_comp_row,
                                     Stream stream) = 0;
    virtual void on_before_attn(const std::int32_t* selected_indices, int tokens, int top_k,
                                DualLatentCacheView& view, Stream stream) = 0;
    virtual bool on_run_prefill(const kernels::attn::mla::DualBranchArgs& args, Ctx& c) = 0;
};

struct DualLatentCacheView {
    void* window_ring = nullptr;
    void* compressed_kv = nullptr;
    void* indexer_k = nullptr;
    const std::int32_t* block_table = nullptr;
    const std::int32_t* res_table = nullptr;
    int res_table_pages = 0;
    kernels::attn::mla::KvResidentWrite resident_write{};
    kernels::attn::mla::CompressState compress_state{};
    int ring_slots = 0;
    int page_tokens = kernels::attn::mla::k_default_page_tokens;
    int compress_len = 0;
    int max_compress_len = 0;
    const std::int32_t* compress_len_dev = nullptr;
    const std::int32_t* post_compress_len_dev = nullptr;
    std::int32_t* post_compress_len_mut_dev = nullptr;
    const std::int64_t* comp_pos_i64_dev = nullptr;
    const std::int32_t* batch_slot_ids = nullptr;
    std::size_t window_slot_stride_bytes = 0;
    int block_table_stride = 0;
    std::size_t state_kv_slot_stride_elems = 0;
    std::size_t state_score_slot_stride_elems = 0;
    int compress_ratio = 2;
    kernels::attn::mla::LatentKvFormat kv_format = kernels::attn::mla::LatentKvFormat::fp8_fp4;
    MlaResidentHooks* resident_hooks = nullptr;
    std::size_t kv_resident_prefill_stage_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<DualLatentCacheView>);

struct MlaForwardArgs {
    int pos_base = 0;
    const std::int32_t* pos_dev = nullptr;
    const std::int64_t* pos_i64_dev = nullptr;
    const std::int32_t* external_selected_indices = nullptr;
    std::int32_t* out_selected_indices = nullptr;
    bool update_cache = true;
    const std::uint8_t* candidate_block_mask = nullptr;
    std::uint8_t* out_candidate_block_mask = nullptr;
    int candidate_mask_stride = 0;
    bool prefer_a16_decode = false;
};
static_assert(std::is_trivially_copyable_v<MlaForwardArgs>);

struct DualLatentAttention {
    weights::Dense wq_a{};
    weights::Dense wq_b{};
    weights::Dense wkv_a{};
    weights::Dense wo_a{};
    weights::Dense wo_b{};
    weights::Dense compress_kv_w{};
    weights::Dense compress_gate_w_mat{};
    const float* q_norm_w = nullptr;
    const float* kv_norm_w = nullptr;
    const float* compress_gate_w = nullptr;
    const float* compress_norm_w = nullptr;
    const float* attn_sink = nullptr;
    weights::Dense indexer_wq{};
    weights::Dense indexer_wk{};
    weights::Dense indexer_w_proj{};
    const float* indexer_k_norm_w = nullptr;
    const float* indexer_k_norm_b = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::attn::mla::RopeSpec rope{};
    int hidden = 0;
    int q_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int q_lora_rank = 0;
    int o_lora_rank = 0;
    int o_groups = 0;
    int window_size = 0;
    int indexer_heads = 0;
    int indexer_head_dim = 0;
    int indexer_topk = 0;
    int candidate_block_size = 0;
    int candidate_topk_blocks = 0;
    float rms_eps = 1e-6f;
    bool is_kv_source = true;
    bool is_index_source = true;
    bool is_bidirectional_block = false;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    void forward(Ctx& c, Tensor<const Bf16> x, DualLatentCacheView& cache, Tensor<Bf16> out,
                 const MlaForwardArgs& args = {}) const;
};
static_assert(std::is_trivially_copyable_v<DualLatentAttention>);

}  // namespace seppia::nn
