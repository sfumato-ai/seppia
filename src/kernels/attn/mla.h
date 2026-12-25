#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::mla {

inline constexpr int k_latent_dim = 512;
inline constexpr int k_window_row_fp8_bytes = 528;
inline constexpr int k_compressed_row_fp4_bytes = 288;
inline constexpr int k_latent_row_fp16_bytes = 1024;
inline constexpr int k_default_page_tokens = 64;
inline constexpr int k_decode_max_splits = 128;

enum class LatentKvFormat : uint8_t {
    fp8_fp4 = 0,
    fp16 = 1,
};

enum class PrecisionMode : uint8_t {
    fp16_tc = 0,
    fp16_split = 1,
};

struct RopeSpec {
    float theta = 10000.0f;
    int rotary_dim = 64;
    float scale = 1.0f;
    float yarn_attn_scale = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int orig_max_pos = 0;
};
static_assert(std::is_trivially_copyable_v<RopeSpec>);
static_assert(!std::is_polymorphic_v<RopeSpec>);

struct CompressState {
    float* state_kv = nullptr;
    float* state_score = nullptr;
    int32_t* state_valid = nullptr;
    int dim = k_latent_dim;
    float* verify_hist_kv = nullptr;
    float* verify_hist_score = nullptr;
    int verify_hist_cap = 0;
};
static_assert(std::is_trivially_copyable_v<CompressState>);
static_assert(!std::is_polymorphic_v<CompressState>);

struct KvResidentWrite {
    const int32_t* res_table = nullptr;
    int res_table_pages = 0;
    const uint64_t* host_chunks = nullptr;
    int host_slab_pages = 512;
    std::size_t host_slab_offset_bytes = 0;
    int64_t host_page_stride_bytes = 0;

    constexpr bool active() const noexcept {
        return res_table != nullptr && host_chunks != nullptr && res_table_pages > 0 &&
               host_slab_pages > 0 && host_page_stride_bytes > 0;
    }
};
static_assert(std::is_trivially_copyable_v<KvResidentWrite>);
static_assert(!std::is_polymorphic_v<KvResidentWrite>);

struct CompressSlotsArgs {
    const void* kv_bf16 = nullptr;
    const void* scores_bf16 = nullptr;
    const float* gate_w_f32 = nullptr;
    const float* norm_w_f32 = nullptr;
    float rms_eps = 1e-6f;
    int count = 0;
    int ratio = 2;
    const int32_t* batch_slot_ids = nullptr;
    const int32_t* compress_len_dev = nullptr;
    int32_t* post_compress_len_dev = nullptr;
    float* state_kv_base = nullptr;
    float* state_score_base = nullptr;
    int32_t* state_valid_base = nullptr;
    std::size_t state_kv_slot_stride_elems = k_latent_dim;
    std::size_t state_score_slot_stride_elems = k_latent_dim;
    void* out_bf16 = nullptr;
    int32_t* out_dst_row_ids = nullptr;
    int64_t* out_comp_pos_i64 = nullptr;
    bool scored = false;
};
static_assert(std::is_trivially_copyable_v<CompressSlotsArgs>);
static_assert(!std::is_polymorphic_v<CompressSlotsArgs>);

struct DualBranchArgs {
    const void* q_bf16 = nullptr;
    const void* window_cache = nullptr;
    const void* compressed_cache = nullptr;
    const int32_t* selected_indices = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* res_table = nullptr;
    int res_table_pages = 0;
    const float* attn_sink = nullptr;
    void* out_bf16 = nullptr;
    int batch = 1;
    int q_heads = 64;
    int head_dim = k_latent_dim;
    int rope_dim = 64;
    int window_size = 128;
    int ring_slots = 136;
    int max_selected = 512;
    int page_tokens = k_default_page_tokens;
    int compress_ratio = 2;
    int pos_base = 0;
    const int32_t* pos_dev = nullptr;
    int compress_len = 0;
    const int32_t* compress_len_dev = nullptr;
    const int32_t* batch_slot_ids = nullptr;
    std::size_t window_slot_stride_bytes = 0;
    std::size_t compressed_slot_stride_bytes = 0;
    int block_table_stride = 0;
    bool is_bidirectional_block = false;
    bool apply_inverse_rope = true;
    RopeSpec rope{};
    LatentKvFormat kv_format = LatentKvFormat::fp8_fp4;
    PrecisionMode precision = PrecisionMode::fp16_tc;
    float softmax_scale = 0.0f;
    void* split_scratch = nullptr;
    std::size_t split_scratch_bytes = 0;
    int sms = 0;
};
static_assert(std::is_trivially_copyable_v<DualBranchArgs>);
static_assert(!std::is_polymorphic_v<DualBranchArgs>);

constexpr std::size_t window_row_bytes(LatentKvFormat fmt) noexcept {
    return fmt == LatentKvFormat::fp16 ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                       : static_cast<std::size_t>(k_window_row_fp8_bytes);
}

constexpr std::size_t compressed_row_bytes(LatentKvFormat fmt) noexcept {
    return fmt == LatentKvFormat::fp16 ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                       : static_cast<std::size_t>(k_compressed_row_fp4_bytes);
}

void pack_window_fp8(const void* latent_bf16, int count, int start_pos, int ring_slots,
                     void* ring_out, Stream stream, const int32_t* pos_dev = nullptr,
                     const int32_t* batch_slot_ids = nullptr,
                     std::size_t window_slot_stride_bytes = 0);

void pack_window_fp16(const void* latent_bf16, int count, int start_pos, int ring_slots,
                      void* ring_out, Stream stream, const int32_t* pos_dev = nullptr,
                      const int32_t* batch_slot_ids = nullptr,
                      std::size_t window_slot_stride_bytes = 0);

void pack_compressed_fp4(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                         const int32_t* block_table, int page_tokens, Stream stream,
                         const int32_t* dst_offset_dev = nullptr,
                         const KvResidentWrite* resident = nullptr,
                         const int32_t* batch_slot_ids = nullptr, int block_table_stride = 0,
                         const int32_t* dst_row_ids = nullptr);

void pack_compressed_fp16(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                          const int32_t* block_table, int page_tokens, Stream stream,
                          const int32_t* dst_offset_dev = nullptr,
                          const KvResidentWrite* resident = nullptr,
                          const int32_t* batch_slot_ids = nullptr, int block_table_stride = 0,
                          const int32_t* dst_row_ids = nullptr);

void compress_pool(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                   const float* norm_w_f32, float rms_eps, CompressState state, void* out_bf16,
                   int32_t* out_count_dev, Stream stream);

void compress_pool_scored(const void* kv_bf16, const void* scores_bf16, int count, int ratio,
                          const float* norm_w_f32, float rms_eps, CompressState state,
                          void* out_bf16, int32_t* out_count_dev, Stream stream);

void compress_pool_slots(const CompressSlotsArgs& args, Stream stream);

void compress_window(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                     const float* norm_w_f32, float rms_eps, CompressState state,
                     void* scratch_out_bf16, float* scratch_kv, float* scratch_score,
                     int32_t* scratch_valid, Stream stream);

void compress_window_commit(const void* latent_bf16, int n_acc, const int32_t* n_acc_dev, int ratio,
                            const float* gate_w_f32, const float* norm_w_f32, float rms_eps,
                            CompressState state, int dst_offset, const int32_t* dst_offset_dev,
                            void* out_bf16_opt, void* cache_out, const int32_t* block_table,
                            int page_tokens, LatentKvFormat kv_format, Stream stream,
                            const KvResidentWrite* resident = nullptr);

std::size_t dual_branch_decode_scratch_bytes(int batch, int q_heads) noexcept;
int dual_branch_decode_pick_splits(const DualBranchArgs& args) noexcept;

void dual_branch_decode(const DualBranchArgs& args, Stream stream);

void dual_branch_prefill(const DualBranchArgs& args, Stream stream);

}  // namespace seppia::kernels::attn::mla
