#pragma once

#include "models/inkling2/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::inkling2::kernels {

inline constexpr int k_hidden = seppia::models::inkling2::k_hidden;
inline constexpr int k_q_heads = seppia::models::inkling2::k_q_heads;
inline constexpr int k_kv_heads = seppia::models::inkling2::k_kv_heads;
inline constexpr int k_head_dim = seppia::models::inkling2::k_head_dim;
inline constexpr int k_q_dim = k_q_heads * k_head_dim;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;
inline constexpr int k_qkv_rows = k_q_dim + 2 * k_kv_dim;
inline constexpr int k_block_tokens = 8;
inline constexpr int k_gamma = k_block_tokens - 1;
inline constexpr int k_rank = 256;
inline constexpr int k_rnn_in = 2 * k_rank + 2 * k_hidden;
inline constexpr int k_rnn_out = 3 * k_rank;
inline constexpr int k_window = 1024;
inline constexpr int k_candidates = 1024;
inline constexpr int k_layers = 3;
inline constexpr int k_attn_tile = 16;
inline constexpr int k_attn_max_chunks = 64;
inline constexpr int k_attn_min_tiles = 5;
inline constexpr int k_topk_slices = 32;
inline constexpr int k_int4_group = 64;
inline constexpr int k_shortlist_rows = 24576;
inline constexpr int k_context_rows = 5120;
inline constexpr int k_commit_piece = 512;
inline constexpr int k_special_token_begin = 199990;
inline constexpr int k_prod_inter = 9216;
inline constexpr bool k_global_fp8 = true;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t{2} << 20;
inline constexpr std::size_t k_markov_barrier_u32s = 16;
inline constexpr float k_rope_theta = 1e6f;
inline constexpr float k_eps = 1e-6f;

inline constexpr std::size_t k_topk_row_ws_bytes =
    (256 + 256 + 2 * k_topk_slices) * sizeof(uint32_t) +
    std::size_t{2} * k_topk_slices * k_candidates * (sizeof(float) + sizeof(int32_t));

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    float* attn_scratch = nullptr;
    void* topk_state = nullptr;
    void* blas_scratch = nullptr;
    std::size_t blas_scratch_bytes = 0;
};

struct Params {
    int32_t anchor = 0;
    int32_t pos = 0;
    float temperature = 0.0f;
    int32_t start = 0;
    uint64_t seed = 0;
    uint64_t draws = 0;
    int32_t commit_rows = 0;
    int32_t round_start = 0;
    const uint16_t* commit_taps_bf16 = nullptr;
};

inline constexpr int k_max_round_widths = 4;

struct RoundInputs {
    const uint16_t* taps_bf16[k_max_round_widths] = {};
    int widths[k_max_round_widths] = {};
    int num_widths = 0;
    const int32_t* width_dev = nullptr;
    const int32_t* accepted_dev = nullptr;
    const int32_t* next_greedy_dev = nullptr;
    const int32_t* next_sampled_dev = nullptr;
};

struct CtxLayers {
    const uint16_t* ctx_norm_bf16[k_layers] = {};
    const uint16_t* k_norm_ctx_bf16[k_layers] = {};
    void* k_cache[k_layers] = {};
    void* v_cache[k_layers] = {};
    bool is_fp8[k_layers] = {};
    int32_t* ctx_pos[k_layers] = {};
    int ring_slots[k_layers] = {};
};

struct Int4Matrix {
    void* nibbles = nullptr;
    uint16_t* scales_f16 = nullptr;
    int rows = 0;
    int cols = 0;
};

struct SuffixGraft {
    int32_t tokens[k_gamma] = {};
    int32_t count = 0;
    int32_t match_len = 0;
    int32_t strong_upgrade = 0;
};

inline constexpr std::size_t k_tree_ws_bytes = 4096;

struct TreeProposal {
    uint64_t mask[k_block_tokens] = {};
    int32_t tokens[k_block_tokens] = {};
    int8_t pos_delta[k_block_tokens] = {};
    int8_t parent[k_block_tokens] = {};
    float reach_prob[k_block_tokens] = {};
    int32_t selected_m = 2;
    int32_t is_tree = 0;
};

struct TreeAcceptRecord {
    int32_t m = 0;
    int32_t accepted = 0;
    int32_t next = 0;
    int32_t is_tree = 0;
    int32_t path_len = 0;
    uint8_t path[k_block_tokens] = {};
    int32_t tokens[k_block_tokens] = {};
};

static_assert(std::is_trivially_copyable_v<TreeProposal>);
static_assert(std::is_trivially_copyable_v<TreeAcceptRecord>);
static_assert(std::is_trivially_copyable_v<WorkspaceBytes>);
static_assert(std::is_trivially_copyable_v<Workspace>);
static_assert(std::is_trivially_copyable_v<Params>);
static_assert(std::is_trivially_copyable_v<RoundInputs>);
static_assert(std::is_trivially_copyable_v<CtxLayers>);
static_assert(std::is_trivially_copyable_v<Int4Matrix>);
static_assert(std::is_trivially_copyable_v<SuffixGraft>);

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool graft_suffix_plan(TreeProposal& tp, const SuffixGraft& sg,
                              int32_t* d_chain) noexcept {
    if (sg.count <= 0 || sg.match_len < 3 || sg.strong_upgrade == 0) return false;
    const int avail = sg.count < k_gamma ? sg.count : k_gamma;
    const int orig_m = tp.selected_m;

    bool is_lin = true;
    for (int i = 1; i < k_block_tokens; ++i) {
        if (tp.parent[i] != i - 1) is_lin = false;
    }

    int d_len = 0;
    for (int cur = 0; d_len < k_gamma;) {
        int child = -1;
        for (int j = cur + 1; j < k_block_tokens; ++j) {
            if (tp.parent[j] == cur) { child = j; break; }
        }
        if (child < 0) break;
        d_chain[d_len++] = tp.tokens[child];
        cur = child;
    }

    const int target_m = avail >= 4 ? 8 : ((avail >= 2 && orig_m < 4) ? 4 : orig_m);
    int g = 0;
    while (g < avail && g < d_len && d_chain[g] == sg.tokens[g]) ++g;

    if (g == avail || g >= target_m - 1) {
        if (target_m > orig_m && is_lin) {
            tp.selected_m = target_m;
            tp.is_tree = 0;
            return true;
        }
        return false;
    }
    if (target_m < 4) return false;

    const int free_slots = (target_m - 1) - g;
    int d_keep = 0;
    int s_keep = 0;
    if (g >= d_len) {
        s_keep = (avail - g) < free_slots ? (avail - g) : free_slots;
    } else {
        if (free_slots < 2) return false;
        const int cap = (orig_m <= 2) ? 1 : ((orig_m <= 4) ? (3 - g) : (4 - g));
        int d_want = cap > 1 ? cap : 1;
        if (d_want > d_len - g) d_want = d_len - g;
        if (d_want >= free_slots) d_want = free_slots - 1;
        s_keep = (avail - g) < (free_slots - d_want) ? (avail - g) : (free_slots - d_want);
        d_keep = (free_slots - s_keep) < (d_len - g) ? (free_slots - s_keep) : (d_len - g);
    }
    if (s_keep <= 0) return false;

    tp.mask[0] = 1ULL;
    tp.pos_delta[0] = 0;
    tp.parent[0] = -1;
    tp.reach_prob[0] = 1.0f;
    int idx = 1;
    for (int k = 0; k < g + d_keep; ++k, ++idx) {
        tp.tokens[idx] = d_chain[k];
        tp.parent[idx] = static_cast<int8_t>(idx - 1);
        tp.pos_delta[idx] = static_cast<int8_t>(k + 1);
        tp.mask[idx] = (uint64_t{1} << (idx + 1)) - 1ULL;
    }
    for (int k = 0; k < s_keep; ++k, ++idx) {
        const int par = (k == 0) ? g : (idx - 1);
        tp.tokens[idx] = sg.tokens[g + k];
        tp.parent[idx] = static_cast<int8_t>(par);
        tp.pos_delta[idx] = static_cast<int8_t>(g + 1 + k);
        tp.mask[idx] = tp.mask[par] | (uint64_t{1} << idx);
        tp.reach_prob[idx] = 0.85f;
    }
    for (; idx < k_block_tokens; ++idx) {
        tp.parent[idx] = static_cast<int8_t>(idx - 1);
        tp.pos_delta[idx] = static_cast<int8_t>(tp.pos_delta[idx - 1] + 1);
        tp.mask[idx] = tp.mask[idx - 1] | (uint64_t{1} << idx);
    }
    tp.selected_m = target_m;
    tp.is_tree = d_keep > 0 ? 1 : 0;
    return true;
}

constexpr int attention_tiles_per_chunk(int num_keys) noexcept {
    if (num_keys <= 0) return k_attn_min_tiles;
    const int denom = k_attn_tile * k_attn_max_chunks;
    const int needed = (num_keys + denom - 1) / denom;
    return needed > k_attn_min_tiles ? needed : k_attn_min_tiles;
}

constexpr int attention_chunks(int num_keys) noexcept {
    if (num_keys <= 0) return 0;
    const int chunk_keys = k_attn_tile * attention_tiles_per_chunk(num_keys);
    return (num_keys + chunk_keys - 1) / chunk_keys;
}

constexpr std::size_t attention_workspace_floats(int num_keys) noexcept {
    const int queries_per_kv = (k_q_heads / k_kv_heads) * k_block_tokens;
    return static_cast<std::size_t>(attention_chunks(num_keys)) * k_kv_heads * queries_per_kv *
           (k_head_dim + 2);
}

constexpr std::size_t attention_workspace_bytes(int num_keys) noexcept {
    return attention_workspace_floats(num_keys) * sizeof(float);
}

constexpr std::size_t topk_workspace_bytes(int rows) noexcept {
    return rows > 0 ? static_cast<std::size_t>(rows) * k_topk_row_ws_bytes : 0;
}

constexpr WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths,
                                         int max_nkeys, int vocab_elems,
                                         int topk_rows = k_gamma) noexcept {
    (void)facts;
    (void)paths;
    (void)vocab_elems;
    auto align256 = [](std::size_t n) constexpr noexcept -> std::size_t {
        return n == 0 ? 0 : ((n + 255) / 256) * 256;
    };
    const int nkeys = max_nkeys > (k_window + k_block_tokens) ? max_nkeys : (k_window + k_block_tokens);
    return WorkspaceBytes{
        .scratch_bytes = align256(attention_workspace_bytes(nkeys)),
        .counter_bytes = align256(topk_workspace_bytes(topk_rows)),
    };
}

inline Workspace bind_workspace(void* scratch_ptr, void* counter_ptr, int max_nkeys,
                                void* blas_scratch = nullptr,
                                std::size_t blas_scratch_bytes = 0) noexcept {
    (void)max_nkeys;
    return Workspace{
        .attn_scratch = static_cast<float*>(scratch_ptr),
        .topk_state = counter_ptr,
        .blas_scratch = blas_scratch,
        .blas_scratch_bytes = blas_scratch_bytes,
    };
}

void set_inputs(Params* p, int32_t anchor, int32_t pos, float temperature, Stream stream);
void set_commit_start(Params* p, int32_t start, Stream stream);
void set_seed(Params* p, uint64_t seed, Stream stream);
void set_commit(Params* p, const uint16_t* taps_bf16, int rows, int32_t start, Stream stream);

void mix_rmsnorm(const uint16_t* taps_bf16, int rows, const uint16_t* alpha_bf16,
                 const uint16_t* weight_bf16, uint16_t* out_bf16, Stream stream,
                 bool enable_pdl = false);

void ctx_kv_store(const uint16_t* kv_bf16, int rows, const Params* p, int row0, int keep_from,
                  const uint16_t* k_norm_bf16, void* k_cache, void* v_cache, bool is_fp8,
                  int ring_slots, int32_t* ctx_pos, Stream stream, bool enable_pdl = false);

void commit_mix(const Params* p, const uint16_t* alpha_bf16, const CtxLayers& layers,
                const uint16_t* f_norm_bf16, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                Stream stream, bool enable_pdl = false);

void commit_store(const float* kv_f32, const Params* p, const CtxLayers& layers, Stream stream,
                  bool enable_pdl = false);

void embed_block(const uint16_t* embed_bf16, const float* embed_norm_f32,
                 const uint16_t* mask_embed_bf16, const uint16_t* in_norm_bf16, const Params* p,
                 uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks, Stream stream,
                 bool enable_pdl = false);

void round_begin(Params* p, const RoundInputs& in, const uint16_t* alpha_bf16,
                 const CtxLayers& layers, const uint16_t* f_norm_bf16, const uint16_t* embed_bf16,
                 const float* embed_norm_f32, const uint16_t* mask_embed_bf16,
                 const uint16_t* in_norm_bf16, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                 uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks, Stream stream,
                 bool enable_pdl = false);

void qkv_rope(const float* qkv_f32, const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
              const Params* p, uint16_t* q_out_bf16, void* k_cache, void* v_cache, bool is_fp8,
              bool is_local, int ctx_slots, Stream stream, bool enable_pdl = false);

void add_rmsnorm(uint16_t* res_bf16, const float* delta_f32, const uint16_t* weight_bf16,
                 uint16_t* xn_bf16, int rows, Stream stream, bool enable_pdl = false);

void silu_mul(const float* gu_f32, int rows, int inter_cols, uint16_t* out_bf16, Stream stream,
              bool enable_pdl = false);

void fill_f32(float* dst, std::size_t elems, float value, Stream stream);

void bf16_gemm(const uint16_t* a_bf16, int rows, const uint16_t* w_bf16, int out_cols, int in_cols,
               uint16_t* c_bf16, void* blas_workspace, std::size_t blas_workspace_bytes,
               Stream stream);

void scatter_tok_rows(const int32_t* ids, int row0, int count, int32_t* tok_to_row, Stream stream);
void clear_tok_rows(const int32_t* ids, int count, int32_t* tok_to_row, Stream stream);

void quantize_int4_g64(const uint16_t* src_bf16, int rows, int cols, void* nibbles,
                       uint16_t* scales_f16, Stream stream);

void quantize_int4_g64_at(const uint16_t* src_bf16, int dst_row, int count, int cols,
                          const Int4Matrix& dst, Stream stream);

void dequant_int4_g64_rows(const Int4Matrix& w, int row0, int count, uint16_t* dst_bf16,
                           Stream stream);

void gemv_int4_g64(const uint16_t* x_bf16, const Int4Matrix& w, float* out_f32, int x_inputs,
                   Stream stream, bool enable_pdl = false);

void gemv_int4_g64_silu(const uint16_t* x_bf16, const Int4Matrix& gate_up, uint16_t* act_bf16,
                        Stream stream, bool enable_pdl = false);

void gemv_int4_g64_m7(const uint16_t* x_bf16, const Int4Matrix& w, const int32_t* active_rows_dev,
                      int out_stride_cols, float* out_f32, Stream stream, bool enable_pdl = false);

void block_attention(const uint16_t* q_bf16, const void* k_cache, const void* v_cache, int num_keys,
                     const int32_t* ctx_pos, bool is_fp8, const Params* p, float* attn_scratch,
                     uint16_t* out_bf16, Stream stream, bool enable_pdl = false);

void topk_candidates(const float* base_f32, int rows, int cols, const int32_t* row_to_token,
                     float* cand_val, int32_t* cand_idx, int32_t* cand_row, void* topk_state,
                     Stream stream, bool enable_pdl = false,
                     const int32_t* active_cols_dev = nullptr);

void markov_pre(const uint16_t* rnn_w_bf16, const uint16_t* h_bf16, const uint16_t* f_rnn_bf16,
                float* part_f32, Stream stream, bool enable_pdl = false);

int markov_decode_grid_ctas(int sms);

void markov_decode(const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                   const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                   const int32_t* tok_to_row, const float* part_f32, const void* fold_w,
                   const float* fold_scales, const uint16_t* fold_b_bf16, const float* cand_val,
                   const int32_t* cand_idx, const int32_t* cand_row, uint16_t* state_bf16,
                   uint16_t* latent_bf16, float* cand_logits, uint64_t* picks, int32_t* prev_cand,
                   float* draft_logits, int logits_stride_elems, int32_t* tokens,
                   float* confidences, float* qstats, Params* p, uint32_t* barrier_ws,
                   int grid_ctas, Stream stream, bool enable_pdl = false,
                   float min_confidence = -1.0f, TreeProposal* tree_out = nullptr,
                   void* tree_ws = nullptr);

void tree_graft_suffix(TreeProposal* prop, const SuffixGraft& graft, Stream stream,
                       bool enable_pdl = false);

void tree_verify_select(const TreeProposal* prop, int64_t* token_dev, int32_t* selected_width_dev,
                        int32_t* branch_dev, uint64_t cond_handle, Stream stream);

void tree_branch_select(const int32_t* branch_dev, uint64_t cond_handle, Stream stream);

void tree_greedy_accept(const TreeProposal* prop, int m, const int32_t* target_argmax,
                        uint16_t* taps_bf16, int32_t* accepted_out, int32_t* next_out,
                        TreeAcceptRecord* rec_mapped, Stream stream);

void tree_publish_linear(const int32_t* m_dev, const int32_t* accepted_dev,
                         const int32_t* next_dev, const int64_t* token_dev,
                         TreeAcceptRecord* rec_mapped, Stream stream);

void fold_head(const void* unembed, const float* unembed_scales, int rows,
               const uint16_t* hw_bf16, const uint16_t* hb_bf16, uint16_t* fold_w_bf16,
               uint16_t* fold_b_bf16, Stream stream);


void mix_rmsnorm(const uint16_t* taps_bf16, int rows, const uint16_t* alpha_bf16,
                 const uint16_t* weight_bf16, int hidden, uint16_t* out_bf16, Stream stream);

void ctx_kv_store(const uint16_t* kv_bf16, int rows, const Params* p, int row0, int keep_from,
                  const uint16_t* k_norm_bf16, void* k_cache, void* v_cache, bool is_fp8,
                  int ring_slots, int32_t* ctx_pos, int kv_heads, int head_dim, Stream stream);

void commit_mix(const Params* p, const uint16_t* alpha_bf16, const CtxLayers& layers,
                const uint16_t* f_norm_bf16, int hidden, uint16_t* xin_bf16, uint16_t* f_rnn_bf16,
                Stream stream);

void commit_store(const float* kv_f32, const Params* p, const CtxLayers& layers, int kv_heads,
                  int head_dim, Stream stream);

void embed_block(const uint16_t* embed_bf16, const float* embed_norm_f32,
                 const uint16_t* mask_embed_bf16, const uint16_t* in_norm_bf16, const Params* p,
                 int hidden, uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks,
                 Stream stream);

void round_begin(Params* p, const RoundInputs& in, const uint16_t* alpha_bf16,
                 const CtxLayers& layers, const uint16_t* f_norm_bf16, const uint16_t* embed_bf16,
                 const float* embed_norm_f32, const uint16_t* mask_embed_bf16,
                 const uint16_t* in_norm_bf16, int hidden, uint16_t* xin_bf16,
                 uint16_t* f_rnn_bf16, uint16_t* res_bf16, uint16_t* xn_bf16, uint64_t* picks,
                 Stream stream);

void qkv_rope(const float* qkv_f32, const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
              const Params* p, uint16_t* q_out_bf16, void* k_cache, void* v_cache, bool is_fp8,
              bool is_local, int ctx_slots, int q_heads, int kv_heads, int head_dim, int window,
              Stream stream);

void block_attention(const uint16_t* q_bf16, const void* k_cache, const void* v_cache, int num_keys,
                     const int32_t* ctx_pos, bool is_fp8, const Params* p, uint16_t* out_bf16,
                     int q_heads, int kv_heads, int head_dim, int window, Stream stream);

void add_rmsnorm(uint16_t* res_bf16, const float* delta_f32, const uint16_t* weight_bf16,
                 uint16_t* xn_bf16, int rows, int hidden, Stream stream);

void fold_head(const uint16_t* unembed_bf16, int rows, const uint16_t* hw_bf16,
               const uint16_t* hb_bf16, uint16_t* fold_w_bf16, uint16_t* fold_b_bf16, int hidden,
               int rank, Stream stream);

void markov_pre(const uint16_t* rnn_w_bf16, const uint16_t* h_bf16, const uint16_t* f_rnn_bf16,
                float* part_f32, int hidden, int rank, Stream stream);

void markov_decode(const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                   const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                   const int32_t* tok_to_row, const float* part_f32, const uint16_t* fold_w_bf16,
                   const uint16_t* fold_b_bf16, const float* cand_val, const int32_t* cand_idx,
                   const int32_t* cand_row, uint16_t* state_bf16, float* cand_logits,
                   const uint64_t* picks, int32_t* prev_cand, float* draft_logits,
                   int logits_stride_elems, int32_t* tokens, float* confidences, Params* p,
                   TreeProposal* tree_out, int hidden, int rank, Stream stream);


}  // namespace seppia::models::inkling2::kernels

namespace seppia::models::inkling2 {

constexpr int resolve_dspark_ctx_tokens(const ArchParams& arch, int requested_ctx_tokens,
                                        std::size_t usable_vram_bytes = 0) noexcept {
    const int fallback_ctx = arch.to_model_config().max_position_embeddings;
    const int target = requested_ctx_tokens > 0
                           ? requested_ctx_tokens
                           : (fallback_ctx > 0 ? fallback_ctx : 65536);
    const std::size_t kv_dim = static_cast<std::size_t>(std::max(1, arch.kv_dim()));
    const std::size_t global_slot_bytes = kv_dim * (kernels::k_global_fp8 ? 1u : 2u);
    const std::size_t kv_bytes_per_token = 4u * global_slot_bytes;
    return plan_dspark_ctx_tokens(target, usable_vram_bytes, kv_bytes_per_token,
                                  kernels::k_block_tokens);
}

inline std::size_t estimate_dspark_runtime_bytes(const ArchParams& arch, int ctx_tokens,
                                                 std::size_t usable_vram_bytes = 0) noexcept {
    namespace kd = seppia::models::inkling2::kernels;
    constexpr std::size_t k_align = k_scratch_align_bytes;
    constexpr std::size_t k_heap_chunk = std::size_t{2} << 20;
    auto align_alloc = [](std::size_t bytes) noexcept -> std::size_t {
        return math::align_up(bytes, k_align);
    };

    const int resolved_ctx = resolve_dspark_ctx_tokens(arch, ctx_tokens, usable_vram_bytes);
    const bool is_prod = arch.is_prod();
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, arch.hidden));
    const std::size_t q_dim = static_cast<std::size_t>(std::max(1, arch.q_dim()));
    const std::size_t kv_dim = static_cast<std::size_t>(std::max(1, arch.kv_dim()));
    const std::size_t qkv_rows = q_dim + 2u * kv_dim;
    const std::size_t window = static_cast<std::size_t>(std::max(1, arch.window));
    const std::size_t local_slots = window + static_cast<std::size_t>(kd::k_block_tokens);
    const std::size_t inter =
        static_cast<std::size_t>(is_prod ? kd::k_prod_inter : std::max(1, arch.inter));
    const std::size_t rank = static_cast<std::size_t>(kd::k_rank);
    const std::size_t rnn_out = 3u * rank;
    const std::size_t vocab = static_cast<std::size_t>(std::max(1, arch.vocab_unpadded));
    const std::size_t logits_stride =
        static_cast<std::size_t>(std::max(arch.vocab_unpadded, arch.logits_stride));
    const std::size_t block = static_cast<std::size_t>(kd::k_block_tokens);
    const std::size_t gamma = static_cast<std::size_t>(kd::k_gamma);
    const std::size_t cands = static_cast<std::size_t>(kd::k_candidates);
    const std::size_t layers = static_cast<std::size_t>(kd::k_layers);

    std::size_t total = 0;
    auto add = [&](std::size_t bytes) noexcept { total = mem::sat_add(total, align_alloc(bytes)); };

    add(sizeof(kd::Params));
    add(block * hidden * sizeof(uint16_t));
    add(block * hidden * sizeof(uint16_t));
    add(block * q_dim * sizeof(uint16_t));
    add(block * q_dim * sizeof(uint16_t));
    add(block * hidden * sizeof(float));
    add(block * inter * sizeof(uint16_t));
    add(hidden * sizeof(uint16_t));
    add((gamma + 1u) * rank * sizeof(uint16_t));
    add(rank * sizeof(uint16_t));
    add(block * qkv_rows * sizeof(float));
    if (!is_prod) add(block * 2u * inter * sizeof(float));
    add(kd::topk_workspace_bytes(kd::k_gamma));
    add(kd::k_markov_barrier_u32s * sizeof(uint32_t));
    add(sizeof(kd::TreeProposal));
    add(kd::k_tree_ws_bytes);
    add(gamma * cands * sizeof(float));
    add(gamma * cands * sizeof(float));
    add(gamma * rnn_out * sizeof(float));
    add(gamma * cands * sizeof(int32_t));
    add(gamma * cands * sizeof(int32_t));
    add(gamma * cands * sizeof(int32_t));
    add(gamma * sizeof(uint64_t));
    add(gamma * logits_stride * sizeof(float));
    add(gamma * sizeof(float));
    add(2u * gamma * sizeof(float));
    add(gamma * sizeof(int32_t));
    add(block * 4u * hidden * sizeof(uint16_t));
    add(layers * block * hidden * sizeof(uint16_t));
    add(block * layers * 2u * kv_dim * sizeof(float));

    const std::size_t attn_ws_bytes =
        is_prod ? std::max(kd::attention_workspace_bytes(static_cast<int>(local_slots)),
                           kd::attention_workspace_bytes(resolved_ctx))
                : k_align;
    const std::size_t ctx_c_bytes =
        align_alloc(static_cast<std::size_t>(kd::k_commit_piece) * hidden * sizeof(uint16_t));
    const std::size_t ctx_kv_bytes =
        align_alloc(static_cast<std::size_t>(kd::k_commit_piece) * 2u * kv_dim * sizeof(uint16_t));
    const std::size_t blas_bytes = align_alloc(kd::k_blas_ws_bytes);
    const std::size_t wkv_tmp_bytes = align_alloc(2u * kv_dim * hidden * sizeof(uint16_t));
    add(std::max(attn_ws_bytes, ctx_c_bytes + ctx_kv_bytes + blas_bytes + wkv_tmp_bytes));

    const std::size_t target_shortlist =
        std::min<std::size_t>(static_cast<std::size_t>(kd::k_shortlist_rows), vocab);
    const std::size_t special_extra =
        vocab > static_cast<std::size_t>(kd::k_special_token_begin)
            ? (vocab - static_cast<std::size_t>(kd::k_special_token_begin))
            : std::size_t{0};
    const std::size_t short_k = std::min(vocab, target_shortlist + special_extra);
    const std::size_t context_rows = static_cast<std::size_t>(
        is_prod ? kd::k_context_rows : std::min(kd::k_context_rows, 16));
    const std::size_t short_rows = math::align_up(short_k + context_rows, std::size_t{16});

    add(gamma * short_rows * sizeof(float));
    add(short_rows * sizeof(int32_t));
    add(vocab * sizeof(int32_t));
    add(short_rows * rank * sizeof(uint16_t));
    add(short_rows * sizeof(uint16_t));
    add(short_rows * rank * sizeof(uint16_t));
    if (is_prod) {
        add(short_rows * (hidden / 2u));
        add(short_rows * (hidden / static_cast<std::size_t>(kd::k_int4_group)) * sizeof(uint16_t));
    } else {
        add(short_rows * hidden * sizeof(uint16_t));
    }

    const std::size_t local_kv_bytes = local_slots * kv_dim * sizeof(uint16_t);
    const std::size_t global_slot_bytes = kv_dim * (kd::k_global_fp8 ? 1u : 2u);
    const std::size_t global_kv_bytes =
        static_cast<std::size_t>(resolved_ctx) * global_slot_bytes;
    for (int l = 0; l < kd::k_layers; ++l) {
        const bool local = (l != 1);
        const std::size_t kv_bytes = local ? local_kv_bytes : global_kv_bytes;
        add(kv_bytes);
        add(kv_bytes);
        if (local) add(window * sizeof(int32_t));
    }

    return mem::align_up_sat(total, k_heap_chunk);
}

}  // namespace seppia::models::inkling2
