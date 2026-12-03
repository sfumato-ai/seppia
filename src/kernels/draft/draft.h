#pragma once

#include "seppia/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::draft {

inline constexpr int k_hidden = arch::k_hidden;
inline constexpr int k_q_heads = arch::k_q_heads;
inline constexpr int k_kv_heads = arch::k_kv_heads;
inline constexpr int k_head_dim = arch::k_head_dim;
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
inline constexpr int k_residual_span = 256 * 4;
inline constexpr int k_int4_group = 64;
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
    float* accept_scratch = nullptr;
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

struct RoundInputs {
    const uint16_t* taps_bf16[3] = {};
    int widths[3] = {};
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

struct AcceptResult {
    int32_t accepted = 0;
    int32_t next = 0;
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
    int32_t tokens[k_block_tokens] = {};
    uint8_t mask[k_block_tokens] = {};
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
static_assert(std::is_trivially_copyable_v<AcceptResult>);
static_assert(std::is_trivially_copyable_v<Int4Matrix>);
static_assert(std::is_trivially_copyable_v<SuffixGraft>);

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool graft_suffix_plan(TreeProposal& tp, const SuffixGraft& sg,
                              int32_t* d_chain) noexcept {
    if (sg.count <= 0 || sg.match_len < 3) return false;
    const int avail = sg.count < k_gamma ? sg.count : k_gamma;
    const int orig_m = tp.selected_m;
    const bool strong = sg.strong_upgrade != 0;

    bool is_lin = true;
    for (int i = 1; i < k_block_tokens; ++i) {
        if (tp.parent[i] != i - 1) is_lin = false;
    }
    if (!is_lin && !strong) return false;

    int d_len = 0;
    int cur = 0;
    while (d_len < k_gamma) {
        int child = -1;
        for (int j = cur + 1; j < k_block_tokens; ++j) {
            if (tp.parent[j] == cur) {
                child = j;
                break;
            }
        }
        if (child < 0) break;
        d_chain[d_len++] = tp.tokens[child];
        cur = child;
    }

    int target_m = orig_m;
    if (strong) {
        if (avail >= 4) target_m = 8;
        else if (avail >= 2 && target_m < 4) target_m = 4;
    }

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

    if (!strong || target_m < 4) return false;

    const int free_slots = (target_m - 1) - g;
    if (g >= d_len) {
        const int s_keep = (avail - g) < free_slots ? (avail - g) : free_slots;
        if (s_keep <= 0) return false;
        tp.mask[0] = 1u;
        tp.pos_delta[0] = 0;
        tp.parent[0] = -1;
        tp.reach_prob[0] = 1.0f;
        int idx = 1;
        for (int k = 0; k < g; ++k, ++idx) {
            tp.tokens[idx] = d_chain[k];
            tp.parent[idx] = static_cast<int8_t>(idx - 1);
            tp.pos_delta[idx] = static_cast<int8_t>(k + 1);
            tp.mask[idx] = static_cast<uint8_t>((1u << (idx + 1)) - 1u);
        }
        for (int k = 0; k < s_keep; ++k, ++idx) {
            tp.tokens[idx] = sg.tokens[g + k];
            tp.parent[idx] = static_cast<int8_t>(idx - 1);
            tp.pos_delta[idx] = static_cast<int8_t>(g + 1 + k);
            tp.mask[idx] = static_cast<uint8_t>((1u << (idx + 1)) - 1u);
            tp.reach_prob[idx] = 0.85f;
        }
        for (; idx < k_block_tokens; ++idx) {
            tp.parent[idx] = static_cast<int8_t>(idx - 1);
            tp.pos_delta[idx] = static_cast<int8_t>(tp.pos_delta[idx - 1] + 1);
            tp.mask[idx] = static_cast<uint8_t>(tp.mask[idx - 1] | (1u << idx));
        }
        tp.selected_m = target_m;
        tp.is_tree = 0;
        return true;
    }

    if (free_slots < 2) return false;

    const int cap = (orig_m <= 2) ? 1 : ((orig_m <= 4) ? (3 - g) : (4 - g));
    int d_want = cap > 1 ? cap : 1;
    if (d_want > d_len - g) d_want = d_len - g;
    if (d_want < 1) d_want = 1;
    if (d_want >= free_slots) d_want = free_slots - 1;

    int s_keep = avail - g;
    if (s_keep > free_slots - d_want) s_keep = free_slots - d_want;
    if (s_keep <= 0) return false;
    int d_keep = free_slots - s_keep;
    if (d_keep > d_len - g) d_keep = d_len - g;

    tp.mask[0] = 1u;
    tp.pos_delta[0] = 0;
    tp.parent[0] = -1;
    tp.reach_prob[0] = 1.0f;

    int idx = 1;
    for (int k = 0; k < g + d_keep; ++k, ++idx) {
        tp.tokens[idx] = d_chain[k];
        tp.parent[idx] = static_cast<int8_t>(idx - 1);
        tp.pos_delta[idx] = static_cast<int8_t>(k + 1);
        tp.mask[idx] = static_cast<uint8_t>((1u << (idx + 1)) - 1u);
    }
    for (int k = 0; k < s_keep; ++k, ++idx) {
        const int par = (k == 0) ? g : (idx - 1);
        tp.tokens[idx] = sg.tokens[g + k];
        tp.parent[idx] = static_cast<int8_t>(par);
        tp.pos_delta[idx] = static_cast<int8_t>(g + 1 + k);
        tp.mask[idx] = static_cast<uint8_t>(tp.mask[par] | (1u << idx));
        tp.reach_prob[idx] = 0.85f;
    }
    for (; idx < k_block_tokens; ++idx) {
        tp.parent[idx] = static_cast<int8_t>(idx - 1);
        tp.pos_delta[idx] = static_cast<int8_t>(tp.pos_delta[idx - 1] + 1);
        tp.mask[idx] = static_cast<uint8_t>(tp.mask[idx - 1] | (1u << idx));
    }
    tp.selected_m = target_m;
    tp.is_tree = 1;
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

constexpr std::size_t sampled_accept_workspace_floats(int vocab_elems) noexcept {
    return vocab_elems > 0
               ? static_cast<std::size_t>((vocab_elems + k_residual_span - 1) / k_residual_span)
               : 0;
}

constexpr std::size_t sampled_accept_workspace_bytes(int vocab_elems) noexcept {
    return sampled_accept_workspace_floats(vocab_elems) * sizeof(float);
}

constexpr WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths,
                                         int max_nkeys, int vocab_elems,
                                         int topk_rows = k_gamma) noexcept {
    (void)facts;
    (void)paths;
    auto align256 = [](std::size_t n) constexpr noexcept -> std::size_t {
        return n == 0 ? 0 : ((n + 255) / 256) * 256;
    };
    const int nkeys = max_nkeys > (k_window + k_block_tokens) ? max_nkeys : (k_window + k_block_tokens);
    return WorkspaceBytes{
        .scratch_bytes = align256(attention_workspace_bytes(nkeys)) +
                         align256(sampled_accept_workspace_bytes(vocab_elems)),
        .counter_bytes = align256(topk_workspace_bytes(topk_rows)),
    };
}

inline Workspace bind_workspace(void* scratch_ptr, void* counter_ptr, int max_nkeys,
                                void* blas_scratch = nullptr,
                                std::size_t blas_scratch_bytes = 0) noexcept {
    const int nkeys = max_nkeys > (k_window + k_block_tokens) ? max_nkeys : (k_window + k_block_tokens);
    const std::size_t attn_bytes = ((attention_workspace_bytes(nkeys) + 255) / 256) * 256;
    auto* base = static_cast<std::byte*>(scratch_ptr);
    return Workspace{
        .attn_scratch = reinterpret_cast<float*>(base),
        .accept_scratch = base != nullptr ? reinterpret_cast<float*>(base + attn_bytes) : nullptr,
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

void markov_step(int step, const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                 const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                 const float* part_f32, const uint64_t* picks, const int32_t* cand_row,
                 const Params* p, uint16_t* state_bf16, uint16_t* latent_bf16, Stream stream,
                 bool enable_pdl = false);

void markov_logits(int step, const void* fold_w, const float* fold_scales,
                   const uint16_t* fold_b_bf16, const float* cand_val, const int32_t* cand_idx,
                   const uint16_t* latent_bf16, const Params* p, float* cand_logits,
                   uint64_t* picks, Stream stream, bool enable_pdl = false);

void markov_finish(const int32_t* cand_idx, const float* cand_logits, const uint64_t* picks,
                   int32_t* prev_cand, float* draft_logits, int logits_stride_elems,
                   int32_t* tokens, float* confidences, float* qstats, Params* p, Stream stream,
                   bool enable_pdl = false);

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

void greedy_accept(const int32_t* target_tokens, const int32_t* draft_tokens, int num_drafts,
                   AcceptResult* out, Stream stream);

void sampled_accept(const float* target_probs, const float* draft_logits, int vocab_elems,
                    int logits_stride_elems, const int32_t* draft_tokens, int num_drafts,
                    float temperature, const float* qstats, const float* uniforms,
                    float* accept_scratch, float* residual_out, AcceptResult* out, Stream stream,
                    bool enable_pdl = false);

}  // namespace seppia::kernels::draft
