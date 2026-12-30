#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/prefill_stage.h"
#include "models/common/reclaim.h"
#include "models/qwen4/kernels.h"
#include "nn/dispatch.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "spec/suffix.h"
#include "vision/encode.h"
#include "weights/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

static_assert(seppia::kernels::dense::k_fp8_decode_strip_m ==
              kernels::k_hc_norm_down_max_tokens);

weights::ActMode gdn_out_fused_quant_kind(const weights::Dense& w, int tokens,
                                          const gpu::Facts& facts,
                                          const gpu::Paths& paths) noexcept {
    const weights::ActMode kind = nn::preferred_quant_act_kind(w, tokens, facts, paths);
    if (kind == weights::ActMode::fp8) return kind;
    if (kind == weights::ActMode::int8 && w.format == weights::QuantFormat::int8) return kind;
    return weights::ActMode::none;
}

void run_router_chunked(const __nv_bfloat16* x_bf16, int tokens, const void* w_bf16,
                        int32_t* top_idx, float* top_wts, const seppia::kernels::moe::Shape& shape,
                        const seppia::kernels::dense::Workspace& rws, bool piggyback_gate,
                        const void* gate_w_bf16, __nv_bfloat16* gate_out_bf16,
                        const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream) {
    constexpr int k_strip = seppia::kernels::dense::k_max_batch_decode_m;
    for (int off = 0; off < tokens; off += k_strip) {
        const int slice_m = std::min(k_strip, tokens - off);
        seppia::kernels::dense::router(
            {.x_bf16 = x_bf16 + static_cast<std::size_t>(off) * shape.hidden, .m = slice_m,
             .w_bf16 = w_bf16, .idx = top_idx + static_cast<std::size_t>(off) * shape.top_k,
             .wts = top_wts + static_cast<std::size_t>(off) * shape.top_k, .hidden = shape.hidden,
             .experts = shape.experts, .top_k = shape.top_k, .workspace = rws,
             .score = RouterScore::softmax,
             .extra_row_w_bf16 = piggyback_gate ? gate_w_bf16 : nullptr,
             .extra_row_out_bf16 = piggyback_gate ? (gate_out_bf16 + off) : nullptr},
            facts, paths, stream);
    }
}

seppia::kernels::dense::Fp8A16Workspace alloc_fp8_a16_ws(nn::Ctx& c, int rows, int cols, int m,
                                                 const gpu::Facts& facts,
                                                 bool pair_rows = false) {
    const std::size_t bytes =
        seppia::kernels::dense::fp8_a16_scratch_bytes(rows, cols, m, facts, pair_rows);
    if (bytes == 0) return {};
    auto ws = c.alloc_ws(bytes);
    return seppia::kernels::dense::Fp8A16Workspace{ws.data, ws.bytes};
}

seppia::kernels::dense::MxMmaWorkspace alloc_mx_mma_ws(nn::Ctx& c, int rows, int cols, int m,
                                               const gpu::Facts& facts, bool pair_rows = false) {
    const std::size_t bytes =
        seppia::kernels::dense::mx_mma_scratch_bytes(rows, cols, m, facts, pair_rows);
    if (bytes == 0) return {};
    auto ws = c.alloc_ws(bytes);
    return seppia::kernels::dense::MxMmaWorkspace{ws.data, ws.bytes};
}

bool hc_uses_norm_down_fp8(const HcWeights& hc, int tokens, int hidden, int hc_lowrank,
                           bool has_inject, bool is_prefill = false) noexcept {
    const int eff_m =
        (!is_prefill && tokens > 0 && tokens <= k_max_step_rows)
            ? std::min(tokens, kernels::k_hc_norm_down_max_tokens)
            : tokens;
    const weights::Dense& down_w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    const weights::Dense* sep_inj =
        (has_inject && !hc.has_merged_down_inject() && hc.inject.data != nullptr) ? &hc.inject
                                                                                  : nullptr;
    return kernels::supports_hc_norm_down_fp8(eff_m, hidden, hc_lowrank, down_w, sep_inj);
}

bool uses_direct_dense_path(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                            const gpu::Paths& paths) noexcept {
    return seppia::kernels::dense::supports_bf16_row1_dot(w) ||
           seppia::kernels::dense::supports_block_gemm_120a(w, tokens, facts, paths) ||
           seppia::kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           seppia::kernels::dense::supports_fp8_a16(w, tokens) || seppia::kernels::dense::supports_gemv(w, tokens);
}
bool is_par_dense_fmt(weights::QuantFormat f) noexcept {
    return f == weights::QuantFormat::fp8 || f == weights::QuantFormat::mxfp8 ||
           f == weights::QuantFormat::int8 || f == weights::QuantFormat::bf16 ||
           f == weights::QuantFormat::q5_k || f == weights::QuantFormat::q6_k ||
           f == weights::QuantFormat::q4_k || f == weights::QuantFormat::q8_0;
}

bool dense_has_fast_decode(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                           const gpu::Paths& paths) noexcept {
    return seppia::kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           seppia::kernels::dense::supports_fp8_a16(w, tokens) ||
           seppia::kernels::dense::supports_gemv(w, tokens) || seppia::kernels::dense::can_prepare_q8_1(w, tokens);
}

bool supports_fp8_a16_pair(const weights::Dense& a, const weights::Dense& b, int tokens) noexcept {
    return seppia::kernels::dense::supports_fp8_a16(a, tokens) &&
           seppia::kernels::dense::supports_fp8_a16(b, tokens) && a.rows == b.rows && a.cols == b.cols &&
           a.row_map == nullptr && b.row_map == nullptr;
}

bool fp8_no_splitk(const weights::Dense& w, int tokens, const gpu::Facts& facts) noexcept {
    return (w.format != weights::QuantFormat::fp8) ||
           (seppia::kernels::dense::fp8_a16_scratch_bytes(w.rows, w.cols, tokens, facts) == 0);
}

bool mx_no_splitk(const weights::Dense& w, int tokens, const gpu::Facts& facts,
                  const gpu::Paths& paths) noexcept {
    return !seppia::kernels::dense::supports_mx_mma(w, tokens, facts, paths) ||
           (seppia::kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, tokens, facts) == 0);
}

template <typename T>
T* row_ptr(T* base, int row, int cols) noexcept {
    return base ? (base + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols)) : nullptr;
}

std::span<const int32_t> slot_ple_prev_span(const State& st, const Weights& w, int slot_id) noexcept {
    const int n_prev = ple_prev_count(w);
    if (n_prev <= 0 || slot_id < 0 ||
        static_cast<std::size_t>(slot_id) >= st.host_slot_ple_prev.size()) {
        return {};
    }
    return {st.host_slot_ple_prev[static_cast<std::size_t>(slot_id)].data(),
            static_cast<std::size_t>(n_prev)};
}

bool wants_ple_async(const State& st, const Weights& w, int tokens) noexcept {
    return st.has_ple && st.has_ple_staging_ring() &&
           (!w.ple_uva.active() || tokens >= k_ple_async_min_tokens);
}

int advance_ple_prev(std::span<const int32_t> cur_prev, std::span<const int32_t> tokens, int n_prev,
                     int32_t* dst) noexcept {
    const int n = static_cast<int>(tokens.size());
    const int from_chunk = std::min(n_prev, n);
    const int cur_len = static_cast<int>(cur_prev.size());
    const int from_hist = std::min(n_prev - from_chunk, cur_len);
    int cnt = 0;
    for (int i = 0; i < from_hist; ++i) dst[cnt++] = cur_prev[static_cast<std::size_t>(cur_len - from_hist + i)];
    for (int i = 0; i < from_chunk; ++i) dst[cnt++] = tokens[static_cast<std::size_t>(n - from_chunk + i)];
    return cnt;
}

void* offset_bytes(void* p, int slot, int64_t stride) noexcept {
    if (p == nullptr || slot == 0 || stride == 0) return p;
    return static_cast<std::byte*>(p) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

struct QsaDims {
    int q_heads, kv_heads, head_dim, rotary_dim;
    int idx_q_heads, idx_kv_heads, idx_hd, idx_ratio, idx_budget, top_blocks;
};

QsaDims qsa_dims_of(const ModelConfig& m) noexcept {
    const int ratio = m.indexer_compress_ratio > 0 ? m.indexer_compress_ratio : k_idx_compress;
    const int budget = m.indexer_budget > 0 ? m.indexer_budget : k_idx_budget;
    return {m.q_heads,
            m.kv_heads,
            m.head_dim,
            m.effective_rotary_dim(),
            m.indexer_q_heads > 0 ? m.indexer_q_heads : k_idx_q_heads,
            m.indexer_kv_heads > 0 ? m.indexer_kv_heads : k_idx_kv_heads,
            m.indexer_head_dim > 0 ? m.indexer_head_dim : k_idx_head_dim,
            ratio,
            budget,
            budget / ratio};
}

struct SlotKvViews {
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    float* qsa_tail = nullptr;
};

SlotKvViews slot_kv_views(const State& st, int full_idx, int slot_id) noexcept {
    const auto fi = static_cast<std::size_t>(full_idx);
    const auto sink_s = static_cast<int64_t>(st.kv.sink_slot_stride_bytes);
    const auto win_s = static_cast<int64_t>(st.kv.win_slot_stride_bytes);
    return {offset_bytes(st.kv.k_sink_ptrs[fi], slot_id, sink_s),
            offset_bytes(st.kv.v_sink_ptrs[fi], slot_id, sink_s),
            offset_bytes(st.kv.k_win_ptrs[fi], slot_id, win_s),
            offset_bytes(st.kv.v_win_ptrs[fi], slot_id, win_s),
            st.qsa_k_tail[full_idx]
                ? (st.qsa_k_tail[full_idx] +
                   static_cast<std::size_t>(slot_id) *
                       static_cast<std::size_t>(st.qsa_tail_slot_stride))
                : nullptr};
}

float* gdn_conv_slot_ptr(const State& st, std::size_t gi, int slot_id) noexcept {
    if (gi >= st.gdn_conv[0].size()) return nullptr;
    return st.gdn_conv[0][gi] +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(st.gdn_conv_slot_stride);
}

float* gdn_rec_slot_ptr(const State& st, std::size_t gi, int slot_id) noexcept {
    if (gi >= st.gdn_rec.size()) return nullptr;
    return st.gdn_rec[gi] +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(st.gdn_rec_slot_stride);
}

constexpr int k_min_qsa_sel_slice = 16;

std::size_t qsa_select_ws_bytes(int tokens, int blocks, std::size_t l2_bytes = 0) noexcept {
    const std::size_t cap_bytes =
        l2_bytes > 0 ? std::clamp(l2_bytes, std::size_t{32} << 20, std::size_t{128} << 20)
                     : (std::size_t{64} << 20);
    const std::size_t full_b = seppia::kernels::attn::qsa_index_select_scratch_bytes(tokens, blocks);
    const std::size_t min_b =
        seppia::kernels::attn::qsa_index_select_scratch_bytes(std::min(tokens, k_min_qsa_sel_slice), blocks);
    return std::max(min_b, std::min(full_b, cap_bytes));
}

float* prefill_logit_dst(const State& st, int slot_id, int vocab) noexcept {
    if (st.dev_batch_logits != nullptr && slot_id < st.batch_logits_rows) {
        return st.dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(vocab);
    }
    return st.dev_logits;
}

template <typename T>
void zero_pad_tail(T* ptr, int valid_rows, int pad_rows, int cols, cudaStream_t stream) {
    if (pad_rows <= valid_rows) return;
    CUDA_CHECK(cudaMemsetAsync(row_ptr(ptr, valid_rows, cols), 0,
                               static_cast<std::size_t>(pad_rows - valid_rows) *
                                   static_cast<std::size_t>(cols) * sizeof(T),
                               stream));
}

struct PrefillEncodedImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

struct QsaProjViews {
    const __nv_bfloat16* qg = nullptr;
    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    const __nv_bfloat16* idx_src = nullptr;
    int qg_row_stride = 0;
    int k_src_stride = 0;
    int v_src_stride = 0;
    int idx_src_stride = 0;
    bool need_split_qkv = false;
    bool copy_k_idx = false;
};

void qsa_prep_qkv(nn::Ctx& c, const LayerWeights& lw, const ModelConfig& model, const QsaDims& d,
                  const QsaProjViews& v, const __nv_bfloat16* qg_in, const __nv_bfloat16* k_in,
                  const __nv_bfloat16* v_in, __nv_bfloat16* q_dst, __nv_bfloat16* k_dst,
                  __nv_bfloat16* v_dst, int m_tok, int64_t rope_pos0, const int64_t* pos_dev,
                  const int32_t* mrope_in, const int8_t* tree_depth) {
    if (d.head_dim <= 256) {
        kernels::qsa_qkv_prep_bf16(
            qg_in, v.qg_row_stride, k_in, v.k_src_stride, v_in, v.v_src_stride, lw.qsa.q_norm,
            lw.qsa.k_norm, q_dst, k_dst, v_dst, m_tok, d.q_heads, d.kv_heads, d.head_dim,
            d.rotary_dim, model.rms_norm_eps, model.rope_theta, pos_dev ? int64_t{0} : rope_pos0,
            pos_dev ? (pos_dev + 1) : nullptr, mrope_in == nullptr, c.stream, tree_depth);
        if (mrope_in != nullptr) {
            kernels::apply_imrope_neox_bf16(q_dst, k_dst, mrope_in, m_tok, d.q_heads, d.kv_heads,
                                               d.head_dim, d.rotary_dim, model.rope_theta,
                                               c.stream);
        }
        return;
    }
    const int qg_dim = d.q_heads * d.head_dim * 2;
    const int kv_dim = d.kv_heads * d.head_dim;
    if (v.need_split_qkv) {
        auto split_sc = c.scope();
        auto qg_tmp = c.alloc<__nv_bfloat16>(m_tok, qg_dim);
        kernels::split_qkv_bf16(qg_in, qg_tmp.data, k_dst, v_dst, m_tok, qg_dim, kv_dim, kv_dim,
                                   c.stream);
        kernels::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q_dst, m_tok, d.q_heads,
                                      d.head_dim, model.rms_norm_eps, c.stream);
    } else {
        kernels::q_extract_rmsnorm(qg_in, lw.qsa.q_norm, q_dst, m_tok, d.q_heads, d.head_dim,
                                      model.rms_norm_eps, c.stream);
    }
    seppia::kernels::norm::rms_norm(k_dst, lw.qsa.k_norm, m_tok * d.kv_heads, d.head_dim,
                            model.rms_norm_eps, k_dst, c.stream);
    if (mrope_in != nullptr) {
        kernels::apply_imrope_neox_bf16(q_dst, k_dst, mrope_in, m_tok, d.q_heads, d.kv_heads,
                                           d.head_dim, d.rotary_dim, model.rope_theta, c.stream);
        return;
    }
    seppia::kernels::rope::apply_neox(
        {.q = q_dst, .k = k_dst, .tokens = m_tok, .q_heads = d.q_heads, .kv_heads = d.kv_heads,
         .pos_offset = pos_dev ? int64_t{0} : rope_pos0, .positions = pos_dev ? (pos_dev + 1) : nullptr,
         .params = {.theta = model.rope_theta, .head_dim = d.head_dim, .rotary_dim = d.rotary_dim}},
        c.stream);
}

void qsa_prep_idx(nn::Ctx& c, const LayerWeights& lw, const ModelConfig& model, const QsaDims& d,
                  const QsaProjViews& v, const __nv_bfloat16* idx_in, __nv_bfloat16* q_idx_dst,
                  __nv_bfloat16* k_idx_dst, int m_tok, int start_pos, const int64_t* pos_dev,
                  bool use_sparse_tok, const int8_t* tree_depth) {
    if (d.idx_hd <= 128) {
        if (use_sparse_tok || v.copy_k_idx) {
            kernels::qsa_idx_prep_bf16(
                idx_in, v.idx_src_stride, lw.qsa.idx_q_norm, use_sparse_tok ? q_idx_dst : nullptr,
                v.copy_k_idx ? k_idx_dst : nullptr, m_tok, d.idx_q_heads, d.idx_kv_heads, d.idx_hd,
                d.rotary_dim, model.rms_norm_eps, model.rope_theta, pos_dev ? 0 : start_pos,
                pos_dev, use_sparse_tok, v.copy_k_idx, c.stream, tree_depth);
        }
        return;
    }
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    if (v.copy_k_idx) {
        auto split_sc = c.scope();
        __nv_bfloat16* const q_tmp =
            use_sparse_tok ? q_idx_dst : c.alloc<__nv_bfloat16>(m_tok, idx_q_dim).data;
        kernels::split_cols_bf16(idx_in, q_tmp, k_idx_dst, m_tok, idx_q_dim, idx_k_dim,
                                    c.stream);
    }
    if (use_sparse_tok) {
        seppia::kernels::norm::rms_norm(q_idx_dst, lw.qsa.idx_q_norm, m_tok * d.idx_q_heads, d.idx_hd,
                                model.rms_norm_eps, q_idx_dst, c.stream);
        seppia::kernels::rope::apply_neox(
            {.q = q_idx_dst, .tokens = m_tok, .q_heads = d.idx_q_heads,
             .pos_offset = pos_dev ? 0 : start_pos, .positions = pos_dev,
             .params = {.theta = model.rope_theta, .head_dim = d.idx_hd,
                        .rotary_dim = d.rotary_dim}},
            c.stream);
    }
}

void qsa_pack_and_append(State& st, const LayerWeights& lw, const ModelConfig& model,
                         const QsaDims& d, const seppia::kernels::attn::GqaShape& shape, int full_idx,
                         const SlotKvViews& kv, const __nv_bfloat16* k, const __nv_bfloat16* v,
                         const __nv_bfloat16* k_idx, int tokens, int pos0, const int64_t* pos_dev,
                         const int32_t* block_table, bool stash_k_idx, bool skip_append,
                         bool paged_prefill_api, Stream stream, int slot_id = 0,
                         const seppia::kernels::TreeSpec* tree_spec = nullptr) {
    const auto fi = static_cast<std::size_t>(full_idx);
    auto* const k_pool = static_cast<uint8_t*>(st.kv.index_ptrs[fi]);
    if (paged_prefill_api ||
        (st.kv.resident.is_active() && block_table != nullptr && pos_dev == nullptr)) {
        if (st.kv.resident.is_active() && tokens > seppia::kernels::attn::k_kv_page_tokens) {
            st.kv.resident.prefill_pack_and_d2h(
                full_idx, st.kv.format, shape, k, v, tokens, pos0, block_table,
                st.slots.host_slot_pages[static_cast<std::size_t>(slot_id)], st.kv.k_ptrs[fi],
                st.kv.v_ptrs[fi], st.kv.aux_ptrs[fi], stream);
        } else {
            seppia::kernels::attn::GqaPackKvPaged pk{
                .format = st.kv.format, .k = k, .v = v, .tokens = tokens, .pos0 = pos0,
                .block_table = block_table, .max_pages = st.slots.max_pages_per_slot,
                .k_cache = st.kv.k_ptrs[fi], .v_cache = st.kv.v_ptrs[fi],
                .aux_cache = st.kv.aux_ptrs[fi],
                .k_page_stride_bytes = static_cast<int64_t>(st.kv.k_page_bytes),
                .v_page_stride_bytes = static_cast<int64_t>(st.kv.v_page_bytes),
                .aux_page_stride_bytes = static_cast<int64_t>(st.kv.aux_page_bytes),
                .k_sink = kv.k_sink, .v_sink = kv.v_sink, .k_win = kv.k_win, .v_win = kv.v_win,
                .shape = shape};
            if (st.kv.resident.is_active()) st.kv.resident.fill_pack_fields(full_idx, pk);
            seppia::kernels::attn::gqa_pack_kv_paged(pk, stream);
        }
        if (!skip_append) {
            seppia::kernels::attn::qsa_index_append_paged(
                {.k_raw = k_idx, .k_norm_weight = lw.qsa.idx_k_norm, .norm_eps = model.rms_norm_eps,
                 .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta, .head_dim = d.idx_hd,
                 .compress_ratio = d.idx_ratio, .tokens = tokens, .pos0 = pos0,
                 .block_table = block_table, .max_pages = st.slots.max_pages_per_slot,
                 .k_raw_tail = kv.qsa_tail, .k_pool_fp8 = k_pool, .save_tail = !stash_k_idx},
                stream);
        }
        return;
    }

    SEPPIA_CHECK(!st.kv.resident.is_active(),
                 "qwen4::qsa_pack_and_append: kv_resident requires paged block_table");
    const seppia::kernels::attn::GqaPackKv pk{
        .format = st.kv.format, .k = k, .v = v, .tokens = tokens,
        .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
        .k_cache = st.kv.k_ptrs[fi], .v_cache = st.kv.v_ptrs[fi],
        .aux_cache = st.kv.aux_ptrs[fi], .k_sink = kv.k_sink, .v_sink = kv.v_sink,
        .k_win = kv.k_win, .v_win = kv.v_win,
        .block_table = block_table, .max_pages = st.slots.max_pages_per_slot, .shape = shape};
    if (skip_append) {
        seppia::kernels::attn::gqa_pack_kv(pk, stream);
        return;
    }
    seppia::kernels::attn::gqa_pack_and_index_append(
        pk,
        {.k_raw = k_idx, .k_norm_weight = lw.qsa.idx_k_norm, .norm_eps = model.rms_norm_eps,
         .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta, .head_dim = d.idx_hd,
         .compress_ratio = d.idx_ratio, .tokens = tokens,
         .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
         .k_raw_tail = kv.qsa_tail, .k_pool_fp8 = k_pool,
         .save_tail = !stash_k_idx, .block_table = block_table,
         .max_pages = st.slots.max_pages_per_slot, .tree_spec = tree_spec},
        stream);
}

void qsa_select_blocks(const State& st, const QsaDims& d, int full_idx, const __nv_bfloat16* q_idx,
                       int m, int pos0, const int64_t* pos_dev, int max_blocks,
                       const nn::Workspace& ws, int32_t* sel_blocks, int32_t* sel_counts,
                       bool tree_mode, bool sort_output, const int32_t* block_table,
                       Stream stream, const seppia::kernels::TreeSpec* tree_spec = nullptr) {
    seppia::kernels::attn::qsa_index_select(
        {.q_idx = q_idx,
         .k_pool_fp8 = static_cast<uint8_t*>(st.kv.index_ptrs[static_cast<std::size_t>(full_idx)]),
         .m = m, .q_heads = d.idx_q_heads, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
         .budget_tokens = d.idx_budget, .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev,
         .max_blocks = max_blocks, .scratch = ws.data, .scratch_bytes = ws.bytes,
         .selected_blocks = sel_blocks, .selected_counts = sel_counts,
         .tree_mode = tree_mode, .sort_output = sort_output,
         .block_table = block_table, .max_pages = st.slots.max_pages_per_slot,
         .tree_spec = tree_spec},
        stream);
}

template <class AppendArgs>
void fill_qsa_append_layers(AppendArgs& dst, const State& st, const Weights& w,
                            const ModelConfig& model) noexcept {
    const int full_iv = eff_full_interval(model);
    for (int il = 0; il < model.num_layers; ++il) {
        const LayerWeights& lw = w.layers[static_cast<std::size_t>(il)];
        if (!lw.full_attn) continue;
        const int f = full_attn_index(il, full_iv);
        const auto fi = static_cast<std::size_t>(f);
        dst.k_raw[f] = st.qsa_k_idx_stash[fi];
        dst.k_norm_weight[f] = lw.qsa.idx_k_norm;
        dst.k_pool_fp8[f] = static_cast<uint8_t*>(st.kv.index_ptrs[fi]);
    }
}

void emit_solo_deferred_commit(const State& st, const Weights& w, const ModelConfig& model,
                               int num_taps, int keep_tokens, int round_pos,
                               const int64_t* pos_dev, const int32_t* tokens_dev,
                               const seppia::kernels::TreeCommit* tc_dev, bool compact_taps,
                               uint16_t* taps_ptr, bool compact_kv, const int32_t* block_table,
                               Stream stream) {
    if (compact_taps && taps_ptr != nullptr && tc_dev != nullptr) {
        kernels::compact_rows_u16(taps_ptr, num_taps * model.hidden, tc_dev, stream);
    }
    if (st.has_ple && st.ple_conv_in_stash != nullptr) {
        kernels::ple_dilated_conv1d_commit(st.ple_conv_in_stash, st.ple_conv,
                                              eff_hc_count(model) * model.hidden, tc_dev,
                                              tc_dev != nullptr ? 0 : keep_tokens, stream);
    }
    if (st.kv.num_layers <= 0) return;

    const int n_full = st.kv.num_layers;
    if (compact_kv && tc_dev != nullptr) {
        spec::commit_gqa_solo(st.kv.gqa_commit_target(st.seal_kv_stash, gqa_shape_of(model)),
                              round_pos, pos_dev, 0, true, false, tc_dev, block_table,
                              st.slots.max_pages_per_slot, stream);
    }

    const QsaDims d = qsa_dims_of(model);
    if (compact_kv && tc_dev != nullptr && st.dev_qsa_k_idx_ptrs != nullptr) {
        kernels::compact_batch_rows_u16(st.dev_qsa_k_idx_ptrs, n_full, d.idx_kv_heads * d.idx_hd,
                                           tc_dev, stream);
    }
    seppia::kernels::attn::QsaIndexAppendBatch batch{
        .layers = n_full, .norm_eps = model.rms_norm_eps, .rotary_dim = d.rotary_dim,
        .rope_theta = model.rope_theta, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
        .tokens = keep_tokens, .pos0 = round_pos, .pos_dev = pos_dev, .tokens_dev = tokens_dev,
        .block_table = block_table, .max_pages = st.slots.max_pages_per_slot};
    fill_qsa_append_layers(batch, st, w, model);
    std::copy_n(st.qsa_k_tail, n_full, batch.k_raw_tail);
    seppia::kernels::attn::qsa_index_append_batch(batch, stream);
}

void emit_batch_deferred_commit(const State& st, const Weights& w, const ModelConfig& model,
                                const seppia::kernels::SlotInput* slots_dev, const int32_t* accepted_dev,
                                const seppia::kernels::SlotTreeCommit* slot_commits_dev, int capture_slots,
                                Stream stream) {
    if (st.has_ple && st.ple_conv_in_stash != nullptr) {
        kernels::ple_dilated_conv1d_commit_slots(
            st.ple_conv_in_stash, st.ple_conv, st.ple_conv_slot_stride,
            eff_hc_count(model) * model.hidden, slots_dev, accepted_dev, capture_slots, stream,
            slot_commits_dev);
    }
    if (st.kv.num_layers <= 0) return;

    const int n_full = st.kv.num_layers;
    const QsaDims d = qsa_dims_of(model);
    seppia::kernels::attn::QsaIndexAppendSlots append_args{
        .layers = n_full, .tail_slot_stride_elems = st.qsa_tail_slot_stride,
        .block_tables = st.slots.dev_block_tables,
        .max_pages_per_slot = st.slots.max_pages_per_slot,
        .slots_dev = slots_dev, .slot_accepted_dev = accepted_dev,
        .slot_commits_dev = slot_commits_dev, .bucket_slots = capture_slots,
        .norm_eps = model.rms_norm_eps, .rotary_dim = d.rotary_dim, .rope_theta = model.rope_theta,
        .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio};
    fill_qsa_append_layers(append_args, st, w, model);
    std::copy_n(st.qsa_k_tail, n_full, append_args.k_raw_tail_base);
    seppia::kernels::attn::qsa_index_append_slots(append_args, stream);

    static_assert(nn::k_max_spec_verify_rows <= kv::k_seal_max_commit_rows);
    spec::commit_gqa_batch(st.kv.gqa_commit_target(st.seal_kv_stash, gqa_shape_of(model)),
                           slots_dev, accepted_dev, slot_commits_dev, capture_slots,
                           slot_commits_dev != nullptr, st.slots.dev_block_tables,
                           st.slots.max_pages_per_slot, stream);
}

seppia::kernels::gdn::DeferredConvBufs make_gdn_deferred_banks(const State& st, int gdn_idx,
                                                    const seppia::kernels::gdn::Shape& shape,
                                                    bool is_batch) noexcept {
    seppia::kernels::gdn::DeferredConvBufs banks{};
    const auto gi = static_cast<std::size_t>(gdn_idx);
    banks.qkv_stride = shape.qkv_dim();
    banks.ba_stride = shape.v_heads;
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        if (gi < st.gdn_conv[bu].size()) banks.conv_state[bank] = st.gdn_conv[bu][gi];
        if (gi < st.gdn_qkv_stash[bu].size()) {
            banks.qkv_conv[bank] = st.gdn_qkv_stash[bu][gi];
            banks.conv_in[bank] = st.gdn_conv_in_stash[bu][gi];
            banks.a[bank] = st.gdn_a_stash[bu][gi];
            banks.b[bank] = st.gdn_b_stash[bu][gi];
        }
    }
    if (st.step_in_dev != nullptr) {
        banks.cur_bank_dev = &st.step_in_dev->cur_gdn_bank;
        if (is_batch) {
            banks.prev_slot_offsets = st.step_in_dev->prev_slot_offsets;
            banks.prev_slot_accepted = st.step_in_dev->prev_slot_accepted;
            banks.prev_slot_commits = st.step_in_dev->prev_slot_commits;
        } else {
            banks.prev_tree_commit = &st.step_in_dev->prev_tree_commit;
        }
    }
    return banks;
}

void upload_slot_ple_prev(State& st, const Weights& w, int slot_id, Stream stream) {
    const auto src = slot_ple_prev_span(st, w, slot_id);
    if (src.empty() || st.step_in_dev == nullptr) return;
    st.ple_prev_ring.upload(st.step_in_dev->ple_prev, src, stream);
}

void reset_slot_prefill_state(State& st, int slot_id, int start_pos) noexcept {
    if (start_pos != 0) return;
    if (static_cast<std::size_t>(slot_id) < st.host_slot_ple_prev.size()) {
        st.host_slot_ple_prev[static_cast<std::size_t>(slot_id)].fill(-1);
    }
    if (slot_id >= 0 && slot_id < k_max_total_slots) {
        st.rope_pos_delta[static_cast<std::size_t>(slot_id)] = 0;
    }
}

const int32_t* slot_block_table_ptr(const State& st, int slot_id, bool paged) noexcept {
    if (!paged || st.slots.dev_block_tables == nullptr || st.slots.max_pages_per_slot <= 0) {
        return nullptr;
    }
    return row_ptr(st.slots.dev_block_tables, slot_id, st.slots.max_pages_per_slot);
}

seppia::kernels::attn::GqaPackKvSlots make_gqa_pack_slots(
    const State& st, const seppia::kernels::attn::GqaShape& shape, int full_idx,
    const __nv_bfloat16* k, const __nv_bfloat16* v, const seppia::kernels::SlotInput* slots_dev,
    int bucket_slots, int max_rows, void* seal_stash) noexcept {
    const auto fi = static_cast<std::size_t>(full_idx);
    return {
        .format = st.kv.format,
        .k = k,
        .v = v,
        .slots_dev = slots_dev,
        .bucket_slots = bucket_slots,
        .max_rows = max_rows,
        .block_tables = st.slots.dev_block_tables,
        .max_pages_per_slot = st.slots.max_pages_per_slot,
        .k_cache = st.kv.k_ptrs[fi],
        .v_cache = st.kv.v_ptrs[fi],
        .aux_cache = st.kv.aux_ptrs[fi],
        .k_page_stride_bytes = static_cast<int64_t>(st.kv.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(st.kv.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(st.kv.aux_page_bytes),
        .k_sink_base = st.kv.k_sink_ptrs[fi],
        .v_sink_base = st.kv.v_sink_ptrs[fi],
        .sink_slot_stride_bytes = static_cast<int64_t>(st.kv.sink_slot_stride_bytes),
        .k_win_base = st.kv.k_win_ptrs[fi],
        .v_win_base = st.kv.v_win_ptrs[fi],
        .win_slot_stride_bytes = static_cast<int64_t>(st.kv.win_slot_stride_bytes),
        .seal_kv_stash = seal_stash,
        .shape = shape,
    };
}

seppia::kernels::attn::GqaDecodePaged make_gqa_decode_paged(
    const State& st, const QsaDims& d, const seppia::kernels::attn::GqaShape& shape, int full_idx,
    const QsaProjViews& proj, const __nv_bfloat16* q, const seppia::kernels::SlotInput* slots_dev,
    const seppia::kernels::TreeSpec* slot_trees, int bucket_slots, int tokens,
    const int32_t* sel_blocks, const nn::Workspace& dec_ws, __nv_bfloat16* attn_out,
    int32_t* q8_qs, float* q8_ds, void* seal_stash, int sms, bool with_resident) noexcept {
    const auto fi = static_cast<std::size_t>(full_idx);
    const bool res_on = with_resident && st.kv.resident.is_active();
    return {
        .q = q,
        .gate = proj.qg ? (proj.qg + d.head_dim) : nullptr,
        .gate_head_stride = 2 * d.head_dim,
        .gate_row_stride = proj.qg_row_stride,
        .format = st.kv.format,
        .k_cache = st.kv.k_ptrs[fi],
        .v_cache = st.kv.v_ptrs[fi],
        .aux_cache = st.kv.aux_ptrs[fi],
        .k_page_stride_bytes = static_cast<int64_t>(st.kv.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(st.kv.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(st.kv.aux_page_bytes),
        .k_sink_base = st.kv.k_sink_ptrs[fi],
        .v_sink_base = st.kv.v_sink_ptrs[fi],
        .sink_slot_stride_bytes = static_cast<int64_t>(st.kv.sink_slot_stride_bytes),
        .k_win_base = st.kv.k_win_ptrs[fi],
        .v_win_base = st.kv.v_win_ptrs[fi],
        .win_slot_stride_bytes = static_cast<int64_t>(st.kv.win_slot_stride_bytes),
        .seal_kv_stash = seal_stash,
        .block_tables = st.slots.dev_block_tables,
        .max_pages_per_slot = st.slots.max_pages_per_slot,
        .slots_dev = slots_dev,
        .slot_trees = slot_trees,
        .bucket_slots = bucket_slots,
        .max_rows = tokens,
        .max_slot_m = 0,
        .selected_blocks = sel_blocks,
        .top_blocks = sel_blocks != nullptr ? d.top_blocks : 0,
        .compress_ratio = d.idx_ratio,
        .budget_tokens = d.idx_budget,
        .read_only_verify = true,
        .scratch = dec_ws.data,
        .scratch_bytes = dec_ws.bytes,
        .out = attn_out,
        .q8_qs = q8_qs,
        .q8_ds = q8_ds,
        .shape = shape,
        .sms = sms,
        .res_table = res_on ? st.kv.resident.res_table(full_idx) : nullptr,
        .res_table_pages = res_on ? st.kv.resident.max_pages() : 0,
    };
}

bool qsa_run_batch_decode(nn::Ctx& c, State& st, const LayerWeights& lw,
                          const ModelConfig& model, const QsaDims& d,
                          const seppia::kernels::attn::GqaShape& shape, int full_idx,
                          const QsaProjViews& proj, const BatchStepSlots& bs, int tokens,
                          bool any_sparse, cuda::StreamFork* idx_fork, int sms, __nv_bfloat16* q,
                          __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* q_idx,
                          __nv_bfloat16* k_idx, __nv_bfloat16* attn_out, int32_t* q8_qs,
                          float* q8_ds) {
    const auto fi = static_cast<std::size_t>(full_idx);
    const bool use_sparse = any_sparse && d.top_blocks > 0;
    const bool alloc_sel = (any_sparse || c.is_measuring()) && d.top_blocks > 0;
    auto sel_blocks = alloc_sel ? c.alloc<int32_t>(tokens, d.top_blocks) : nn::Tensor<int32_t>{};
    auto sel_ws = alloc_sel ? c.alloc_ws(seppia::kernels::attn::qsa_index_select_slots_scratch_bytes(
                                  tokens, st.max_qsa_blocks))
                            : nn::Workspace{};
    auto dec_ws = c.alloc_ws(seppia::kernels::attn::gqa_decode_paged_scratch_bytes(tokens, shape));
    if (c.is_measuring()) return false;

    const bool direct_kv =
        !kv::is_sealed(st.kv.format) && d.head_dim <= 256 && !st.kv.resident.is_active();
    const kernels::QsaDirectKvStore kv_store{
        .k_cache = st.kv.k_ptrs[fi], .v_cache = st.kv.v_ptrs[fi],
        .aux_cache = st.kv.aux_ptrs[fi], .kv_fmt = st.kv.format,
        .block_tables = st.slots.dev_block_tables,
        .max_pages_per_slot = st.slots.max_pages_per_slot,
        .k_page_stride_bytes = static_cast<int64_t>(st.kv.k_page_bytes),
        .v_page_stride_bytes = static_cast<int64_t>(st.kv.v_page_bytes),
        .aux_page_stride_bytes = static_cast<int64_t>(st.kv.aux_page_bytes)};
    kernels::qsa_qkv_prep_slots_bf16(
        proj.qg, proj.qg_row_stride, proj.k_src, proj.k_src_stride, proj.v_src, proj.v_src_stride,
        lw.qsa.q_norm, lw.qsa.k_norm, q, k, v, bs.slots_dev, bs.bucket_slots, tokens, d.q_heads,
        d.kv_heads, d.head_dim, d.rotary_dim, model.rms_norm_eps, model.rope_theta, true, c.stream,
        direct_kv ? &kv_store : nullptr, bs.slot_trees_dev, bs.slot_rope_deltas_dev);
    if (idx_fork != nullptr) idx_fork->join();
    if (any_sparse || proj.copy_k_idx) {
        kernels::qsa_idx_prep_slots_bf16(
            proj.idx_src, proj.idx_src_stride, lw.qsa.idx_q_norm, any_sparse ? q_idx : nullptr,
            proj.copy_k_idx ? k_idx : nullptr, bs.slots_dev, bs.bucket_slots, tokens, d.idx_q_heads,
            d.idx_kv_heads, d.idx_hd, d.rotary_dim, model.rms_norm_eps, model.rope_theta,
            any_sparse, proj.copy_k_idx, c.stream, bs.slot_trees_dev);
    }
    void* const seal_stash = kv::is_sealed(st.kv.format) ? st.seal_kv_stash[fi] : nullptr;
    if (!direct_kv) {
        auto pk = make_gqa_pack_slots(st, shape, full_idx, k, v, bs.slots_dev, bs.bucket_slots,
                                      tokens, seal_stash);
        if (st.kv.resident.is_active()) st.kv.resident.fill_pack_fields(full_idx, pk);
        seppia::kernels::attn::gqa_pack_kv_slots(pk, c.stream);
    }
    if (use_sparse) {
        seppia::kernels::attn::qsa_index_select_slots(
            {.q_idx = q_idx, .k_pool_fp8 = static_cast<uint8_t*>(st.kv.index_ptrs[fi]),
             .block_tables = st.slots.dev_block_tables,
             .max_pages_per_slot = st.slots.max_pages_per_slot,
             .slots_dev = bs.slots_dev, .bucket_slots = bs.bucket_slots, .max_rows = tokens,
             .q_heads = d.idx_q_heads, .head_dim = d.idx_hd, .compress_ratio = d.idx_ratio,
             .budget_tokens = d.idx_budget, .max_blocks = st.max_qsa_blocks,
             .read_only_verify = true, .scratch = sel_ws.data, .scratch_bytes = sel_ws.bytes,
             .selected_blocks = sel_blocks.data, .selected_counts = nullptr, .sort_output = false,
             .slot_trees = bs.slot_trees_dev},
            c.stream);
    }
    if (st.kv.resident.is_active()) {
        st.kv.resident.resolve_and_copy(
            full_idx, bs.slots_dev, bs.bucket_slots, st.slots.dev_block_tables,
            st.slots.max_pages_per_slot, use_sparse ? sel_blocks.data : nullptr,
            use_sparse ? d.top_blocks : 0, true, st.kv.k_ptrs[fi], st.kv.v_ptrs[fi],
            st.kv.aux_ptrs[fi], c.stream);
    }
    return seppia::kernels::attn::gqa_decode_paged(
        make_gqa_decode_paged(st, d, shape, full_idx, proj, q, bs.slots_dev, bs.slot_trees_dev,
                              bs.bucket_slots, tokens, use_sparse ? sel_blocks.data : nullptr,
                              dec_ws, attn_out, q8_qs, q8_ds, seal_stash, sms, true),
        c.stream);
}

bool qsa_run_solo_seal_wide(nn::Ctx& c, const State& st, const LayerWeights& lw,
                            const ModelConfig& model, const QsaDims& d,
                            const seppia::kernels::attn::GqaShape& shape, int full_idx,
                            const QsaProjViews& proj, int tokens, int pos0, const int64_t* pos_dev,
                            const int32_t* mrope_thw, bool any_sparse, const int32_t* block_table,
                            int sms, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                            __nv_bfloat16* q_idx, __nv_bfloat16* k_idx, __nv_bfloat16* attn_out,
                            int32_t* q8_qs, float* q8_ds) {
    const auto fi = static_cast<std::size_t>(full_idx);
    const bool use_sparse = any_sparse && d.top_blocks > 0;
    const bool alloc_sel = (any_sparse || c.is_measuring()) && d.top_blocks > 0;
    auto sel_blocks = alloc_sel ? c.alloc<int32_t>(tokens, d.top_blocks) : nn::Tensor<int32_t>{};
    auto sel_ws = alloc_sel ? c.alloc_ws(seppia::kernels::attn::qsa_index_select_scratch_bytes(
                                  tokens, st.max_qsa_blocks))
                            : nn::Workspace{};
    auto dec_ws = c.alloc_ws(seppia::kernels::attn::gqa_decode_paged_scratch_bytes(tokens, shape));
    if (c.is_measuring()) return false;

    const int64_t rope_pos0 = static_cast<int64_t>(pos0) + st.rope_pos_delta[0];
    qsa_prep_qkv(c, lw, model, d, proj, proj.qg, proj.k_src, proj.v_src, q, k, v, tokens,
                 rope_pos0, pos_dev, mrope_thw, nullptr);
    qsa_prep_idx(c, lw, model, d, proj, proj.idx_src, q_idx, k_idx, tokens, pos0, pos_dev,
                 use_sparse, nullptr);

    void* const seal_stash = st.seal_kv_stash[fi];
    seppia::kernels::attn::gqa_pack_kv_slots(
        make_gqa_pack_slots(st, shape, full_idx, k, v, st.dev_flush_gdn_slots, 1, tokens,
                            seal_stash),
        c.stream);
    if (use_sparse) {
        qsa_select_blocks(st, d, full_idx, q_idx, tokens, pos0, pos_dev, st.max_qsa_blocks, sel_ws,
                          sel_blocks.data, nullptr, true, false,
                          block_table != nullptr ? block_table : st.slots.dev_block_tables,
                          c.stream);
    }
    return seppia::kernels::attn::gqa_decode_paged(
        make_gqa_decode_paged(st, d, shape, full_idx, proj, q, st.dev_flush_gdn_slots, nullptr, 1,
                              tokens, use_sparse ? sel_blocks.data : nullptr, dec_ws, attn_out,
                              q8_qs, q8_ds, seal_stash, sms, false),
        c.stream);
}

void qsa_run_prefill_slices(nn::Ctx& c, State& st, const LayerWeights& lw,
                            const ModelConfig& model, const QsaDims& d,
                            const seppia::kernels::attn::GqaShape& shape, int full_idx,
                            const QsaProjViews& proj, std::span<const PrefillSlotSlice> slices,
                            bool is_packed, int tokens, const int64_t* pos_dev,
                            const int32_t* mrope_thw, bool any_sparse, bool sparse_qsa,
                            bool has_deferred, bool stash_k_idx, const int8_t* tree_depth,
                            std::size_t l2_bytes, int cc, __nv_bfloat16* q, __nv_bfloat16* k,
                            __nv_bfloat16* v, __nv_bfloat16* q_idx, __nv_bfloat16* k_idx,
                            __nv_bfloat16* attn_out) {
    auto sel_blocks = ((any_sparse || c.is_measuring()) && d.top_blocks > 0)
                          ? c.alloc<int32_t>(tokens, d.top_blocks)
                          : nn::Tensor<int32_t>{};
    if (c.is_measuring()) {
        if (d.top_blocks > 0) {
            auto sel_sc = c.scope();
            const std::size_t ws_bytes =
                (pos_dev != nullptr || tokens <= k_max_step_rows)
                    ? seppia::kernels::attn::qsa_index_select_scratch_bytes(tokens, st.max_qsa_blocks)
                    : qsa_select_ws_bytes(tokens, st.max_qsa_blocks, l2_bytes);
            (void)c.alloc_ws(ws_bytes);
        }
        {
            auto pf_sc = c.scope();
            const std::size_t pf_ws_bytes = seppia::kernels::attn::gqa_prefill_scratch_bytes(
                st.kv.format, std::max(1, std::max(st.kv.max_ctx, tokens)), shape);
            if (pf_ws_bytes > 0) (void)c.alloc_ws(pf_ws_bytes);
            if (st.kv.resident.is_active() && pos_dev == nullptr && tokens > k_max_step_rows) {
                st.kv.resident.measure_prefill_stage(full_idx, c);
            }
        }
        return;
    }
    const int q_dim = d.q_heads * d.head_dim;
    const int kv_dim = d.kv_heads * d.head_dim;
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    const __nv_bfloat16* const gate_ptr = proj.qg ? (proj.qg + d.head_dim) : nullptr;
    const int gate_hs = 2 * d.head_dim;
    const int gate_rs = proj.qg_row_stride;

    for (const PrefillSlotSlice& sl : slices) {
        const SlotKvViews kv = slot_kv_views(st, full_idx, sl.slot_id);
        const bool use_sparse_s =
            d.top_blocks > 0 &&
            (pos_dev ? sparse_qsa : (((sl.start_pos + sl.tokens) / d.idx_ratio) > d.top_blocks));
        const int64_t rope_pos0 =
            static_cast<int64_t>(sl.start_pos) +
            st.rope_pos_delta[static_cast<std::size_t>(sl.slot_id)];
        __nv_bfloat16* const q_s = row_ptr(q, sl.offset, q_dim);
        __nv_bfloat16* const k_s = row_ptr(k, sl.offset, kv_dim);
        __nv_bfloat16* const v_s = row_ptr(v, sl.offset, kv_dim);
        __nv_bfloat16* const q_idx_s = row_ptr(q_idx, sl.offset, idx_q_dim);
        __nv_bfloat16* const k_idx_s = row_ptr(k_idx, sl.offset, idx_k_dim);

        qsa_prep_qkv(c, lw, model, d, proj, row_ptr(proj.qg, sl.offset, proj.qg_row_stride),
                     row_ptr(proj.k_src, sl.offset, proj.k_src_stride),
                     row_ptr(proj.v_src, sl.offset, proj.v_src_stride), q_s, k_s, v_s, sl.tokens,
                     rope_pos0, pos_dev, is_packed ? nullptr : mrope_thw, tree_depth);
        qsa_prep_idx(c, lw, model, d, proj, row_ptr(proj.idx_src, sl.offset, proj.idx_src_stride),
                     q_idx_s, k_idx_s, sl.tokens, sl.start_pos, pos_dev, use_sparse_s, tree_depth);
        qsa_pack_and_append(st, lw, model, d, shape, full_idx, kv, k_s, v_s, k_idx_s, sl.tokens,
                            sl.start_pos, pos_dev, sl.block_table, stash_k_idx,
                            stash_k_idx && !use_sparse_s,
                            sl.block_table != nullptr && pos_dev == nullptr, c.stream, sl.slot_id);

        if (use_sparse_s) {
            auto sel_sc = c.scope();
            const int blocks_for_alloc =
                pos_dev ? st.max_qsa_blocks
                        : std::min(st.max_qsa_blocks, (sl.start_pos + sl.tokens) / d.idx_ratio);
            if (blocks_for_alloc > 0) {
                const std::size_t sel_ws_bytes =
                    (pos_dev != nullptr)
                        ? seppia::kernels::attn::qsa_index_select_scratch_bytes(sl.tokens, blocks_for_alloc)
                        : qsa_select_ws_bytes(sl.tokens, blocks_for_alloc, l2_bytes);
                auto sel_ws = c.alloc_ws(sel_ws_bytes);
                const std::size_t u16_row_bytes =
                    seppia::kernels::attn::qsa_prefill_u16_row_bytes(blocks_for_alloc);
                const std::size_t f32_row_bytes =
                    static_cast<std::size_t>(blocks_for_alloc) * sizeof(float);
                int f32_slice = sl.tokens;
                int u16_slice = 0;
                if (pos_dev == nullptr) {
                    if (f32_row_bytes > 0) {
                        const int score_fit =
                            std::clamp(static_cast<int>(sel_ws.bytes / f32_row_bytes), 1,
                                       sl.tokens);
                        if (score_fit > k_min_qsa_sel_slice) {
                            f32_slice = score_fit;
                        } else {
                            const std::size_t bytes_per_tok =
                                seppia::kernels::attn::qsa_index_select_scratch_bytes(1, blocks_for_alloc);
                            f32_slice =
                                bytes_per_tok > 0
                                    ? std::clamp(static_cast<int>(sel_ws.bytes / bytes_per_tok), 1,
                                                 sl.tokens)
                                    : sl.tokens;
                        }
                        if (f32_slice >= k_min_qsa_sel_slice && f32_slice < sl.tokens) {
                            f32_slice &= ~(k_min_qsa_sel_slice - 1);
                        }
                    }
                    if (d.idx_q_heads <= seppia::kernels::attn::k_qsa_u16_max_q_heads &&
                        d.top_blocks <= seppia::kernels::attn::k_qsa_u16_max_top_blocks &&
                        u16_row_bytes > 0) {
                        const int u16_fit =
                            std::clamp(static_cast<int>(sel_ws.bytes / u16_row_bytes), 1,
                                       sl.tokens);
                        if (u16_fit >= seppia::kernels::attn::k_qsa_u16_min_m) {
                            u16_slice = u16_fit;
                            if (u16_slice < sl.tokens) u16_slice &= ~(k_min_qsa_sel_slice - 1);
                        }
                    }
                }
                for (int sub = 0; sub < sl.tokens;) {
                    const int rem = sl.tokens - sub;
                    const int step = (u16_slice >= seppia::kernels::attn::k_qsa_u16_min_m &&
                                      rem >= seppia::kernels::attn::k_qsa_u16_min_m)
                                         ? std::min(u16_slice, rem)
                                         : std::min(f32_slice, rem);
                    qsa_select_blocks(st, d, full_idx, row_ptr(q_idx_s, sub, idx_q_dim), step,
                                      sl.start_pos + sub, pos_dev, blocks_for_alloc, sel_ws,
                                      row_ptr(sel_blocks.data, sub, d.top_blocks), nullptr, false,
                                      false, sl.block_table, c.stream);
                    sub += step;
                }
            }
        }

        const auto fi = static_cast<std::size_t>(full_idx);
        const bool direct_bf16 =
            (!has_deferred && pos_dev == nullptr && sl.start_pos == 0 && kv::is_sealed(st.kv.format));
        const bool use_paged = !direct_bf16 && sl.block_table != nullptr;
        const kv::Format pf_fmt = direct_bf16 ? kv::Format::bf16 : st.kv.format;
        const int pf_kv_len = pos_dev ? 0 : (sl.start_pos + sl.tokens);
        const int ws_kv_len = pos_dev ? std::max(1, st.kv.max_ctx) : std::max(1, pf_kv_len);
        auto pf_sc = c.scope();
        const std::size_t pf_ws_bytes =
            seppia::kernels::attn::gqa_prefill_scratch_bytes(pf_fmt, ws_kv_len, shape);
        auto pf_ws = pf_ws_bytes > 0 ? c.alloc_ws(pf_ws_bytes) : nn::Workspace{};
        const seppia::kernels::attn::GqaPrefill pf{
            .q = q_s,
            .gate = row_ptr(gate_ptr, sl.offset, gate_rs),
            .gate_head_stride = gate_hs,
            .gate_row_stride = gate_rs,
            .format = pf_fmt,
            .k_cache = direct_bf16 ? static_cast<const void*>(k_s) : st.kv.k_ptrs[fi],
            .v_cache = direct_bf16 ? static_cast<const void*>(v_s) : st.kv.v_ptrs[fi],
            .aux_cache = direct_bf16 ? nullptr : st.kv.aux_ptrs[fi],
            .k_sink = direct_bf16 ? nullptr : kv.k_sink,
            .v_sink = direct_bf16 ? nullptr : kv.v_sink,
            .k_win = direct_bf16 ? nullptr : kv.k_win,
            .v_win = direct_bf16 ? nullptr : kv.v_win,
            .tokens = sl.tokens,
            .pos0 = pos_dev ? 0 : sl.start_pos,
            .pos_dev = pos_dev,
            .kv_len = pf_kv_len,
            .selected_blocks = use_sparse_s ? sel_blocks.data : nullptr,
            .top_blocks = use_sparse_s ? d.top_blocks : 0,
            .compress_ratio = d.idx_ratio,
            .budget_tokens = d.idx_budget,
            .out = row_ptr(attn_out, sl.offset, q_dim),
            .shape = shape,
            .scratch = pf_ws.data,
            .scratch_bytes = pf_ws.bytes,
            .block_table = use_paged ? sl.block_table : nullptr,
            .max_pages = use_paged ? st.slots.max_pages_per_slot : 0,
            .k_page_stride_bytes = use_paged ? static_cast<int64_t>(st.kv.k_page_bytes) : 0,
            .v_page_stride_bytes = use_paged ? static_cast<int64_t>(st.kv.v_page_bytes) : 0,
            .aux_page_stride_bytes = use_paged ? static_cast<int64_t>(st.kv.aux_page_bytes) : 0,
            .cc = cc,
        };
        if (st.kv.resident.is_active() && use_paged && pos_dev == nullptr) {
            st.kv.resident.run_prefill(full_idx, pf, st.kv.k_ptrs[fi], st.kv.v_ptrs[fi],
                                       st.kv.aux_ptrs[fi], c, tokens > k_max_step_rows);
        } else {
            seppia::kernels::attn::gqa_prefill(pf, c.stream);
        }
    }
}

enum class HcUpPrefillMode : uint8_t { none, direct, dequant_fp8 };

HcUpPrefillMode hc_up_prefill_mode(const weights::Dense& w_up, int tokens, int hidden, int hc_count,
                                   int hc_lowrank, const gpu::Facts& facts,
                                   const gpu::Paths& paths, int mode_tokens = -1) noexcept {
    if (kernels::supports_hc_up_pre_mix_prefill(w_up, hidden, hc_count, hc_lowrank, facts)) {
        return HcUpPrefillMode::direct;
    }
    const int eff_mode_tokens = mode_tokens > 0 ? mode_tokens : tokens;
    if (!facts.has_fp8 || eff_mode_tokens <= k_max_step_rows || facts.cc_major < 8 ||
        hidden != k_hidden || hc_count != k_hc_count || hc_lowrank != k_hc_lowrank ||
        w_up.data == nullptr || w_up.rows != hc_count * hidden || w_up.cols != hc_lowrank ||
        w_up.row_map != nullptr || w_up.format == weights::QuantFormat::fp8 ||
        w_up.format == weights::QuantFormat::int8 || w_up.format == weights::QuantFormat::bf16 ||
        w_up.format == weights::QuantFormat::exl3) {
        return HcUpPrefillMode::none;
    }
    return nn::supports_fused_quant_act(w_up, eff_mode_tokens, weights::ActMode::fp8, facts, paths)
               ? HcUpPrefillMode::dequant_fp8
               : HcUpPrefillMode::none;
}

}  // namespace

HcPrefillPlan plan_hc_prefill(const HcWeights& hc, bool need_inject, int tokens, int hidden,
                              int hc_count, int hc_lowrank, const gpu::Facts& facts,
                              const gpu::Paths& paths, int mode_tokens) noexcept {
    HcPrefillPlan plan{};
    if (tokens < k_hc_prefill_min_tokens || hc.norm == nullptr ||
        !kernels::supports_hc_read_prefill(hidden, hc_count) ||
        hc_up_prefill_mode(hc.up, tokens, hidden, hc_count, hc_lowrank, facts, paths,
                           mode_tokens) == HcUpPrefillMode::none) {
        return plan;
    }
    if (hc.has_merged_down_inject()) {
        const auto d_slice = weights::slice_rows(hc.down_inject, 0, hc_lowrank);
        const auto i_slice = weights::slice_rows(hc.down_inject, hc_lowrank, hc_count);
        if (need_inject && d_slice && i_slice &&
            kernels::supports_hc_read_inject(*i_slice, hc_count, hidden)) {
            plan.down_w = *d_slice;
            plan.inj_w = *i_slice;
            plan.fuse_inject = true;
        } else {
            plan.down_w = (!need_inject && d_slice) ? *d_slice : hc.down_inject;
        }
    } else {
        plan.down_w = hc.down;
        if (need_inject && kernels::supports_hc_read_inject(hc.inject, hc_count, hidden)) {
            plan.inj_w = hc.inject;
            plan.fuse_inject = true;
        } else if (need_inject && hc.inject.data != nullptr) {
            plan.sep_inject_linear = true;
        }
    }
    if (plan.down_w.data == nullptr) return plan;
    const int eff_mode_tokens = mode_tokens > 0 ? mode_tokens : tokens;
    if (plan.down_w.format == weights::QuantFormat::fp8 &&
        eff_mode_tokens <= seppia::kernels::dense::k_fp8_a16_max_m) {
        return plan;
    }
    if (plan.sep_inject_linear) {
        plan.quant_mode = kernels::HcPrefillQuant::none;
    } else if (nn::supports_fused_quant_act(plan.down_w, eff_mode_tokens, weights::ActMode::fp8,
                                            facts, paths)) {
        plan.quant_mode = kernels::HcPrefillQuant::fp8;
    } else if (nn::supports_fused_quant_act(plan.down_w, eff_mode_tokens, weights::ActMode::int8,
                                            facts, paths)) {
        plan.quant_mode = kernels::HcPrefillQuant::int8;
    }
    plan.supported = true;
    return plan;
}

nn::Linear Model::make_linear(const weights::Dense& w, int chunk_rows,
                                     bool allow_native_wide) const noexcept {
    return {.w = w, .facts = &cfg_.facts, .paths = &cfg_.profile.precision.paths,
            .chunk_rows = chunk_rows, .allow_native_wide = allow_native_wide,
            .prefer_a16_decode = allow_native_wide};
}

nn::LmHead Model::make_lm_head() const noexcept {
    return {.w = weights_->lm_head, .facts = &cfg_.facts, .paths = &cfg_.profile.precision.paths};
}

int Model::prefill_chunk_cap() const noexcept {
    if (state_ != nullptr && state_->prefill_chunk_cap > 0) {
        return state_->prefill_chunk_cap;
    }
    int cap = std::max(1, cfg_.profile.prefill_chunk_tokens);
    if (state_ != nullptr && state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    return cap;
}

void Model::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const nn::QuantAct* prefill_act, int q8_slot,
                                            bool is_prefill) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && seppia::kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        seppia::kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream, q8_slot,
                                           c.q8_ws);
        return;
    }
    constexpr int k_q8_strip_m = seppia::kernels::dense::k_max_batch_decode_m;
    if (!is_prefill && x.rows > k_q8_strip_m &&
        seppia::kernels::dense::can_prepare_q8_1(w, k_q8_strip_m)) {
        if (c.is_measuring()) return;
        const bool needs_sum = seppia::kernels::dense::q8_1_needs_sum(w.format);
        for (int r0 = 0; r0 < x.rows; r0 += k_q8_strip_m) {
            const int cm = std::min(k_q8_strip_m, x.rows - r0);
            const __nv_bfloat16* const x_strip =
                x.data + static_cast<std::size_t>(r0) * static_cast<std::size_t>(w.cols);
            __nv_bfloat16* const y_strip =
                out.data + static_cast<std::size_t>(r0) * static_cast<std::size_t>(w.rows);
            seppia::kernels::dense::prepare_q8_1(x_strip, cm, w.cols, needs_sum, c.q8_ws, c.stream,
                                                 q8_slot);
            seppia::kernels::dense::gemv_bf16_prepared(x_strip, cm, w.cols, w, y_strip, cfg_.facts,
                                                       cfg_.profile.precision.paths, c.stream,
                                                       q8_slot, c.q8_ws);
        }
        return;
    }
    const int decode_chunk = decode_linear_chunk_rows(is_prefill, w.format, x.rows);
    make_linear(w, decode_chunk, !is_prefill)
        .forward(c, x, out, decode_chunk > 0 ? nullptr : prefill_act);
}

nn::Tensor<__nv_bfloat16> Model::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const nn::QuantAct* prefill_act, int q8_slot, bool is_prefill) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act, q8_slot, is_prefill);
    return out;
}

const float* Model::next_layer_norm_w(int layer_idx, int end_layer, bool fuse_head_norm,
                                             int tokens) const noexcept {
    const int next = layer_idx + 1;
    const bool is_layer = next < end_layer;
    const HcWeights* hc = nullptr;
    if (is_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        if (!nlw.has_ple) hc = &nlw.hc_attn;
    } else if (next == model_.num_layers && fuse_head_norm) {
        hc = &weights_->hc_head;
    }
    if (hc == nullptr) return nullptr;
    if (tokens > 0 &&
        hc_uses_norm_down_fp8(*hc, tokens, model_.hidden, eff_hc_lowrank(model_), is_layer)) {
        return nullptr;
    }
    return hc->norm;
}

bool Model::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    return next == model_.num_layers && fuse_head_norm && hc_down_is_dp4a(weights_->hc_head, tokens);
}

void Model::stage_ple_rows_deduped(int slot, std::span<const int32_t> row_ids, int n_tokens,
                                          Stream copy_stream) {
    if (!state_->has_ple || row_ids.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE staging slot");
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    state_->ple_prefetch.wait_slot(slot);
    const PleParams& pp = weights_->ple_table.params;
    const std::size_t n_rows = row_ids.size();
    const auto idx = static_cast<std::size_t>(slot);
    if (state_->ple_ring.is_host_in_flight(slot)) {
        if (!state_->ple_host_done[idx].is_ready()) {
            cuda::sync_stage(state_->ple_host_done[idx]);
        }
        state_->ple_ring.set_host_in_flight(slot, false);
    }

    std::byte* const host_dst = state_->ple_host_ring[idx].data();
    const bool use_dedup =
        can_map_ple(weights_->ple_table.storage, pp.head_dim) &&
        n_rows <= static_cast<std::size_t>(k_max_step_rows) *
                      static_cast<std::size_t>(k_max_ple_heads) &&
        static_cast<bool>(state_->ple_inv_host[idx]) &&
        static_cast<bool>(state_->ple_inv_dev[idx]);

    std::size_t unique_count = n_rows;
    if (use_dedup) {
        constexpr std::size_t k_stack_u64_rows = 512;
        std::array<uint64_t, k_stack_u64_rows> stack_in{};
        std::array<uint64_t, k_stack_u64_rows> stack_uniq{};
        std::vector<uint64_t> heap_in;
        std::vector<uint64_t> heap_uniq;
        if (n_rows > k_stack_u64_rows) {
            heap_in.resize(n_rows);
            heap_uniq.resize(n_rows);
        }
        const std::span<uint64_t> in_u64 =
            (n_rows <= k_stack_u64_rows) ? std::span<uint64_t>(stack_in.data(), n_rows)
                                         : std::span<uint64_t>(heap_in);
        const std::span<uint64_t> uniq_u64 =
            (n_rows <= k_stack_u64_rows) ? std::span<uint64_t>(stack_uniq.data(), n_rows)
                                         : std::span<uint64_t>(heap_uniq);
        for (std::size_t i = 0; i < n_rows; ++i) {
            in_u64[i] = static_cast<uint64_t>(std::max<int32_t>(0, row_ids[i]));
        }
        auto* const inv_host = reinterpret_cast<uint16_t*>(state_->ple_inv_host[idx].data());
        unique_count =
            weights::dedup_row_ids_u64(in_u64, uniq_u64, std::span<uint16_t>(inv_host, n_rows));
        weights_->ple_table.host.gather_rows_u64(uniq_u64.subspan(0, unique_count), host_dst);
        if (state_->ple_ring.is_dev_in_use(slot)) {
            state_->ple_consumed_event[idx].wait(copy_stream);
            state_->ple_ring.set_dev_in_use(slot, false);
        }
        state_->ple_dev_raw[idx].copy_from_host_async(
            host_dst, unique_count * state_->ple_row_bytes, copy_stream);
        state_->ple_inv_dev[idx].copy_from_host_async(
            inv_host, n_rows * sizeof(uint16_t), copy_stream);
    } else {
        weights_->ple_table.host.gather_rows_raw(row_ids, host_dst);
        if (state_->ple_ring.is_dev_in_use(slot)) {
            state_->ple_consumed_event[idx].wait(copy_stream);
            state_->ple_ring.set_dev_in_use(slot, false);
        }
        state_->ple_dev_raw[idx].copy_from_host_async(
            host_dst, n_rows * state_->ple_row_bytes, copy_stream);
    }
    state_->ple_ready_event[idx].record(copy_stream);
    state_->ple_host_done[idx].record(copy_stream);
    state_->ple_ring.set_host_in_flight(slot, true);
    state_->ple_ring.activate_slot(slot, n_tokens, static_cast<int>(unique_count), use_dedup);
}

void Model::stage_ple_from_slot(int slot, int slot_id, std::span<const int32_t> tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params;
    const int n_tokens = static_cast<int>(tokens.size());
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    const auto prev_tokens = slot_ple_prev_span(*state_, *weights_, slot_id);
    constexpr std::size_t k_stack_rows =
        static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(k_max_ple_heads);
    std::array<int32_t, k_stack_rows> stack_ids{};
    std::vector<int32_t> heap_ids;
    if (n_rows > k_stack_rows) heap_ids.resize(n_rows);
    const std::span<int32_t> ids =
        (n_rows <= k_stack_rows) ? std::span<int32_t>(stack_ids.data(), n_rows)
                                 : std::span<int32_t>(heap_ids);
    hash_tokens(pp, tokens, prev_tokens, ids);
    stage_ple_rows_deduped(slot, ids, n_tokens, state_->ple_copy_stream.get());
}

void Model::submit_ple_prefetch_rows(int slot, std::vector<int32_t> row_ids) {
    if (!state_->has_ple || row_ids.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE prefetch slot");
    const auto idx = static_cast<std::size_t>(slot);
    const std::size_t copy_bytes = row_ids.size() * state_->ple_row_bytes;
    state_->ple_prefetch.submit(weights::HostTablePrefetchJob{
        .slot = slot,
        .table = &weights_->ple_table.host,
        .row_ids = std::move(row_ids),
        .host_dst = state_->ple_host_ring[idx].data(),
        .device_id = state_->ple_device_id,
        .copy_stream = state_->ple_copy_stream.get(),
        .dev_dst = state_->ple_dev_raw[idx].data(),
        .copy_bytes = copy_bytes,
        .wait_host_done = state_->ple_ring.is_host_in_flight(slot) ? &state_->ple_host_done[idx]
                                                                   : nullptr,
        .wait_dev_consumed = state_->ple_ring.is_dev_in_use(slot) ? &state_->ple_consumed_event[idx]
                                                                  : nullptr,
        .record_ready = &state_->ple_ready_event[idx],
        .record_host_done = &state_->ple_host_done[idx],
    });
    state_->ple_ring.set_host_in_flight(slot, true);
    state_->ple_ring.set_dev_in_use(slot, false);
}

void Model::submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                                       std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params;
    SEPPIA_CHECK(static_cast<int>(tokens.size()) <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    std::vector<int32_t> row_ids(tokens.size() * pp.n_heads);
    hash_tokens(pp, tokens, prev_tokens, row_ids);
    submit_ple_prefetch_rows(slot, std::move(row_ids));
}

void Model::upload_prefill_tokens_ring(std::span<const PrefillSlice> slices,
                                              bool use_safe_tokens, int32_t* dev_tokens_dst,
                                              bool upload_ple_prev, cudaStream_t stream) {
    if (dev_tokens_dst != nullptr && !slices.empty()) {
        std::array<std::span<const int32_t>, nn::k_max_active_slots> stack_spans{};
        std::vector<std::span<const int32_t>> heap_spans;
        std::span<std::span<const int32_t>> token_spans;
        if (slices.size() <= stack_spans.size()) {
            token_spans = {stack_spans.data(), slices.size()};
        } else {
            heap_spans.resize(slices.size());
            token_spans = heap_spans;
        }
        for (std::size_t i = 0; i < slices.size(); ++i) {
            token_spans[i] = use_safe_tokens ? slices[i].safe_tokens : slices[i].raw_tokens;
        }
        state_->prefill_tok_ring.upload_slices(
            dev_tokens_dst, token_spans, stream,
            "qwen4::prefill: token upload fell back to pageable H2D");
    }
    if (upload_ple_prev) {
        std::array<int32_t, nn::k_max_active_slots> slot_ids{};
        std::size_t n = 0;
        for (const PrefillSlice& s : slices) {
            if (n < slot_ids.size()) slot_ids[n++] = s.kv.slot_id;
        }
        upload_slot_ple_prev_table({slot_ids.data(), n}, stream);
    }
}

void Model::emit_attn_out(nn::Ctx& c, const weights::Dense& w,
                                 nn::Tensor<const __nv_bfloat16> in,
                                 nn::Tensor<__nv_bfloat16> out, bool in_q8_ready,
                                 const kernels::HcWriteSpec* hc_write,
                                 const nn::QuantAct* prefill_act, bool is_prefill) const {
    if (hc_write != nullptr) {
        const int strip_m = std::min(in.rows, k_fp8_decode_strip_m);
        auto ws_sc = c.scope();
        const seppia::kernels::dense::Fp8A16Workspace fws =
            alloc_fp8_a16_ws(c, w.rows, w.cols, strip_m, cfg_.facts);
        if (!c.is_measuring()) {
            const std::size_t state_stride =
                static_cast<std::size_t>(k_hc_count) * static_cast<std::size_t>(w.rows);
            for (int r0 = 0; r0 < in.rows; r0 += k_fp8_decode_strip_m) {
                const int cm = std::min(k_fp8_decode_strip_m, in.rows - r0);
                kernels::HcWriteSpec slice = *hc_write;
                slice.hc_state =
                    hc_write->hc_state_is_f32
                        ? static_cast<void*>(static_cast<float*>(hc_write->hc_state) +
                                             static_cast<std::size_t>(r0) * state_stride)
                        : static_cast<void*>(static_cast<uint16_t*>(hc_write->hc_state) +
                                             static_cast<std::size_t>(r0) * state_stride);
                slice.inject_w = hc_write->inject_w + static_cast<std::size_t>(r0) * k_hc_count;
                if (hc_write->shared_out != nullptr) {
                    slice.shared_out =
                        hc_write->shared_out + static_cast<std::size_t>(r0) * w.rows;
                    slice.shared_gate_logit =
                        hc_write->shared_gate_is_f32
                            ? static_cast<const void*>(
                                  static_cast<const float*>(hc_write->shared_gate_logit) + r0)
                            : static_cast<const void*>(
                                  static_cast<const uint16_t*>(hc_write->shared_gate_logit) + r0);
                }
                kernels::hc_write_fp8(
                    in.data + static_cast<std::size_t>(r0) * static_cast<std::size_t>(w.cols), cm,
                    w, slice, fws, cfg_.facts, cfg_.profile.precision.paths, c.stream);
            }
        }
        return;
    }
    run_linear_bf16_prepared(c, w, in, out, in_q8_ready, prefill_act, 0, is_prefill);
}

void Model::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_step_rows, "qwen4: host embed stage exceeds k_max_step_rows");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Model::wait_step_in_consumed() noexcept {
    if (state_) state_->step_io.wait_in_consumed();
}

const HcWeights* Model::next_layer_hc(int layer_idx, int end_layer) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        if (!nlw.has_ple) return &nlw.hc_attn;
    }
    return nullptr;
}

HcPrefillCache Model::init_hc_prefill_cache(nn::Ctx& c, int tokens, int mode_tokens) const {
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_lowrank = eff_hc_lowrank(model_);
    const int eff_mode_tokens = mode_tokens > 0 ? mode_tokens : tokens;
    if (tokens < k_hc_prefill_min_tokens || !kernels::supports_hc_read_prefill(hidden, hc_count)) {
        return {};
    }
    bool needs_xq = false;
    bool needs_xn_bf16 = false;
    auto check_hc = [&](const HcWeights& hc, bool need_inject) noexcept {
        const HcPrefillPlan p =
            plan_hc_prefill(hc, need_inject, tokens, hidden, hc_count, hc_lowrank, cfg_.facts,
                            cfg_.profile.precision.paths, eff_mode_tokens);
        if (!p.supported) return false;
        if (p.quant_mode == kernels::HcPrefillQuant::none) {
            needs_xn_bf16 = true;
        } else {
            needs_xq = true;
        }
        return true;
    };
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (!check_hc(lw.hc_attn, true) || !check_hc(lw.hc_mlp, true)) return {};
    }
    if (!check_hc(weights_->hc_head, false)) return {};

    const int hc_dim = hc_count * hidden;
    HcPrefillCache cache{};
    cache.enabled = true;
    cache.mode_tokens = eff_mode_tokens;
    cache.rs = c.alloc<float>(tokens, hc_count).data;
    cache.inj[0] = c.alloc<float>(tokens, hc_count).data;
    cache.inj[1] = c.alloc<float>(tokens, hc_count).data;
    cache.m_pad = math::align_up(tokens, 16);
    if (needs_xq) {
        cache.xq = c.alloc<uint8_t>(cache.m_pad, hc_dim).data;
        cache.xs = c.alloc<float>(cache.m_pad, 1).data;
    }
    if (needs_xn_bf16) {
        cache.xn_bf16 = c.alloc<__nv_bfloat16>(tokens, hc_dim).data;
    }
    return cache;
}

void Model::emit_hc_read_prefill(nn::Ctx& c, kernels::HcReadPrefillArgs ra,
                                        HcPrefillCache& hc_cache, const HcWeights* next_hc,
                                        bool need_next_inject, bool flip_inj_slot,
                                        float* explicit_inj_out) const {
    const int tokens = ra.tokens;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    ra.hidden = hidden;
    ra.hc_count = hc_count;
    ra.eps = model_.rms_norm_eps;
    const HcPrefillPlan next_plan =
        (next_hc != nullptr)
            ? plan_hc_prefill(*next_hc, need_next_inject, tokens, hidden, hc_count,
                              eff_hc_lowrank(model_), cfg_.facts, cfg_.profile.precision.paths,
                              hc_cache.mode_tokens)
            : HcPrefillPlan{};
    const bool do_read = (next_hc != nullptr && next_plan.supported);
    const int next_slot = flip_inj_slot ? (hc_cache.inj_slot ^ 1) : hc_cache.inj_slot;
    float* const next_inj_dst =
        explicit_inj_out != nullptr ? explicit_inj_out : hc_cache.inj[next_slot];
    if (!c.is_measuring()) {
        if (do_read) {
            ra.next_norm_w = next_hc->norm;
            ra.next_inject = next_plan.fuse_inject ? next_plan.inj_w : weights::Dense{};
            ra.rs_out = hc_cache.rs;
            ra.xn_bf16_out = (next_plan.quant_mode == kernels::HcPrefillQuant::none)
                                 ? hc_cache.xn_bf16
                                 : nullptr;
            ra.xq_out = hc_cache.xq;
            ra.xs_out = hc_cache.xs;
            ra.next_inject_out = next_plan.fuse_inject ? next_inj_dst : nullptr;
            ra.quant_mode = next_plan.quant_mode;
        }
        kernels::hc_read_prefill(ra, c.stream);
        if (do_read && next_plan.quant_mode == kernels::HcPrefillQuant::fp8 &&
            hc_cache.m_pad > tokens) {
            zero_pad_tail(static_cast<uint8_t*>(hc_cache.xq), tokens, hc_cache.m_pad, hc_dim,
                          c.stream);
            zero_pad_tail(hc_cache.xs, tokens, hc_cache.m_pad, 1, c.stream);
        }
    }
    hc_cache.inj_slot = next_slot;
    hc_cache.valid = do_read;
}

nn::Tensor<__nv_bfloat16> Model::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready,
                                                   HcPrefillCache* hc_cache,
                                                   bool is_prefill) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_lowrank = eff_hc_lowrank(model_);
    const int hc_dim = hc_count * hidden;
    const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
    uint16_t* const tap_ptr = want_tap ? taps : nullptr;
    const std::size_t tap_row_elems = want_tap ? static_cast<std::size_t>(num_taps) * hidden : 0u;
    const std::size_t tap_col_off = want_tap ? static_cast<std::size_t>(tap_slot) * hidden : 0u;
    x_q8_ready = false;

    const bool want_inject =
        (inject_out != nullptr) ||
        (c.is_measuring() && (hc.has_merged_down_inject() || hc.inject.data != nullptr));

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    if (hc_cache != nullptr) {
        const bool need_inject = want_inject;
        const HcPrefillPlan plan =
            plan_hc_prefill(hc, need_inject, tokens, hidden, hc_count, hc_lowrank, cfg_.facts,
                            cfg_.profile.precision.paths, hc_cache->mode_tokens);
        if (plan.supported) {
            if (!hc_cache->valid) {
                kernels::HcReadPrefillArgs ra{};
                ra.hc_state_ro = hc_state.data;
                ra.tokens = tokens;
                emit_hc_read_prefill(c, ra, *hc_cache, &hc, need_inject, false, inject_out);
            }

            auto raw_lo = c.alloc<__nv_bfloat16>(tokens, plan.down_w.rows);
            if (plan.quant_mode == kernels::HcPrefillQuant::fp8) {
                const nn::QuantAct qa = nn::QuantAct::fused(
                    weights::ActMode::fp8, hc_cache->xq, hc_cache->xs, tokens, hc_dim);
                make_linear(plan.down_w, 0, false).forward(c, {nullptr, tokens, hc_dim}, raw_lo, &qa);
            } else if (plan.quant_mode == kernels::HcPrefillQuant::int8) {
                const nn::QuantAct qa = nn::QuantAct::fused(
                    weights::ActMode::int8, hc_cache->xq, hc_cache->xs, tokens, hc_dim);
                make_linear(plan.down_w, 0, false).forward(c, {nullptr, tokens, hc_dim}, raw_lo, &qa);
            } else {
                const nn::Tensor<const __nv_bfloat16> xn_view{hc_cache->xn_bf16, tokens, hc_dim};
                const int down_chunk =
                    decode_linear_chunk_rows(is_prefill, plan.down_w.format, tokens);
                make_linear(plan.down_w, down_chunk, false).forward(c, xn_view, raw_lo);
            }

            const bool merged_tail =
                need_inject && !plan.fuse_inject && plan.down_w.rows == hc_lowrank + hc_count;
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (plan.sep_inject_linear) {
                const nn::Tensor<const __nv_bfloat16> xn_view{hc_cache->xn_bf16, tokens, hc_dim};
                const int inj_chunk =
                    decode_linear_chunk_rows(is_prefill, hc.inject.format, tokens);
                raw_inj = make_linear(hc.inject, inj_chunk, false)(c, xn_view);
            }
            const HcUpPrefillMode up_mode =
                hc_up_prefill_mode(hc.up, tokens, hidden, hc_count, hc_lowrank, cfg_.facts,
                                   cfg_.profile.precision.paths, hc_cache->mode_tokens);
            const bool up_dequant_fp8 = (up_mode == HcUpPrefillMode::dequant_fp8);
            const bool up_is_fp8 = up_dequant_fp8 || (hc.up.format == weights::QuantFormat::fp8);
            if (up_is_fp8 || hc.up.format == weights::QuantFormat::int8) {
                auto lq = c.alloc<uint8_t>(tokens, hc_lowrank);
                auto ls = c.alloc<float>(tokens, 1);
                auto lo_tmp = plan.sep_inject_linear ? c.alloc<__nv_bfloat16>(tokens, hc_lowrank)
                                                     : nn::Tensor<__nv_bfloat16>{};
                auto w_up_q = up_dequant_fp8 ? c.alloc<uint8_t>(hc.up.rows, hc.up.cols)
                                             : nn::Tensor<uint8_t>{};
                auto w_up_s =
                    up_dequant_fp8 ? c.alloc<float>(hc.up.rows, 1) : nn::Tensor<float>{};
                if (!c.is_measuring()) {
                    weights::Dense w_up_view = hc.up;
                    if (up_dequant_fp8) {
                        seppia::kernels::dense::dequant_fp8_rows(hc.up, w_up_q.data, w_up_s.data, c.stream);
                        w_up_view = weights::Dense{.data = w_up_q.data,
                                                   .scales = w_up_s.data,
                                                   .rows = hc.up.rows,
                                                   .cols = hc.up.cols,
                                                   .format = weights::QuantFormat::fp8,
                                                   .layout = weights::DenseLayout::row_major};
                    }
                    if (plan.sep_inject_linear) {
                        kernels::hc_silu_div_and_inject(raw_lo.data, raw_inj.data, lo_tmp.data,
                                                           inject_out, tokens, hc_lowrank, hc_count,
                                                           false, c.stream);
                        kernels::hc_silu_div_quant(raw_lo.data, plan.down_w.rows, lq.data,
                                                      ls.data, nullptr, tokens, hc_lowrank,
                                                      hc_count, false, up_is_fp8, c.stream);
                    } else {
                        kernels::hc_silu_div_quant(
                            raw_lo.data, plan.down_w.rows, lq.data, ls.data,
                            merged_tail ? inject_out : nullptr, tokens, hc_lowrank, hc_count,
                            merged_tail, up_is_fp8, c.stream);
                    }
                    kernels::hc_up_pre_mix_prefill(
                        lq.data, ls.data, w_up_view, hc_state.data, hc_cache->rs, hc.norm,
                        mixed.data, tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps,
                        tap_slot);
                }
            } else {
                auto lo_bf = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                if (!c.is_measuring()) {
                    kernels::hc_silu_div_and_inject(
                        raw_lo.data, raw_inj.data, lo_bf.data,
                        (need_inject && !plan.fuse_inject) ? inject_out : nullptr, tokens,
                        hc_lowrank, hc_count, merged_tail, c.stream);
                    kernels::hc_up_pre_mix_prefill(
                        lo_bf.data, nullptr, hc.up, hc_state.data, hc_cache->rs, hc.norm,
                        mixed.data, tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps,
                        tap_slot);
                }
            }
            return mixed;
        }
    }
    const bool merged_down = hc.has_merged_down_inject();
    const bool merged_or_no_inj = (!want_inject || merged_down);
    const weights::Dense& down_w = merged_down ? hc.down_inject : hc.down;
    const weights::Dense* const sep_inj =
        (want_inject && !merged_down && hc.inject.data != nullptr) ? &hc.inject : nullptr;
    const int tail_rows = (want_inject && merged_down) ? hc_count : 0;
    const bool can_fused_up =
        (!emit_x_q8 || !seppia::kernels::dense::is_native_format(hc.up.format)) &&
        seppia::kernels::dense::can_gemv_gated_mix(hc.up, tokens, hc_count, hidden);

    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    bool lo_q8 = false;
    int lo_q8_slot = can_fused_up ? 1 : 0;
    nn::Tensor<__nv_bfloat16> lo{nullptr, tokens, hc_lowrank};

    if (pre_normed.rows == 0 &&
        hc_uses_norm_down_fp8(hc, tokens, hidden, hc_lowrank, want_inject, is_prefill)) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        const int strip_m = std::min(tokens, kernels::k_hc_norm_down_max_tokens);
        auto ws_sc = c.scope();
        const auto fws = alloc_fp8_a16_ws(c, down_w.rows, down_w.cols, strip_m, cfg_.facts);
        if (!c.is_measuring()) {
            for (int r0 = 0; r0 < tokens; r0 += kernels::k_hc_norm_down_max_tokens) {
                const int cm = std::min(kernels::k_hc_norm_down_max_tokens, tokens - r0);
                kernels::hc_norm_down_fp8(
                    hc_state.data + static_cast<std::size_t>(r0) * hc_dim, cm, hidden, hc_lowrank,
                    hc.norm, down_w, sep_inj, model_.rms_norm_eps,
                    xn_buf.data + static_cast<std::size_t>(r0) * hc_dim,
                    lo.data + static_cast<std::size_t>(r0) * hc_lowrank,
                    inject_out != nullptr
                        ? (inject_out + static_cast<std::size_t>(r0) * hc_count)
                        : nullptr,
                    fws, cfg_.facts, cfg_.profile.precision.paths, c.stream, c.q8_ws);
            }
        }
        xn = xn_buf;
    } else {
        const int hc_decode_strip = seppia::kernels::dense::k_max_batch_decode_m;
        const bool strip_decode_hc =
            !is_prefill && tokens > hc_decode_strip && merged_or_no_inj &&
            seppia::kernels::dense::can_gemv_silu_q8(down_w, hc_decode_strip, hc_lowrank,
                                                     tail_rows) &&
            seppia::kernels::dense::can_gemv_gated_mix(hc.up, hc_decode_strip, hc_count, hidden);
        if (strip_decode_hc) {
            const bool want_strip_lo_q8 =
                seppia::kernels::dense::can_prepare_q8_1(hc.up, hc_decode_strip);
            const bool emit_lo_q8 =
                want_strip_lo_q8 && !seppia::kernels::dense::is_native_format(down_w.format) &&
                down_w.format != weights::QuantFormat::fp8;
            auto strip_xn = c.alloc<__nv_bfloat16>(hc_decode_strip, hc_dim);
            auto strip_lo =
                emit_lo_q8 ? nn::Tensor<__nv_bfloat16>{}
                           : c.alloc<__nv_bfloat16>(hc_decode_strip, hc_lowrank);
            if (!c.is_measuring()) {
                const seppia::kernels::dense::SiluQ8Spec silu_spec{
                    .silu_rows = hc_lowrank,
                    .tail_rows = tail_rows,
                    .pre_scale = 1.0f / static_cast<float>(hc_count),
                    .tail_scale = 2.0f,
                    .q8_in_slot = 0,
                    .q8_out_slot = 1};
                for (int r0 = 0; r0 < tokens; r0 += hc_decode_strip) {
                    const int cm = std::min(hc_decode_strip, tokens - r0);
                    const __nv_bfloat16* const state_strip =
                        hc_state.data +
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(hc_dim);
                    __nv_bfloat16* const mixed_strip =
                        mixed.data +
                        static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden);
                    float* const tail_strip =
                        tail_rows > 0 ? (inject_out + static_cast<std::size_t>(r0) *
                                                          static_cast<std::size_t>(hc_count))
                                      : nullptr;
                    uint16_t* const tap_strip =
                        tap_ptr != nullptr
                            ? (tap_ptr + static_cast<std::size_t>(r0) *
                                             static_cast<std::size_t>(tap_row_elems))
                            : nullptr;
                    const auto q8_xn_buf = q8_scratch_if(c, hc_down_is_dp4a(hc, cm), 0);
                    const bool q8_xn_chunk = kernels::grouped_rms_norm_bf16(
                        state_strip, hc.norm, strip_xn.data, cm, hc_count, hidden,
                        model_.rms_norm_eps, c.stream, q8_xn_buf.qs, q8_xn_buf.ds);
                    seppia::kernels::dense::gemv_silu_q8(
                        strip_xn.data, cm, hc_dim, down_w, silu_spec, q8_xn_chunk,
                        emit_lo_q8 ? nullptr : strip_lo.data, tail_strip, cfg_.facts,
                        cfg_.profile.precision.paths, c.stream, c.q8_ws);
                    seppia::kernels::dense::gemv_gated_mix(
                        emit_lo_q8 ? nullptr : strip_lo.data, strip_xn.data, cm, hc_lowrank, hc.up,
                        {.groups = hc_count,
                         .group_dim = hidden,
                         .q8_in_slot = 1,
                         .q8_out_slot = 0,
                         .emit_q8 = false,
                         .tap_out = tap_strip,
                         .tap_row_elems = tap_row_elems,
                         .tap_col_offset = tap_col_off},
                        emit_lo_q8, mixed_strip, cfg_.facts, cfg_.profile.precision.paths, c.stream,
                        c.q8_ws);
                }
            }
            return mixed;
        }

        if (pre_normed.rows == 0) {
            auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
            if (!c.is_measuring()) {
                const auto q8_xn_buf = q8_scratch_if(c, hc_down_is_dp4a(hc, tokens));
                q8_xn = kernels::grouped_rms_norm_bf16(
                    hc_state.data, hc.norm, xn_buf.data, tokens, hc_count, hidden,
                    model_.rms_norm_eps, c.stream, q8_xn_buf.qs, q8_xn_buf.ds);
            }
            xn = xn_buf;
        }
        if (is_prefill && cfg_.facts.cc_major >= 8 && merged_or_no_inj &&
            seppia::kernels::dense::supports_small_gemm_gated_mix(down_w, hc.up, tokens, hc_lowrank,
                                                          tail_rows, hc_count, hidden)) {
            const bool emit_mix_q8 = emit_x_q8 && tokens <= seppia::kernels::dense::k_max_batch_decode_m;
            auto hws = c.alloc_ws(seppia::kernels::dense::small_gemm_gated_mix_scratch_bytes(
                tokens, hc_dim, down_w.rows, hc_lowrank));
            if (!c.is_measuring()) {
                seppia::kernels::dense::small_gemm_gated_mix(
                    xn.data, tokens, hc_dim, down_w, hc.up, hc_lowrank, tail_rows, hc_count, hidden,
                    1.0f / static_cast<float>(hc_count), 2.0f, tail_rows > 0 ? inject_out : nullptr,
                    mixed.data, tap_ptr, tap_row_elems, tap_col_off, hws.data, hws.bytes,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, emit_mix_q8 ? 0 : -1,
                    c.q8_ws);
                x_q8_ready = emit_mix_q8;
            }
            return mixed;
        }

        const bool want_lo_q8 = seppia::kernels::dense::can_prepare_q8_1(hc.up, tokens);
        const int silu_fp8_m =
            (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                       : tokens;
        const bool use_fp8_silu_down =
            merged_or_no_inj && (hc_lowrank + tail_rows) == down_w.rows &&
            (!is_prefill || tokens <= k_fp8_decode_strip_m) &&
            seppia::kernels::dense::supports_fp8_a16(down_w, silu_fp8_m);
        const bool use_fused_down =
            !use_fp8_silu_down && merged_or_no_inj &&
            (want_lo_q8 || seppia::kernels::dense::is_native_format(down_w.format)) &&
            seppia::kernels::dense::can_gemv_silu_q8(down_w, tokens, hc_lowrank, tail_rows);
        lo_q8_slot = (use_fused_down || can_fused_up) ? 1 : 0;

        if (use_fp8_silu_down || use_fused_down) {
            const seppia::kernels::dense::SiluQ8Spec spec{
                .silu_rows = hc_lowrank, .tail_rows = tail_rows,
                .pre_scale = 1.0f / static_cast<float>(hc_count), .tail_scale = 2.0f,
                .q8_in_slot = 0, .q8_out_slot = lo_q8_slot};
            float* const tail_dst = tail_rows > 0 ? inject_out : nullptr;
            if (use_fp8_silu_down) {
                lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                auto ws_sc = c.scope();
                const auto fws =
                    alloc_fp8_a16_ws(c, down_w.rows, down_w.cols, silu_fp8_m, cfg_.facts);
                if (!c.is_measuring()) {
                    for (int r0 = 0; r0 < tokens; r0 += k_fp8_decode_strip_m) {
                        const int cm = std::min(k_fp8_decode_strip_m, tokens - r0);
                        seppia::kernels::dense::fp8_a16_silu_tail(
                            xn.data + static_cast<std::size_t>(r0) * hc_dim, cm, down_w, spec,
                            lo.data + static_cast<std::size_t>(r0) * hc_lowrank,
                            tail_dst != nullptr
                                ? (tail_dst + static_cast<std::size_t>(r0) * tail_rows)
                                : nullptr,
                            fws, cfg_.facts, cfg_.profile.precision.paths, c.stream);
                    }
                }
            } else {
                const bool emit_lo_q8 =
                    want_lo_q8 && !seppia::kernels::dense::is_native_format(down_w.format) &&
                    down_w.format != weights::QuantFormat::fp8;
                lo_q8 = emit_lo_q8;
                if (!emit_lo_q8) lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                if (!c.is_measuring()) {
                    seppia::kernels::dense::gemv_silu_q8(xn.data, tokens, hc_dim, down_w, spec, q8_xn,
                                                 emit_lo_q8 ? nullptr : lo.data, tail_dst,
                                                 cfg_.facts, cfg_.profile.precision.paths, c.stream,
                                                 c.q8_ws);
                }
            }
        } else {
            lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
            const auto q8_lo = q8_scratch_if(c, !c.is_measuring() && want_lo_q8, lo_q8_slot);
            const bool has_sep = (sep_inj != nullptr);
            if (!merged_down && !q8_xn && has_sep) {
                q8_xn = nn::prepare_shared_q8(c, xn, {&hc.down, &hc.inject});
            }
            const nn::QuantAct qx_hc =
                (is_prefill && !merged_down && has_sep)
                    ? nn::prepare_quant_act(c, xn, {&hc.down, &hc.inject}, cfg_.facts,
                                            cfg_.profile.precision.paths)
                    : nn::QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, down_w, xn, q8_xn, &qx_hc, 0, is_prefill);
            nn::Tensor<__nv_bfloat16> raw_inj =
                has_sep ? run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc, 0, is_prefill)
                        : nn::Tensor<__nv_bfloat16>{};
            if (!c.is_measuring()) {
                lo_q8 = kernels::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    merged_down, c.stream, q8_lo.qs, q8_lo.ds);
            }
        }
    }

    const int hc_mix_fp8_m =
        (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                   : tokens;
    const bool use_hc_mix_fp8 = (hc_count == k_hc_count) && (hc.up.rows == hc_dim) &&
                                (hc.up.row_map == nullptr) &&
                                (!is_prefill || tokens <= k_fp8_decode_strip_m) &&
                                seppia::kernels::dense::supports_fp8_a16(hc.up, hc_mix_fp8_m);
    if (use_hc_mix_fp8) {
        auto ws_sc = c.scope();
        const auto fws = alloc_fp8_a16_ws(c, hc.up.rows, hc.up.cols, hc_mix_fp8_m, cfg_.facts);
        if (!c.is_measuring()) {
            const int group_dim = hc.up.rows / k_hc_count;
            for (int r0 = 0; r0 < tokens; r0 += k_fp8_decode_strip_m) {
                const int cm = std::min(k_fp8_decode_strip_m, tokens - r0);
                uint16_t* tap_slice =
                    (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps)
                        ? (taps + static_cast<std::size_t>(r0) *
                                      static_cast<std::size_t>(num_taps) * group_dim)
                        : nullptr;
                kernels::hc_mix_fp8(
                    lo.data + static_cast<std::size_t>(r0) * hc.up.cols,
                    xn.data + static_cast<std::size_t>(r0) * k_hc_count * group_dim, cm, hc.up,
                    mixed.data + static_cast<std::size_t>(r0) * group_dim, fws, cfg_.facts,
                    cfg_.profile.precision.paths, c.stream, tap_slice, num_taps, tap_slot);
            }
        }
    } else if (can_fused_up) {
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_gated_mix(
                lo.data, xn.data, tokens, hc_lowrank, hc.up,
                {.groups = hc_count, .group_dim = hidden, .q8_in_slot = lo_q8_slot,
                 .q8_out_slot = 0, .emit_q8 = emit_x_q8, .tap_out = tap_ptr,
                 .tap_row_elems = tap_row_elems, .tap_col_offset = tap_col_off},
                lo_q8, mixed.data, cfg_.facts, cfg_.profile.precision.paths, c.stream, c.q8_ws);
        }
        x_q8_ready = emit_x_q8;
    } else {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8, nullptr, lo_q8_slot, is_prefill);
        if (!c.is_measuring()) {
            const auto q8_x = q8_scratch_if(c, emit_x_q8, 0);
            x_q8_ready = kernels::hc_pre_mix(xn.data, gate.data, mixed.data, tokens, hidden,
                                                hc_count, c.stream, taps, num_taps, tap_slot,
                                                q8_x.qs, q8_x.ds);
        }
    }
    return mixed;
}

void Model::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 const DeferredStash* deferred, const int32_t* ple_tokens_dev,
                                 int slot_id, std::span<const PrefillSlotSlice> prefill_slices,
                                 const BatchStepSlots* batch_slots, bool is_prefill) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        if (weights_->ple_uva.active() && ple_tokens_dev != nullptr) {
            const kernels::PleUvaView uva_view = weights_->ple_uva.view();
            if (batch_slots != nullptr) {
                kernels::ple_uva_gather_dequant_slots(
                    weights_->ple_table.storage, uva_view, weights_->ple_dev_params,
                    ple_tokens_dev, state_->dev_slot_ple_prev, k_max_ple_ngram,
                    batch_slots->slots_dev, batch_slots->bucket_slots, tokens, ple_emb.data,
                    c.stream, batch_slots->slot_trees_dev);
            } else if (!prefill_slices.empty()) {
                for (const PrefillSlotSlice& sl : prefill_slices) {
                    kernels::ple_uva_gather_dequant(
                        weights_->ple_table.storage, uva_view, weights_->ple_dev_params,
                        ple_tokens_dev + sl.offset,
                        row_ptr(state_->dev_slot_ple_prev, sl.slot_id, k_max_ple_ngram), nullptr,
                        sl.tokens, row_ptr(ple_emb.data, sl.offset, pp.embed_dim), c.stream);
                }
            } else {
                const int8_t* tree_parent =
                    (deferred && deferred->tree_spec) ? deferred->tree_spec->parent : nullptr;
                kernels::ple_uva_gather_dequant(
                    weights_->ple_table.storage, uva_view, weights_->ple_dev_params,
                    ple_tokens_dev,
                    state_->step_in_dev ? state_->step_in_dev->ple_prev : nullptr, tree_parent,
                    tokens, ple_emb.data, c.stream);
            }
        } else {
            const weights::Storage st = weights_->ple_table.storage;
            const auto slot_idx = static_cast<std::size_t>(state_->ple_ring.active_slot());
            void* const raw_dev = state_->ple_dev_raw[slot_idx].data();
            const bool use_indexed =
                !is_prefill && can_map_ple(st, pp.head_dim) && tokens <= k_max_step_rows &&
                pp.n_heads <= k_max_ple_heads && state_->ple_inv_dev[slot_idx].data() != nullptr;
            if (use_indexed) {
                const auto* const inv_dev =
                    reinterpret_cast<const uint16_t*>(state_->ple_inv_dev[slot_idx].data());
                kernels::ple_gather_dequant_indexed(
                    st, raw_dev, inv_dev, tokens * pp.n_heads, pp.head_dim,
                    weights_->ple_table.fp8_scale, ple_emb.data, c.stream);
            } else if (const auto dfmt = weights::storage_to_quant_format(st); dfmt.has_value()) {
                weights::Dense raw_d{raw_dev, nullptr, nullptr, nullptr,
                                     tokens * pp.n_heads, pp.head_dim, 0, *dfmt};
                seppia::kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
            } else {
                kernels::dequant_ple_scalar(raw_dev, st, weights_->ple_table.fp8_scale,
                                            tokens * pp.embed_dim, ple_emb.data, c.stream);
            }
        }
    }

    const bool q8_ple = nn::prepare_shared_q8(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const nn::QuantAct qx_ple =
        is_prefill
            ? nn::prepare_quant_act(c, ple_emb, {&lw.ple.key, &lw.ple.value}, cfg_.facts,
                                    cfg_.profile.precision.paths)
            : nn::QuantAct{};
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple, 0, is_prefill);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple, 0, is_prefill);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    if (c.is_measuring()) return;

    kernels::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count, hidden,
                                      model_.rms_norm_eps, c.stream);
    kernels::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                      hc_count, hidden, model_.rms_norm_eps, c.stream);
    kernels::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count, hidden,
                               c.stream);
    kernels::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                      hc_count, hidden, model_.rms_norm_eps, c.stream);
    if (batch_slots != nullptr) {
        kernels::ple_dilated_conv1d_deferred_slots(
            gated_norm.data, gated.data, lw.ple.conv_w, state_->ple_conv,
            state_->ple_conv_slot_stride, hc_state.data, state_->ple_conv_in_stash,
            batch_slots->slots_dev, batch_slots->bucket_slots, hc_dim, pp.conv_k, pp.ngram_size,
            c.stream, batch_slots->slot_trees_dev);
    } else if (deferred != nullptr && deferred->ple_conv_in != nullptr) {
        float* const ple_conv_s =
            row_ptr(state_->ple_conv, slot_id, static_cast<int>(state_->ple_conv_slot_stride));
        kernels::ple_dilated_conv1d_silu_add_deferred(
            gated_norm.data, gated.data, lw.ple.conv_w, ple_conv_s, hc_state.data,
            deferred->ple_conv_in, tokens, hc_dim, pp.conv_k, pp.ngram_size, deferred->tree_spec,
            c.stream);
    } else {
        for (const PrefillSlotSlice& sl : slices) {
            float* const ple_conv_s = row_ptr(state_->ple_conv, sl.slot_id,
                                              static_cast<int>(state_->ple_conv_slot_stride));
            kernels::ple_dilated_conv1d_silu_add(
                row_ptr(gated_norm.data, sl.offset, hc_dim), row_ptr(gated.data, sl.offset, hc_dim),
                lw.ple.conv_w, ple_conv_s, ple_conv_s, row_ptr(hc_state.data, sl.offset, hc_dim),
                sl.tokens, hc_dim, pp.conv_k, pp.ngram_size, c.stream, nullptr, -1, 0);
        }
    }
}

void Model::add_lora(nn::Ctx& c, const LayerWeights& lw,
                     std::vector<nn::LowRank> LoraSet::Layer::* part,
                     nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> y,
                     std::span<const nn::LowRankRows> lora_rows) const {
    if (lora_rows.empty()) return;
    const LoraSet& set = weights_->loras;
    nn::add_low_rank(c, set.layers[static_cast<std::size_t>(lw.idx)].*part, lora_rows, x, y,
                     cfg_.facts, cfg_.profile.precision.paths);
}

nn::Tensor<__nv_bfloat16> Model::run_gdn_layer(
    nn::Ctx& c, const LayerWeights& lw, int gdn_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, bool is_prefill, const DeferredStash* deferred, int slot_id,
    std::span<const PrefillSlotSlice> prefill_slices, const BatchStepSlots* batch_slots,
    const kernels::HcWriteSpec* hc_write, std::span<const nn::LowRankRows> lora_rows) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist_state;
    const int eff_slots = batch_slots != nullptr ? std::max(1, batch_slots->bucket_slots) : 1;
    const seppia::kernels::gdn::Shape shape =
        make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, lw.gdn.head_map,
                       eff_slots, l2_persist_on);
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = hc_write == nullptr ? c.alloc<__nv_bfloat16>(tokens, hidden)
                                   : nn::Tensor<__nv_bfloat16>{};
    auto tmp = c.scope();

    const bool use_deferred = (deferred != nullptr && deferred->use_banks);
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba;
    const bool merged_ba = (lw.gdn.ba.data != nullptr);
    const auto gdn_ws = {merged_qkvz ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                         merged_qkvz ? nullptr : &lw.gdn.z,
                         merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                         (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a};
    const bool q8_x = x_q8_ready || nn::prepare_shared_q8(c, x, gdn_ws);
    const nn::QuantAct qx_gdn =
        is_prefill
            ? nn::prepare_quant_act(c, x, gdn_ws, cfg_.facts, cfg_.profile.precision.paths)
            : nn::QuantAct{};

    const bool qkvz_is_fp8_a16 =
        tokens <= k_fp8_decode_strip_m && seppia::kernels::dense::supports_fp8_a16(lw.gdn.qkv_z, tokens);
    const bool ba_is_fp8_a16 =
        tokens <= k_fp8_decode_strip_m && seppia::kernels::dense::supports_fp8_a16(lw.gdn.ba, tokens);
    const bool qkvz_is_mx = seppia::kernels::dense::supports_mx_mma(lw.gdn.qkv_z, tokens, cfg_.facts,
                                                            cfg_.profile.precision.paths);
    const bool ba_is_mx = seppia::kernels::dense::supports_mx_mma(lw.gdn.ba, tokens, cfg_.facts,
                                                          cfg_.profile.precision.paths);
    const int eff_sms = cfg_.facts.sms > 0 ? cfg_.facts.sms : 128;
    const bool can_par_ba =
        !is_prefill && state_->aux_stream && merged_qkvz && merged_ba && !merged_qkvz_ba &&
        (seppia::kernels::dense::is_native_format(lw.gdn.qkv_z.format) || q8_x) &&
        (seppia::kernels::dense::is_native_format(lw.gdn.ba.format) || q8_x) &&
        is_par_dense_fmt(lw.gdn.qkv_z.format) && is_par_dense_fmt(lw.gdn.ba.format) &&
        !(lw.gdn.qkv_z.format == weights::QuantFormat::fp8 && tokens > k_fp8_decode_strip_m) &&
        !(lw.gdn.ba.format == weights::QuantFormat::fp8 && tokens > k_fp8_decode_strip_m) &&
        dense_has_fast_decode(lw.gdn.qkv_z, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        dense_has_fast_decode(lw.gdn.ba, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        (qkvz_is_fp8_a16 || qkvz_is_mx ||
         dense_no_splitk_non_fp8(lw.gdn.qkv_z, tokens, eff_sms)) &&
        (ba_is_fp8_a16 || ba_is_mx || dense_no_splitk_non_fp8(lw.gdn.ba, tokens, eff_sms));
    constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
    const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
    const bool par_ba = can_par_ba && !c.is_measuring();
    const cudaStream_t gdn_main_stream = c.stream;
    std::optional<cuda::StreamFork> ba_fork;
    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    int ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads;
    nn::Tensor<__nv_bfloat16> ba{}, b{}, a{};
    seppia::kernels::dense::Fp8A16Workspace par_fws_qkvz{}, par_fws_ba{};
    seppia::kernels::dense::MxMmaWorkspace par_mws_qkvz{}, par_mws_ba{};
    nn::Tensor<__nv_bfloat16> qkvz{};
    auto emit_par_proj = [&](const weights::Dense& w, nn::Tensor<__nv_bfloat16> dst, bool is_mx,
                             bool is_fp8, const seppia::kernels::dense::MxMmaWorkspace& mws,
                             const seppia::kernels::dense::Fp8A16Workspace& fws) {
        if (is_mx) {
            if (!c.is_measuring()) {
                seppia::kernels::dense::mx_mma_bf16(x.data, tokens, w, dst.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, c.stream, mws);
            }
        } else if (is_fp8) {
            if (!c.is_measuring()) {
                seppia::kernels::dense::fp8_a16_bf16(x.data, tokens, w, dst.data, w.rows, fws,
                                                     cfg_.facts, cfg_.profile.precision.paths,
                                                     c.stream);
            }
        } else {
            run_linear_bf16_prepared(c, w, x, dst, q8_x, &qx_gdn, 0, is_prefill);
        }
    };
    auto emit_ba_on_aux = [&]() {
        c.stream = ba_fork->stream();
        emit_par_proj(lw.gdn.ba, ba, ba_is_mx, ba_is_fp8_a16, par_mws_ba, par_fws_ba);
        ba_fork->mark_done();
        c.stream = gdn_main_stream;
    };
    if (can_par_ba) {
        if (qkvz_is_mx) {
            par_mws_qkvz =
                alloc_mx_mma_ws(c, lw.gdn.qkv_z.rows, lw.gdn.qkv_z.cols, tokens, cfg_.facts);
        } else if (qkvz_is_fp8_a16) {
            par_fws_qkvz =
                alloc_fp8_a16_ws(c, lw.gdn.qkv_z.rows, lw.gdn.qkv_z.cols, tokens, cfg_.facts);
        }
        if (ba_is_mx) {
            par_mws_ba = alloc_mx_mma_ws(c, lw.gdn.ba.rows, lw.gdn.ba.cols, tokens, cfg_.facts);
        } else if (ba_is_fp8_a16) {
            par_fws_ba = alloc_fp8_a16_ws(c, lw.gdn.ba.rows, lw.gdn.ba.cols, tokens, cfg_.facts);
        }
        ba = c.alloc<__nv_bfloat16>(tokens, 2 * shape.v_heads);
        qkvz = c.alloc<__nv_bfloat16>(tokens, lw.gdn.qkv_z.rows);
        if (par_ba) {
            ba_fork.emplace(gdn_main_stream, state_->aux_stream.get(), state_->fork_event,
                            state_->join_event);
            if (early_aux_fork) emit_ba_on_aux();
        }
    }
    if (merged_qkvz) {
        if (can_par_ba) {
            emit_par_proj(lw.gdn.qkv_z, qkvz, qkvz_is_mx, qkvz_is_fp8_a16, par_mws_qkvz,
                          par_fws_qkvz);
        } else {
            qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn, 0, is_prefill);
        }
        const int row_stride = qkv_dim + val_dim + (merged_qkvz_ba ? (2 * shape.v_heads) : 0);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = z_stride = row_stride;
        if (merged_qkvz_ba) {
            ba = {qkvz.data ? (qkvz.data + qkv_dim + val_dim) : nullptr, tokens, 2 * shape.v_heads};
            ba_stride = row_stride;
        }
    } else {
        qkv_in = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn, 0, is_prefill).data;
        z_in = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn, 0, is_prefill).data;
    }
    if (par_ba && !early_aux_fork) {
        emit_ba_on_aux();
    } else if (!can_par_ba && !merged_qkvz_ba) {
        if (merged_ba) {
            ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn, 0, is_prefill);
        } else {
            b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn, 0, is_prefill);
            a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn, 0, is_prefill);
        }
    }
    if (ba_fork && !lora_rows.empty()) ba_fork->join();
    add_lora(c, lw, &LoraSet::Layer::in, x, qkvz, lora_rows);
    const bool has_merged_ba = merged_ba || merged_qkvz_ba;
    if (has_merged_ba && tokens == 1) {
        b = {ba.data, 1, shape.v_heads};
        a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
    }

    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
    const auto gi = static_cast<std::size_t>(gdn_idx);
    float* const conv_s = gdn_conv_slot_ptr(*state_, gi, slot_id);
    float* const rec_s = gdn_rec_slot_ptr(*state_, gi, slot_id);
    const __nv_bfloat16* const a_ptr =
        has_merged_ba ? (ba.data ? ba.data + shape.v_heads : nullptr) : a.data;
    const __nv_bfloat16* const b_ptr = has_merged_ba ? ba.data : b.data;

    if (!is_prefill && use_deferred) {
        bool out_q8 = false;
        if (!c.is_measuring()) {
            if (ba_fork) ba_fork->join();
            const auto q8 = q8_scratch_if(c, seppia::kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens));
            const auto banks =
                make_gdn_deferred_banks(*state_, gdn_idx, shape, batch_slots != nullptr);
            out_q8 =
                batch_slots != nullptr
                    ? seppia::kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
                          shape, qkv_in, qkv_stride, lw.gdn.conv_w, state_->gdn_conv_slot_stride,
                          a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp,
                          state_->gdn_rec[gi], state_->gdn_rec_slot_stride, z_in, z_stride,
                          lw.gdn.norm_w, core_out.data, q8.qs, q8.ds, nullptr,
                          batch_slots->slots_dev, batch_slots->bucket_slots, tokens, banks,
                          c.stream, ba_stride, batch_slots->slot_trees_dev)
                    : seppia::kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
                          shape, qkv_in, qkv_stride, lw.gdn.conv_w, a_ptr, b_ptr, lw.gdn.a_log,
                          lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w,
                          core_out.data, q8.qs, q8.ds, state_->gdn_norm_counters, tokens,
                          deferred->tree_spec, banks, c.stream, ba_stride);
        }
        emit_attn_out(c, lw.gdn.out, core_out, out, out_q8, hc_write, nullptr, is_prefill);
        add_lora(c, lw, &LoraSet::Layer::out, core_out, out, lora_rows);
        return out;
    }

    bool out_q8 = false, norm_done = false, fused_conv_done = false;
    const bool can_fused_prefill =
        is_prefill && shape.head_dim == 128 && shape.conv_k == 4 && lw.gdn.conv_w != nullptr;
    if (can_fused_prefill) {
        auto wy_scope = c.scope();
        int max_slice_tokens = 0;
        for (const PrefillSlotSlice& sl : slices) {
            max_slice_tokens = std::max(max_slice_tokens, sl.tokens);
        }
        const std::size_t wy_bytes =
            seppia::kernels::gdn::prefill_conv_workspace_bytes(shape, max_slice_tokens);
        auto wy_buf = c.alloc_ws(wy_bytes);
        if (!c.is_measuring()) {
            for (const PrefillSlotSlice& sl : slices) {
                float* const conv_slot = gdn_conv_slot_ptr(*state_, gi, sl.slot_id);
                float* const rec_slot = gdn_rec_slot_ptr(*state_, gi, sl.slot_id);
                seppia::kernels::gdn::prefill_conv(
                    shape,
                    {.qkv = row_ptr(qkv_in, sl.offset, qkv_stride),
                     .qkv_stride = qkv_stride,
                     .conv_w = lw.gdn.conv_w,
                     .conv_state_in = conv_slot,
                     .conv_state_out = conv_slot,
                     .a = row_ptr(a_ptr, sl.offset, ba_stride),
                     .b = row_ptr(b_ptr, sl.offset, ba_stride),
                     .ba_stride = ba_stride,
                     .a_log = lw.gdn.a_log,
                     .dt_bias = lw.gdn.dt_bias,
                     .a_is_neg_exp = lw.gdn.a_is_neg_exp,
                     .state_in = rec_slot,
                     .state_out = rec_slot,
                     .out = row_ptr(core_out.data, sl.offset, val_dim),
                     .tokens = sl.tokens,
                     .sms = cfg_.facts.sms,
                     .workspace = wy_buf.data,
                     .workspace_bytes = wy_bytes},
                    c.stream);
            }
        }
    } else {
        auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        if (!is_prefill && !c.is_measuring() && tokens == 1 && shape.head_dim == 128 &&
            shape.conv_k == 4 && state_->gdn_norm_counters != nullptr &&
            seppia::kernels::dense::can_prepare_q8_1(lw.gdn.out, 1)) {
            if (ba_fork) ba_fork->join();
            const auto q8 = seppia::kernels::dense::q8_1_scratch(c.q8_ws);
            if (seppia::kernels::gdn::recurrent_step_conv_norm_gated_q8(
                    shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log,
                    lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w,
                    core_out.data, q8.qs, q8.ds, state_->gdn_norm_counters, c.stream)) {
                out_q8 = norm_done = fused_conv_done = true;
            }
        }

        if (!c.is_measuring() && !fused_conv_done) {
            for (const PrefillSlotSlice& sl : slices) {
                float* const conv_slot = gdn_conv_slot_ptr(*state_, gi, sl.slot_id);
                seppia::kernels::gdn::conv1d_silu_strided(
                    row_ptr(qkv_in, sl.offset, qkv_stride), qkv_stride, lw.gdn.conv_w, conv_slot,
                    conv_slot, row_ptr(qkv_conv.data, sl.offset, qkv_dim), sl.tokens, qkv_dim,
                    shape.conv_k, c.stream, nullptr, -1, 0);
            }
            if (ba_fork) ba_fork->join();
        }

        const __nv_bfloat16* const q_ptr = qkv_conv.data;
        const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
        const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

        if (!is_prefill) {
            if (!c.is_measuring() && !fused_conv_done) {
                if (seppia::kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens) &&
                    state_->gdn_norm_counters != nullptr) {
                    const auto q8 = seppia::kernels::dense::q8_1_scratch(c.q8_ws);
                    out_q8 = seppia::kernels::gdn::recurrent_step_fused_norm_gated_q8(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in,
                        z_stride, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                        state_->gdn_norm_counters, tokens, c.stream, nullptr, -1, 0, ba_stride);
                    norm_done = true;
                } else {
                    seppia::kernels::gdn::recurrent_step_fused_snap16(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s,
                        core_out.data, tokens, c.stream, nullptr, -1, 0, ba_stride);
                }
            }
        } else {
            auto g_buf = c.alloc<float>(tokens, shape.v_heads);
            auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
            const std::size_t wy_bytes = seppia::kernels::gdn::prefill_workspace_bytes(shape, tokens);
            auto wy_buf = wy_bytes > 0 ? c.alloc_ws(wy_bytes) : nn::Workspace{};
            if (!c.is_measuring()) {
                if (has_merged_ba && tokens > 1) {
                    seppia::kernels::gdn::compute_gates_strided(ba.data, ba_stride, lw.gdn.a_log,
                                                          lw.gdn.dt_bias, tokens, shape.v_heads,
                                                          g_buf.data, beta_buf.data, c.stream,
                                                          lw.gdn.a_is_neg_exp);
                } else {
                    seppia::kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias,
                                                tokens, shape.v_heads, g_buf.data, beta_buf.data,
                                                c.stream, lw.gdn.a_is_neg_exp);
                }
                for (const PrefillSlotSlice& sl : slices) {
                    float* const rec_slot = gdn_rec_slot_ptr(*state_, gi, sl.slot_id);
                    seppia::kernels::gdn::prefill(
                        shape, row_ptr(q_ptr, sl.offset, qkv_dim),
                        row_ptr(k_ptr, sl.offset, qkv_dim), row_ptr(v_ptr, sl.offset, qkv_dim),
                        qkv_dim, qkv_dim, qkv_dim, row_ptr(g_buf.data, sl.offset, shape.v_heads),
                        row_ptr(beta_buf.data, sl.offset, shape.v_heads), rec_slot, rec_slot,
                        row_ptr(core_out.data, sl.offset, val_dim), sl.tokens, c.stream,
                        wy_buf.data, wy_bytes);
                }
            }
        }
    }

    nn::QuantAct qx_out{};
    const bool use_strided_z = merged_qkvz && tokens > 1;
    const bool can_fused_out_quant =
        is_prefill && hc_write == nullptr && !norm_done && shape.head_dim == 128 &&
        (shape.v_heads == 8 || shape.v_heads == 16 || shape.v_heads == 32 || shape.v_heads == 64) &&
        tokens > seppia::kernels::dense::k_max_decode_m &&
        !uses_direct_dense_path(lw.gdn.out, tokens, cfg_.facts, cfg_.profile.precision.paths);
    weights::ActMode out_qkind =
        can_fused_out_quant
            ? gdn_out_fused_quant_kind(lw.gdn.out, tokens, cfg_.facts, cfg_.profile.precision.paths)
            : weights::ActMode::none;
    if (out_qkind != weights::ActMode::none && !lora_rows.empty()) {
        if (!c.is_measuring()) {
            perf::state().note_engine("lora_unfused_gdn_out", "adapter rows need the BF16 activation",
                                      perf::NoteSeverity::info);
        }
        out_qkind = weights::ActMode::none;
    }
    if (out_qkind == weights::ActMode::fp8) {
        const int m_pad = math::align_up(tokens, 16);
        auto out_fp8 = c.alloc<uint8_t>(m_pad, val_dim);
        auto out_sc = c.alloc<float>(m_pad, 1);
        if (!c.is_measuring()) {
            seppia::kernels::gdn::rms_norm_gated_sigmoid_quant_fp8(
                core_out.data, z_in, use_strided_z ? z_stride : val_dim, lw.gdn.norm_w, tokens,
                m_pad, shape.v_heads, shape.head_dim, shape.rms_eps, out_fp8.data, out_sc.data,
                c.stream);
        }
        qx_out = nn::QuantAct::fused(weights::ActMode::fp8, out_fp8.data, out_sc.data, tokens,
                                     val_dim);
        norm_done = true;
    } else if (out_qkind == weights::ActMode::int8) {
        auto out_i8 = c.alloc<int8_t>(tokens, val_dim);
        auto out_sc = c.alloc<float>(tokens, 1);
        if (!c.is_measuring()) {
            seppia::kernels::gdn::rms_norm_gated_sigmoid_quant_int8(
                core_out.data, z_in, use_strided_z ? z_stride : val_dim, lw.gdn.norm_w, tokens,
                shape.v_heads, shape.head_dim, shape.rms_eps, out_i8.data, out_sc.data, c.stream);
        }
        qx_out = nn::QuantAct::fused(weights::ActMode::int8, out_i8.data, out_sc.data, tokens,
                                     val_dim);
        norm_done = true;
    }

    if (!c.is_measuring() && !norm_done) {
        if (!is_prefill && seppia::kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const auto q8 = seppia::kernels::dense::q8_1_scratch(c.q8_ws);
            out_q8 = use_strided_z
                         ? seppia::kernels::gdn::rms_norm_gated_sigmoid_strided_q8(
                               core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream)
                         : seppia::kernels::gdn::rms_norm_gated_sigmoid_q8(
                               core_out.data, z_in, lw.gdn.norm_w, tokens * shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds,
                               c.stream);
        } else if (use_strided_z) {
            seppia::kernels::gdn::rms_norm_gated_sigmoid_strided(
                core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, c.stream);
        } else {
            seppia::kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    emit_attn_out(c, lw.gdn.out, core_out, out, out_q8, hc_write, qx_out.valid() ? &qx_out : nullptr,
                  is_prefill);
    add_lora(c, lw, &LoraSet::Layer::out, core_out, out, lora_rows);
    return out;
}

nn::Tensor<__nv_bfloat16> Model::run_qsa_layer(
    nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
    bool sparse_qsa, const DeferredStash* deferred, int slot_id, const int32_t* block_table,
    std::span<const PrefillSlotSlice> prefill_slices, const BatchStepSlots* batch_slots,
    const kernels::HcWriteSpec* hc_write, std::span<const nn::LowRankRows> lora_rows) const {
    const int tokens = x.rows;
    const QsaDims d = qsa_dims_of(model_);
    const seppia::kernels::attn::GqaShape shape = gqa_shape_of(model_);
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, pos0, block_table};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool is_packed = !prefill_slices.empty();

    auto out = hc_write == nullptr ? c.alloc<__nv_bfloat16>(tokens, model_.hidden)
                                   : nn::Tensor<__nv_bfloat16>{};
    auto tmp = c.scope();

    const bool any_sparse =
        d.top_blocks > 0 &&
        ((is_prefill && pos_dev == nullptr)
             ? std::any_of(slices.begin(), slices.end(),
                           [&](const PrefillSlotSlice& sl) noexcept {
                               return ((sl.start_pos + sl.tokens) / d.idx_ratio) > d.top_blocks;
                           })
             : sparse_qsa);
    const bool need_idx_q = any_sparse || c.is_measuring();
    const int idx_q_dim = d.idx_q_heads * d.idx_hd;
    const int idx_k_dim = d.idx_kv_heads * d.idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const auto idx_k_slice = (merged_idx_qk && !need_idx_q)
                                 ? weights::slice_rows(lw.qsa.idx_qk, idx_q_dim, idx_k_dim)
                                 : std::nullopt;
    const bool run_merged_idx_qk = merged_idx_qk && !idx_k_slice.has_value();
    const weights::Dense& idx_k_w = idx_k_slice.has_value() ? *idx_k_slice : lw.qsa.idx_k;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const auto qsa_ws = {merged_qkv ? &lw.qsa.qkv : &lw.qsa.q,
                         merged_qkv ? nullptr : &lw.qsa.k,
                         merged_qkv ? nullptr : &lw.qsa.v,
                         run_merged_idx_qk ? &lw.qsa.idx_qk : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                         run_merged_idx_qk ? nullptr : &idx_k_w};
    const bool q8_x = x_q8_ready || nn::prepare_shared_q8(c, x, qsa_ws);
    const nn::QuantAct qx_qsa =
        is_prefill
            ? nn::prepare_quant_act(c, x, qsa_ws, cfg_.facts, cfg_.profile.precision.paths)
            : nn::QuantAct{};

    const int qg_dim = d.q_heads * d.head_dim * 2;
    const int kv_dim = d.kv_heads * d.head_dim;
    const bool stash_k_idx = (deferred != nullptr && deferred->qsa_k_idx != nullptr);
    const int qsa_eff_sms = cfg_.facts.sms > 0 ? cfg_.facts.sms : 128;
    const auto is_par_idx_w = [&](const weights::Dense& w) noexcept {
        const int fp8_chk_m =
            (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                       : tokens;
        const bool w_no_splitk =
            (w.format == weights::QuantFormat::fp8)
                ? fp8_no_splitk(w, fp8_chk_m, cfg_.facts)
                : (seppia::kernels::dense::supports_mx_mma(w, tokens, cfg_.facts,
                                                   cfg_.profile.precision.paths)
                       ? mx_no_splitk(w, tokens, cfg_.facts, cfg_.profile.precision.paths)
                       : dense_no_splitk_non_fp8(w, tokens, qsa_eff_sms));
        return is_par_dense_fmt(w.format) && (seppia::kernels::dense::is_native_format(w.format) || q8_x) &&
               w_no_splitk &&
               dense_has_fast_decode(w, tokens, cfg_.facts, cfg_.profile.precision.paths);
    };
    const int qkv_fp8_chk_m =
        (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                   : tokens;
    const bool qkv_no_splitk =
        (lw.qsa.qkv.format == weights::QuantFormat::fp8)
            ? fp8_no_splitk(lw.qsa.qkv, qkv_fp8_chk_m, cfg_.facts)
            : (seppia::kernels::dense::supports_mx_mma(lw.qsa.qkv, tokens, cfg_.facts,
                                               cfg_.profile.precision.paths)
                   ? mx_no_splitk(lw.qsa.qkv, tokens, cfg_.facts, cfg_.profile.precision.paths)
                   : dense_no_splitk_non_fp8(lw.qsa.qkv, tokens, qsa_eff_sms));
    const bool solo_seal_wide = deferred && deferred->solo_stash;
    const bool fork_idx =
        !is_prefill && !solo_seal_wide &&
        (batch_slots != nullptr || tokens <= seppia::kernels::attn::k_gqa_max_m) &&
        !c.is_measuring() && state_->aux_stream && merged_qkv && qkv_no_splitk &&
        (seppia::kernels::dense::is_native_format(lw.qsa.qkv.format) || q8_x) &&
        dense_has_fast_decode(lw.qsa.qkv, tokens, cfg_.facts, cfg_.profile.precision.paths) &&
        lw.qsa.qkv.format != weights::QuantFormat::exl3 && lw.qsa.qkv.rows > 2048 &&
        (run_merged_idx_qk ? is_par_idx_w(lw.qsa.idx_qk)
                           : ((!need_idx_q || is_par_idx_w(lw.qsa.idx_q)) &&
                              is_par_idx_w(idx_k_w)));
    constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
    const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
    const cudaStream_t main_stream = c.stream;
    std::optional<cuda::StreamFork> idx_fork;
    QsaProjViews proj{.qg_row_stride = qg_dim, .k_src_stride = kv_dim, .v_src_stride = kv_dim,
                      .idx_src_stride = idx_q_dim, .need_split_qkv = merged_qkv && tokens > 1};
    nn::Tensor<__nv_bfloat16> q_idx{}, k_idx{};
    auto emit_idx_proj = [&]() {
        if (run_merged_idx_qk) {
            auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa, 0, is_prefill);
            proj.idx_src = qk_idx.data;
            proj.idx_src_stride = idx_q_dim + idx_k_dim;
            if (!stash_k_idx && tokens == 1 && (idx_q_dim & 7) == 0) {
                if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
                k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
            } else {
                if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                k_idx =
                    stash_k_idx
                        ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens, idx_k_dim}
                        : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
            }
        } else {
            if (need_idx_q) {
                q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa, 0, is_prefill);
                proj.idx_src = q_idx.data;
            }
            k_idx = stash_k_idx
                        ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens, idx_k_dim}
                        : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
            run_linear_bf16_prepared(c, idx_k_w, x, k_idx, q8_x, &qx_qsa, 0, is_prefill);
        }
    };
    auto emit_idx_on_aux = [&]() {
        c.stream = idx_fork->stream();
        emit_idx_proj();
        idx_fork->mark_done();
        c.stream = main_stream;
    };
    if (fork_idx) {
        idx_fork.emplace(main_stream, state_->aux_stream.get(), state_->fork_event,
                         state_->join_event);
        if (early_aux_fork) emit_idx_on_aux();
    }

    nn::Tensor<__nv_bfloat16> qkv{}, k{}, v{};
    if (merged_qkv) {
        qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa, 0, is_prefill);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        proj.qg = qkv.data;
        proj.k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        proj.v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        proj.qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        proj.k_src_stride = proj.v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        proj.qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa, 0, is_prefill).data;
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa, 0, is_prefill);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa, 0, is_prefill);
        proj.k_src = k.data;
        proj.v_src = v.data;
    }

    if (!fork_idx) {
        emit_idx_proj();
    } else if (!early_aux_fork) {
        emit_idx_on_aux();
    }
    if (idx_fork && !lora_rows.empty()) idx_fork->join();
    add_lora(c, lw, &LoraSet::Layer::in, x, qkv, lora_rows);

    const int q_dim = d.q_heads * d.head_dim;
    auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    const __nv_bfloat16* const gate_ptr = proj.qg ? (proj.qg + d.head_dim) : nullptr;
    const int gate_hs = 2 * d.head_dim;
    const int gate_rs = proj.qg_row_stride;
    proj.copy_k_idx = run_merged_idx_qk && (k_idx.data != proj.idx_src + idx_q_dim);
    const bool is_tree = (deferred != nullptr && deferred->tree_spec != nullptr);
    const int8_t* const tree_depth = is_tree ? deferred->tree_spec->depth : nullptr;

    bool attn_q8_ready = false;
    const bool want_o_q8 =
        !is_prefill && hc_write == nullptr && seppia::kernels::dense::can_prepare_q8_1(lw.qsa.o, tokens);
    if (!is_prefill && batch_slots != nullptr) {
        const auto q8 = q8_scratch_if(c, want_o_q8 && !c.is_measuring());
        attn_q8_ready = qsa_run_batch_decode(
            c, *state_, lw, model_, d, shape, full_idx, proj, *batch_slots, tokens, any_sparse,
            idx_fork ? &*idx_fork : nullptr, cfg_.facts.sms, q.data, k.data, v.data, q_idx.data,
            k_idx.data, attn_out.data, q8.qs, q8.ds);
    } else if (solo_seal_wide) {
        const auto q8 = q8_scratch_if(c, want_o_q8 && !c.is_measuring());
        attn_q8_ready = qsa_run_solo_seal_wide(
            c, *state_, lw, model_, d, shape, full_idx, proj, tokens, pos0, pos_dev, mrope_thw,
            any_sparse, block_table, cfg_.facts.sms, q.data, k.data, v.data, q_idx.data, k_idx.data,
            attn_out.data, q8.qs, q8.ds);
    } else if (!is_prefill && tokens <= seppia::kernels::attn::k_gqa_max_m) {
        const auto fi = static_cast<std::size_t>(full_idx);
        const SlotKvViews kv = slot_kv_views(*state_, full_idx, slot_id);
        if (!c.is_measuring()) {
            const int64_t rope_pos0 =
                static_cast<int64_t>(pos0) +
                state_->rope_pos_delta[static_cast<std::size_t>(slot_id)];
            const bool direct_kv = !kv::is_sealed(state_->kv.format) && d.head_dim <= 256 &&
                                   mrope_thw == nullptr && !state_->kv.resident.is_active();
            const bool skip_append = stash_k_idx && !any_sparse;
            const seppia::kernels::TreeSpec* const append_tree = is_tree ? deferred->tree_spec : nullptr;
            if (direct_kv) {
                const kernels::QsaDirectKvStore kv_store{
                    .k_cache = state_->kv.k_ptrs[fi], .v_cache = state_->kv.v_ptrs[fi],
                    .aux_cache = state_->kv.aux_ptrs[fi], .kv_fmt = state_->kv.format,
                    .kv_pos0 = pos_dev ? int64_t{0} : pos0, .kv_pos_dev = pos_dev,
                    .block_tables = block_table,
                    .max_pages_per_slot = state_->slots.max_pages_per_slot};
                kernels::qsa_qkv_prep_bf16(
                    proj.qg, proj.qg_row_stride, proj.k_src, proj.k_src_stride, proj.v_src,
                    proj.v_src_stride, lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data,
                    tokens, d.q_heads, d.kv_heads, d.head_dim, d.rotary_dim, model_.rms_norm_eps,
                    model_.rope_theta, pos_dev ? int64_t{0} : rope_pos0,
                    pos_dev ? (pos_dev + 1) : nullptr, true, c.stream, tree_depth, &kv_store);
            } else {
                qsa_prep_qkv(c, lw, model_, d, proj, proj.qg, proj.k_src, proj.v_src, q.data,
                             k.data, v.data, tokens, rope_pos0, pos_dev, mrope_thw, tree_depth);
            }
            if (idx_fork) idx_fork->join();
            qsa_prep_idx(c, lw, model_, d, proj, proj.idx_src, q_idx.data, k_idx.data, tokens, pos0,
                         pos_dev, any_sparse, tree_depth);
            if (direct_kv) {
                if (!skip_append) {
                    seppia::kernels::attn::qsa_index_append(
                        {.k_raw = k_idx.data, .k_norm_weight = lw.qsa.idx_k_norm,
                         .norm_eps = model_.rms_norm_eps, .rotary_dim = d.rotary_dim,
                         .rope_theta = model_.rope_theta, .head_dim = d.idx_hd,
                         .compress_ratio = d.idx_ratio, .tokens = tokens,
                         .pos0 = pos_dev ? 0 : pos0, .pos_dev = pos_dev, .k_raw_tail = kv.qsa_tail,
                         .k_pool_fp8 = static_cast<uint8_t*>(state_->kv.index_ptrs[fi]),
                         .save_tail = !stash_k_idx, .block_table = block_table,
                         .max_pages = state_->slots.max_pages_per_slot, .tree_spec = append_tree},
                        c.stream);
                }
            } else {
                qsa_pack_and_append(*state_, lw, model_, d, shape, full_idx, kv, k.data, v.data,
                                    k_idx.data, tokens, pos0, pos_dev, block_table, stash_k_idx,
                                    skip_append, false, c.stream, slot_id, append_tree);
            }
        }
        const bool alloc_sel = any_sparse || c.is_measuring();
        auto sel_blocks = alloc_sel ? c.alloc<int32_t>(tokens, d.top_blocks) : nn::Tensor<int32_t>{};
        auto sel_counts = alloc_sel ? c.alloc<int32_t>(tokens, 1) : nn::Tensor<int32_t>{};
        auto sel_ws =
            alloc_sel ? c.alloc_ws(seppia::kernels::attn::qsa_index_select_scratch_bytes(
                            tokens, state_->max_qsa_blocks))
                      : nn::Workspace{};
        auto dec_ws = c.alloc_ws(seppia::kernels::attn::gqa_decode_scratch_bytes(tokens, shape));
        if (!c.is_measuring()) {
            if (any_sparse) {
                qsa_select_blocks(*state_, d, full_idx, q_idx.data, tokens, pos0, pos_dev,
                                  state_->max_qsa_blocks, sel_ws, sel_blocks.data, sel_counts.data,
                                  is_tree, false, block_table, c.stream,
                                  is_tree ? deferred->tree_spec : nullptr);
            }
            if (state_->kv.resident.is_active() && block_table != nullptr && pos_dev == nullptr) {
                state_->kv.resident.resolve_and_copy_solo(
                    full_idx, pos0, tokens, block_table, state_->slots.max_pages_per_slot,
                    any_sparse ? sel_blocks.data : nullptr, any_sparse ? d.top_blocks : 0, false,
                    state_->kv.k_ptrs[fi], state_->kv.v_ptrs[fi], state_->kv.aux_ptrs[fi],
                    c.stream);
            }
            const auto q8 = q8_scratch_if(c, want_o_q8);
            const int decode_max_ctx =
                (!any_sparse && d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks)
                    ? std::min(state_->kv.max_ctx, d.idx_budget)
                    : state_->kv.max_ctx;
            attn_q8_ready = seppia::kernels::attn::gqa_decode(
                {.q = q.data, .gate = gate_ptr, .gate_head_stride = gate_hs,
                 .gate_row_stride = gate_rs, .m = tokens, .format = state_->kv.format,
                 .k_cache = state_->kv.k_ptrs[fi], .v_cache = state_->kv.v_ptrs[fi],
                 .aux_cache = state_->kv.aux_ptrs[fi], .k_sink = kv.k_sink, .v_sink = kv.v_sink,
                 .k_win = kv.k_win, .v_win = kv.v_win, .pos0 = pos_dev ? 0 : pos0,
                 .pos_dev = pos_dev, .max_ctx_tokens = decode_max_ctx,
                 .selected_blocks = any_sparse ? sel_blocks.data : nullptr,
                 .top_blocks = any_sparse ? d.top_blocks : 0, .compress_ratio = d.idx_ratio,
                 .budget_tokens = d.idx_budget, .scratch = dec_ws.data,
                 .scratch_bytes = dec_ws.bytes, .out = attn_out.data, .q8_qs = q8.qs,
                 .q8_ds = q8.ds,
                 .tree_attn_mask = is_tree ? deferred->tree_spec->attn_mask : nullptr,
                 .block_table = block_table, .max_pages = state_->slots.max_pages_per_slot,
                 .shape = shape, .sms = cfg_.facts.sms,
                 .res_table = state_->kv.resident.is_active()
                                  ? state_->kv.resident.res_table(full_idx)
                                  : nullptr,
                 .res_table_pages =
                     state_->kv.resident.is_active() ? state_->kv.resident.max_pages() : 0,
                 .tree_spec = is_tree ? deferred->tree_spec : nullptr},
                c.stream);
        }
    } else {
        qsa_run_prefill_slices(c, *state_, lw, model_, d, shape, full_idx, proj, slices, is_packed,
                               tokens, pos_dev, mrope_thw, any_sparse, sparse_qsa,
                               deferred != nullptr, stash_k_idx, tree_depth, cfg_.facts.l2_bytes,
                               cfg_.facts.cc(), q.data, k.data, v.data, q_idx.data, k_idx.data,
                               attn_out.data);
    }

    emit_attn_out(c, lw.qsa.o, attn_out, out, attn_q8_ready, hc_write, nullptr, is_prefill);
    add_lora(c, lw, &LoraSet::Layer::out, attn_out, out, lora_rows);
    return out;
}

void Model::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill,
                                       const float* cvec_dir, bool mask_inactive_rows,
                                       HcPrefillCache* hc_cache,
                                       const HcWeights* next_hc) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const seppia::kernels::moe::Shape shape = nn::moe_shape(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const seppia::kernels::moe::cache::Table& cache = lw.moe.cache;
    const bool use_spill_moe = (weights_->spill_moe != nullptr && lw.moe.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && state_->active_spill_prefill != nullptr &&
        state_->active_spill_prefill->is_staged();
    const int decode_limit = seppia::kernels::moe::decode_chunk_limit(lw.moe.experts, shape);
    const bool has_expert_lora = !lw.moe.expert_lora.empty();
    const int s8tc_chunk_m =
        (!is_prefill && !use_spill_moe && shape.top_k > 0)
            ? (cache.active()
                   ? std::min(decode_limit,
                              (cache.min_occupied_slots + cache.fetch_scratch_slots) / shape.top_k)
                   : decode_limit)
            : 0;
    const bool chunk_s8tc_decode =
        !is_prefill && !use_spill_moe && !has_expert_lora &&
        lw.moe.shared_gate_inp.rows == 1 && s8tc_chunk_m >= 2 && tokens > s8tc_chunk_m &&
        tokens <= k_max_step_rows &&
        seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, s8tc_chunk_m, shape);
    const bool can_s8tc =
        !is_prefill && !use_spill_moe && !has_expert_lora &&
        (chunk_s8tc_decode ||
         seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens, shape));
    const bool can_nvfp4 =
        !is_prefill && !use_spill_moe && !has_expert_lora &&
        seppia::kernels::moe::supports_nvfp4_bf16tc_decode(lw.moe.experts, tokens, shape);
    const bool allow_chunked_decode =
        (lw.moe.experts.w13_format == weights::QuantFormat::nvfp4 ||
         lw.moe.experts.w13_format == weights::QuantFormat::mxfp4);
    const bool use_prefill_moe =
        use_spill_moe
            ? (is_prefill &&
               (spill_staged_prefill || c.is_measuring() || tokens > moe::k_spill_max_decode_rows))
            : (!chunk_s8tc_decode &&
               nn::use_prefill_moe_path({.is_prefill = is_prefill,
                                         .tokens = tokens,
                                         .decode_limit = decode_limit,
                                         .cache_active = cache.active(),
                                         .live_slots = cache.min_occupied_slots,
                                         .fetch_scratch_slots = cache.fetch_scratch_slots,
                                         .experts = shape.experts,
                                         .top_k = shape.top_k,
                                         .allow_chunked_decode = allow_chunked_decode,
                                         .max_chunked_tokens = 128}));
    const bool piggyback_gate =
        !use_prefill_moe && lw.moe.shared_gate_inp.format == weights::QuantFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    const seppia::kernels::moe::SharedExpert sh_spec{lw.moe.shared_gate, lw.moe.shared_up,
                                             lw.moe.shared_down, shared_out.data};
    const bool use_sh9 =
        !use_prefill_moe && !use_spill_moe && !has_expert_lora && piggyback_gate && !cache.active() &&
        seppia::kernels::moe::supports_fused_s8tc_shared_decode(lw.moe.experts, sh_spec, tokens, shape);
    const bool fused_s8tc = !use_prefill_moe && can_s8tc;
    const bool fused_nvfp4 = !use_prefill_moe && !fused_s8tc && can_nvfp4;
    const bool fused_nvfp4_combine = fused_nvfp4 && tokens <= seppia::kernels::dense::k_max_decode_m;
    const bool shared_pair_mx =
        seppia::kernels::dense::supports_mx_mma_pair(lw.moe.shared_gate, lw.moe.shared_up, tokens,
                                             cfg_.facts, cfg_.profile.precision.paths);
    const int shared_fp8_m =
        (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                   : tokens;
    const bool shared_pair_fp8 =
        !shared_pair_mx && (!is_prefill || tokens <= k_fp8_decode_strip_m) &&
        supports_fp8_a16_pair(lw.moe.shared_gate, lw.moe.shared_up, shared_fp8_m);

    nn::Tensor<int32_t> top_idx{}, slot_idx{};
    nn::Tensor<float> top_wts{}, moe_acc{};
    nn::Tensor<__nv_bfloat16> up_act{};
    if (!use_prefill_moe) {
        top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        slot_idx =
            (cache.is_backed() || use_spill_moe) ? c.alloc<int32_t>(tokens, shape.top_k) : top_idx;
        top_wts = c.alloc<float>(tokens, shape.top_k);
        if (!fused_s8tc && !use_sh9 && (!fused_nvfp4 || fused_nvfp4_combine)) {
            if (fused_nvfp4_combine) {
                up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
            }
            moe_acc = c.alloc<float>(tokens, hidden);
        }
    }
    const bool shared_swiglu_q8 =
        seppia::kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate, lw.moe.shared_up, tokens);
    const bool shared_down_q8 = seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens);
    const bool q8_x_shared =
        !use_sh9 && (x_q8_ready ||
                     nn::prepare_shared_q8(c, x,
                                           {&lw.moe.shared_gate, &lw.moe.shared_up,
                                            piggyback_gate ? nullptr : &lw.moe.shared_gate_inp}));
    auto run_shared = [&](nn::Ctx& sc) {
        const bool q8_x = q8_x_shared;
        if (!piggyback_gate) {
            run_linear_bf16_prepared(sc, lw.moe.shared_gate_inp, x, shared_gate, q8_x, nullptr, 0,
                                     is_prefill);
        }
        bool gate_q8_ready = false;
        const int gate_q8_slot = 1;
        nn::Tensor<__nv_bfloat16> gate_buf{nullptr, tokens, lw.moe.shared_gate.rows};
        if (shared_pair_mx) {
            gate_buf = sc.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            auto mws_sc = sc.scope();
            const auto mws = alloc_mx_mma_ws(sc, lw.moe.shared_gate.rows, lw.moe.shared_gate.cols,
                                             tokens, cfg_.facts, true);
            if (!sc.is_measuring()) {
                seppia::kernels::dense::mx_mma_gate_up_bf16(x.data, tokens, lw.moe.shared_gate,
                                                    lw.moe.shared_up, gate_buf.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, sc.stream, mws);
            }
        } else if (shared_pair_fp8) {
            gate_buf = sc.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            auto fws_sc = sc.scope();
            const auto fws = alloc_fp8_a16_ws(sc, lw.moe.shared_gate.rows, lw.moe.shared_gate.cols,
                                              shared_fp8_m, cfg_.facts, true);
            if (!sc.is_measuring()) {
                for (int r0 = 0; r0 < tokens; r0 += k_fp8_decode_strip_m) {
                    const int cm = std::min(k_fp8_decode_strip_m, tokens - r0);
                    seppia::kernels::dense::fp8_a16_swiglu_bf16(
                        x.data + static_cast<std::size_t>(r0) * lw.moe.shared_gate.cols, cm,
                        lw.moe.shared_gate, lw.moe.shared_up,
                        gate_buf.data + static_cast<std::size_t>(r0) * lw.moe.shared_gate.rows,
                        lw.moe.shared_gate.rows, fws, cfg_.facts, cfg_.profile.precision.paths,
                        sc.stream);
                }
            }
        } else if ((q8_x || seppia::kernels::dense::is_native_format(lw.moe.shared_gate.format)) &&
                   seppia::kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up,
                                                        tokens)) {
            gate_q8_ready = shared_down_q8 && shared_swiglu_q8;
            if (!gate_q8_ready) gate_buf = sc.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            if (!sc.is_measuring()) {
                (void)seppia::kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, sc.stream, 0,
                    gate_q8_ready ? gate_q8_slot : -1, sc.q8_ws);
            }
        } else if (!is_prefill && tokens > seppia::kernels::dense::k_max_batch_decode_m &&
                   (seppia::kernels::dense::can_prepare_q8_1(
                        lw.moe.shared_gate, seppia::kernels::dense::k_max_batch_decode_m) ||
                    seppia::kernels::dense::is_native_format(lw.moe.shared_gate.format)) &&
                   seppia::kernels::dense::supports_gemv_swiglu(
                       lw.moe.shared_gate, lw.moe.shared_up,
                       seppia::kernels::dense::k_max_batch_decode_m) &&
                   seppia::kernels::dense::can_prepare_q8_1(
                       lw.moe.shared_down, seppia::kernels::dense::k_max_batch_decode_m)) {
            const int sh_strip = seppia::kernels::dense::k_max_batch_decode_m;
            const bool need_x_q8 =
                !seppia::kernels::dense::is_native_format(lw.moe.shared_gate.format) &&
                seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, sh_strip);
            const bool x_needs_sum =
                seppia::kernels::dense::q8_1_needs_sum(lw.moe.shared_gate.format) ||
                seppia::kernels::dense::q8_1_needs_sum(lw.moe.shared_up.format);
            const bool strip_gate_q8 =
                seppia::kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate, lw.moe.shared_up,
                                                           sh_strip);
            const bool down_needs_sum =
                seppia::kernels::dense::q8_1_needs_sum(lw.moe.shared_down.format);
            auto strip_gate_buf =
                strip_gate_q8 ? nn::Tensor<__nv_bfloat16>{}
                              : sc.alloc<__nv_bfloat16>(sh_strip, lw.moe.shared_gate.rows);
            if (!sc.is_measuring()) {
                for (int r0 = 0; r0 < tokens; r0 += sh_strip) {
                    const int cm = std::min(sh_strip, tokens - r0);
                    const __nv_bfloat16* const x_strip =
                        x.data + static_cast<std::size_t>(r0) * static_cast<std::size_t>(x.cols);
                    __nv_bfloat16* const out_strip =
                        shared_out.data +
                        static_cast<std::size_t>(r0) *
                            static_cast<std::size_t>(lw.moe.shared_down.rows);
                    if (need_x_q8) {
                        seppia::kernels::dense::prepare_q8_1(x_strip, cm, x.cols, x_needs_sum,
                                                             sc.q8_ws, sc.stream, 0);
                    }
                    (void)seppia::kernels::dense::gemv_swiglu_bf16_prepared(
                        x_strip, cm, x.cols, lw.moe.shared_gate, lw.moe.shared_up,
                        strip_gate_q8 ? nullptr : strip_gate_buf.data, cfg_.facts,
                        cfg_.profile.precision.paths, sc.stream, 0,
                        strip_gate_q8 ? gate_q8_slot : -1, sc.q8_ws);
                    if (!strip_gate_q8) {
                        seppia::kernels::dense::prepare_q8_1(
                            strip_gate_buf.data, cm, lw.moe.shared_down.cols, down_needs_sum,
                            sc.q8_ws, sc.stream, gate_q8_slot);
                    }
                    seppia::kernels::dense::gemv_bf16_prepared(
                        strip_gate_q8 ? nullptr : strip_gate_buf.data, cm, lw.moe.shared_down.cols,
                        lw.moe.shared_down, out_strip, cfg_.facts, cfg_.profile.precision.paths,
                        sc.stream, gate_q8_slot, sc.q8_ws);
                }
            }
            return;
        } else {
            const nn::QuantAct qx_sh =
                (is_prefill && tokens > seppia::kernels::dense::k_max_decode_m)
                    ? nn::prepare_quant_act(sc, x, {&lw.moe.shared_gate, &lw.moe.shared_up},
                                            cfg_.facts, cfg_.profile.precision.paths)
                    : nn::QuantAct{};
            gate_buf = run_linear_bf16_prepared(sc, lw.moe.shared_gate, x, q8_x, &qx_sh, 0,
                                                is_prefill);
            auto up_sc = sc.scope();
            auto up_buf =
                run_linear_bf16_prepared(sc, lw.moe.shared_up, x, q8_x, &qx_sh, 0, is_prefill);
            if (!sc.is_measuring()) {
                seppia::kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                            gate_buf.numel(), sc.stream);
            }
        }
        run_linear_bf16_prepared(sc, lw.moe.shared_down, gate_buf, shared_out, gate_q8_ready,
                                 nullptr, gate_q8_slot, is_prefill);
    };

    if (!use_prefill_moe) {
        const cudaStream_t main_stream = c.stream;
        const bool is_exl3_moe = lw.moe.experts.w13_format == weights::QuantFormat::exl3 ||
                                 lw.moe.experts.w2_format == weights::QuantFormat::exl3;
        const bool use_exl3_v2 = !use_spill_moe && !cache.active() && !has_expert_lora &&
                                 seppia::kernels::moe::exl3_supports_v2(lw.moe.experts, tokens, shape);
        SEPPIA_CHECK(!is_exl3_moe || use_exl3_v2,
                     "qwen4: EXL3 MoE decode requires V2-compatible 4-bit stripped experts");
        auto exl3_ws = use_exl3_v2
                           ? c.alloc_ws(seppia::kernels::moe::exl3_v2_scratch_bytes(tokens, shape))
                           : nn::Workspace{};
        auto sh9_ws =
            use_sh9 ? c.alloc_ws(seppia::kernels::moe::s8tc_decode_scratch_bytes(tokens, shape, sh_spec.inter()))
                    : nn::Workspace{};
        const bool fork_shared = !use_sh9 && static_cast<bool>(state_->aux_stream);
        nn::Workspace shared_ws{};
        if (fork_shared) {
            nn::Ctx sh_m = nn::Ctx::measure();
            run_shared(sh_m);
            shared_ws = c.alloc_ws(std::max<std::size_t>(sh_m.peak_bytes, 256));
        }
        const seppia::kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                          state_->moe_counters, state_->moe_counter_bytes};
        nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                    &cfg_.profile.precision.paths, shape};
        moe.lora = has_expert_lora ? &lw.moe.expert_lora : nullptr;
        if (c.is_measuring()) {
            if (!use_sh9 && !fork_shared) run_shared(c);
            if (!use_exl3_v2 && !use_sh9 && !fused_s8tc && !fused_nvfp4) {
                auto dec_sc = c.scope();
                moe.decode_chunked(c, nn::MoeDecodeArgs{.x = x, .ws = mws});
            }
            if (chunk_s8tc_decode) {
                auto tail_sc = c.scope();
                (void)c.alloc<float>(1, hidden);
                const nn::Tensor<const __nv_bfloat16> x_tail{x.data, 1, hidden};
                moe.decode_chunked(c, nn::MoeDecodeArgs{.x = x_tail, .ws = mws});
            }
            if (cache.is_backed() && weights_->moe_cache.floor_slots < shape.experts &&
                !nn::fits_moe_decode_cache(true, weights_->moe_cache.floor_slots,
                                           cache.fetch_scratch_slots, shape.experts, tokens,
                                           shape.top_k)) {
                auto prefill_sc = c.scope();
                auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
                moe.prefill(c, nn::MoePrefillArgs{.x = x,
                                                  .out = moe_bf16,
                                                  .cache = &cache,
                                                  .score = RouterScore::softmax});
            }
            return;
        }
        constexpr std::size_t k_early_fork_min_l2_bytes = std::size_t{32} << 20;
        const bool early_aux_fork = cfg_.facts.l2_bytes >= k_early_fork_min_l2_bytes;
        const auto mpol = nn::moe_launch_config(cfg_.facts, cfg_.profile.precision.paths);
        const bool use_pdl = mpol.pdl;
        const bool split_moe_fill =
            !use_spill_moe && !use_exl3_v2 && !use_sh9 && !chunk_s8tc_decode &&
            nn::can_split_moe_fill(
                tokens, cache, lw.moe.experts,
                {.fused_s8tc = fused_s8tc,
                 .aux_ready = fork_shared && early_aux_fork && state_->fork_event &&
                              state_->join_event,
                 .pdl = use_pdl});
        std::optional<cuda::StreamFork> shared_fork;
        auto launch_forked_shared = [&]() {
            nn::Ctx aux_ctx =
                nn::Ctx::over(shared_ws.data, shared_ws.bytes, shared_fork->stream(), {}, c.q8_ws);
            run_shared(aux_ctx);
            if (!split_moe_fill) {
                shared_fork->mark_done();
            }
        };
        if (fork_shared) {
            shared_fork.emplace(main_stream, state_->aux_stream.get(), state_->fork_event,
                                state_->join_event);
            if (early_aux_fork) launch_forked_shared();
        }
        const seppia::kernels::dense::Workspace rws{state_->router_scratch, state_->router_scratch_bytes,
                                            state_->router_counters, state_->router_counter_bytes};
        run_router_chunked(x.data, tokens, lw.moe.router_w, top_idx.data, top_wts.data, shape, rws,
                           piggyback_gate, lw.moe.shared_gate_inp.data, shared_gate.data,
                           cfg_.facts, cfg_.profile.precision.paths, c.stream);
        if (mask_inactive_rows && tokens > 1 && state_->step_in_dev != nullptr) {
            kernels::mask_inactive_router_rows(top_idx.data, top_wts.data, tokens, shape.top_k,
                                                  &state_->step_in_dev->active_rows, c.stream);
        }
        if (chunk_s8tc_decode) {
            if (shared_fork) {
                if (!early_aux_fork) launch_forked_shared();
                shared_fork->join();
            } else {
                run_shared(c);
            }
            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            const std::size_t hc_stride =
                static_cast<std::size_t>(hc_count) * static_cast<std::size_t>(hidden);
            const int num_chunks = balanced_chunk_count(tokens, s8tc_chunk_m);
            for (int ci = 0, r0 = 0; ci < num_chunks; ++ci) {
                const int cm = balanced_chunk_size(tokens, s8tc_chunk_m, ci);
                const std::size_t pair_off =
                    static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.top_k);
                const int32_t* const chunk_top = top_idx.data + pair_off;
                int32_t* const chunk_slot = slot_idx.data + pair_off;
                const float* const chunk_wts = top_wts.data + pair_off;
                if (cache.active()) {
                    seppia::kernels::moe::cache::remap(cache, chunk_top, cm * shape.top_k,
                                                       chunk_slot, c.stream, use_pdl);
                    seppia::kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
                }
                const int32_t* const chunk_exec = cache.active() ? chunk_slot : chunk_top;
                __nv_bfloat16* const chunk_hc_norm =
                    hc_norm_out.data != nullptr
                        ? (hc_norm_out.data + static_cast<std::size_t>(r0) * hc_stride)
                        : nullptr;
                if (seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, cm, shape)) {
                    const float* const chunk_slots_f32 = seppia::kernels::moe::up_down_s8tc_slots(
                        x_u16 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden), cm,
                        chunk_exec, chunk_wts, lw.moe.experts, mws, mpol, c.stream, shape, nullptr,
                        nullptr, nullptr, nullptr, nullptr);
                    (void)kernels::hc_post_combine_moe_slots(
                        hc_state.data + static_cast<std::size_t>(r0) * hc_stride, chunk_slots_f32,
                        chunk_exec, shape.top_k, shape.experts,
                        shared_out.data +
                            static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                        shared_gate.data + static_cast<std::size_t>(r0),
                        inject_w +
                            static_cast<std::size_t>(r0) * static_cast<std::size_t>(hc_count),
                        next_norm_w, chunk_hc_norm, cm, hidden, hc_count, model_.rms_norm_eps,
                        c.stream, nullptr, nullptr, cvec_dir);
                } else {
                    auto tail_sc = c.scope();
                    auto tail_acc = c.alloc<float>(cm, hidden);
                    const nn::Tensor<const __nv_bfloat16> x_tail{
                        x.data + static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                        cm, hidden};
                    moe.decode_chunked(c, nn::MoeDecodeArgs{.x = x_tail,
                                                            .idx = chunk_exec,
                                                            .wts = chunk_wts,
                                                            .out_f32 = tail_acc.data,
                                                            .ws = mws});
                    (void)kernels::hc_post_combine(
                        hc_state.data + static_cast<std::size_t>(r0) * hc_stride, tail_acc.data,
                        nullptr,
                        shared_out.data +
                            static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden),
                        shared_gate.data + static_cast<std::size_t>(r0),
                        inject_w +
                            static_cast<std::size_t>(r0) * static_cast<std::size_t>(hc_count),
                        next_norm_w, chunk_hc_norm, cm, hidden, hc_count, model_.rms_norm_eps,
                        c.stream, nullptr, nullptr, cvec_dir);
                }
                r0 += cm;
            }
            if (hc_cache != nullptr) hc_cache->valid = false;
            return;
        }
        const bool spill_wave_decode = use_spill_moe && tokens > moe::k_spill_max_decode_rows;
        cudaEvent_t down_ready = nullptr;
        if (use_spill_moe && !spill_wave_decode) {
            weights_->spill_moe->record_layer_ring(lw.moe.spill_index, tokens, top_idx.data,
                                                   slot_idx.data,
                                                   reinterpret_cast<const uint16_t*>(x.data),
                                                   c.stream, use_pdl);
        } else if (cache.active()) {
            seppia::kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k, slot_idx.data,
                                       c.stream, use_pdl);
            if (split_moe_fill) {
                seppia::kernels::moe::cache::fill_split(cache, cfg_.facts.sms, c.stream,
                                                state_->aux_stream.get(), state_->fork_event.get(),
                                                state_->join_event.get());
                down_ready = state_->join_event.get();
            } else {
                seppia::kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
            }
        }

        const int32_t* const exec_idx =
            (use_spill_moe || cache.active()) ? slot_idx.data : top_idx.data;
        const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
        const float* moe_slots_f32 = nullptr;
        const bool fused_nvfp4_hc_write =
            fused_nvfp4_combine && next_norm_w == nullptr && cvec_dir == nullptr &&
            hc_count == k_hc_count && shared_out.cols == hidden && shared_gate.cols == 1;
        if (spill_wave_decode) {
            for (int row0 = 0; row0 < tokens; row0 += moe::k_spill_max_decode_rows) {
                const int wave = moe::spill_decode_wave_rows(tokens, row0);
                const std::size_t x_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(hidden);
                const std::size_t k_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(shape.top_k);
                weights_->spill_moe->record_layer_ring(
                    lw.moe.spill_index, wave, top_idx.data + k_off, slot_idx.data + k_off,
                    x_u16 + x_off, c.stream, use_pdl, row0 == 0);
                const nn::Tensor<const __nv_bfloat16> x_wave{x.data + x_off, wave, hidden};
                moe.decode_chunked(c, nn::MoeDecodeArgs{.x = x_wave,
                                                        .idx = slot_idx.data + k_off,
                                                        .wts = top_wts.data + k_off,
                                                        .out_f32 = moe_acc.data + x_off,
                                                        .ws = mws,
                                                        .lora_idx = top_idx.data + k_off});
                const bool is_last_wave = (row0 + wave >= tokens);
                weights_->spill_moe->record_layer_merge(
                    lw.moe.spill_index, wave, top_idx.data + k_off, top_wts.data + k_off,
                    moe_acc.data + x_off, false, nullptr, 0, c.stream, use_pdl, is_last_wave);
            }
        } else if (use_exl3_v2) {
            moe_slots_f32 = seppia::kernels::moe::exl3_up_down_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, exl3_ws.data, exl3_ws.bytes,
                mpol, c.stream, shape);
        } else if (use_sh9) {
            const seppia::kernels::moe::Workspace mws_sh9{sh9_ws.data, sh9_ws.bytes, state_->moe_counters,
                                                  state_->moe_counter_bytes};
            const auto q8_in = q8_scratch_if(c, x_q8_ready, 0);
            moe_slots_f32 = seppia::kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws_sh9, mpol, c.stream,
                shape, nullptr, q8_in.qs, q8_in.ds, &sh_spec);
        } else if (fused_s8tc) {
            const bool shared_gate_emits_slot1 =
                !shared_pair_mx && !shared_pair_fp8 && shared_swiglu_q8 &&
                (x_q8_ready || seppia::kernels::dense::is_native_format(lw.moe.shared_gate.format));
            const bool aux_writes_q8_slot0 =
                fork_shared &&
                ((!x_q8_ready && (seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, tokens) ||
                                  seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_up, tokens))) ||
                 (shared_down_q8 && !shared_gate_emits_slot1));
            const auto q8_in = q8_scratch_if(c, x_q8_ready && !aux_writes_q8_slot0, 0);
            moe_slots_f32 = seppia::kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream, shape,
                nullptr, q8_in.qs, q8_in.ds, nullptr, down_ready);
            if (split_moe_fill && shared_fork) {
                shared_fork->release_join();
            }
        } else if (fused_nvfp4_combine) {
            auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
            seppia::kernels::moe::up_nvfp4_bf16tc(x_u16, tokens, exec_idx, lw.moe.experts, act_u16, &mws,
                                          mpol, c.stream, shape);
            if (!fused_nvfp4_hc_write) {
                seppia::kernels::moe::down_nvfp4_bf16tc(act_u16, tokens, exec_idx, top_wts.data,
                                                lw.moe.experts, nullptr, nullptr, moe_acc.data,
                                                nullptr, nullptr, mws, mpol, c.stream, shape);
            }
        } else if (fused_nvfp4) {
            moe_slots_f32 = seppia::kernels::moe::up_down_nvfp4_slots(
                x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream, shape,
                nullptr);
        } else {
            moe.decode_chunked(c, nn::MoeDecodeArgs{.x = x,
                                                    .idx = exec_idx,
                                                    .wts = top_wts.data,
                                                    .out_f32 = moe_acc.data,
                                                    .ws = mws,
                                                    .lora_idx = top_idx.data});
            if (use_spill_moe) {
                weights_->spill_moe->record_layer_merge(lw.moe.spill_index, tokens, top_idx.data,
                                                        top_wts.data, moe_acc.data, false, nullptr,
                                                        0, c.stream, use_pdl);
            }
        }
        if (!use_sh9 && !split_moe_fill) {
            if (shared_fork) {
                if (!early_aux_fork) launch_forked_shared();
                shared_fork->join();
            } else {
                run_shared(c);
            }
        }
        if (fused_nvfp4_hc_write) {
            seppia::kernels::moe::down_nvfp4_bf16tc_hc_write(
                reinterpret_cast<const uint16_t*>(up_act.data), tokens, exec_idx, top_wts.data,
                lw.moe.experts,
                {.hc_state = hc_state.data, .hc_inject = inject_w, .y_shared = shared_out.data,
                 .shared_gate = shared_gate.data, .hc_count = hc_count},
                mws, mpol, c.stream, shape);
            if (hc_cache != nullptr) hc_cache->valid = false;
            return;
        }
        const auto q8 = q8_scratch_if(c, want_next_hc_q8 && next_norm_w != nullptr &&
                                      hc_norm_out.data != nullptr);
        next_hc_q8_ready =
            moe_slots_f32 != nullptr
                ? kernels::hc_post_combine_moe_slots(
                      hc_state.data, moe_slots_f32, exec_idx, shape.top_k, shape.experts,
                      shared_out.data, shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                      tokens, hidden, hc_count, model_.rms_norm_eps, c.stream, q8.qs, q8.ds,
                      cvec_dir)
                : kernels::hc_post_combine(
                      hc_state.data, moe_acc.data, nullptr, shared_out.data, shared_gate.data,
                      inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                      model_.rms_norm_eps, c.stream, q8.qs, q8.ds, cvec_dir);
        if (hc_cache != nullptr) hc_cache->valid = false;
        return;
    }

    run_shared(c);

    nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                &cfg_.profile.precision.paths, shape};
    moe.lora = has_expert_lora ? &lw.moe.expert_lora : nullptr;
    const seppia::kernels::moe::cache::Table* const cache_ptr =
        (!use_spill_moe && cache.is_backed()) ? &cache : nullptr;
    weights::PrefillMissStage spill_stage{};
    const weights::PrefillMissStage* spill_stage_ptr = nullptr;
    nn::Tensor<int32_t> spill_top_idx{};
    if (use_spill_moe) {
        if (!c.is_measuring() && spill_staged_prefill) {
            spill_stage =
                state_->active_spill_prefill->stage_layer(lw.moe.spill_index, c.stream);
        }
        spill_stage_ptr = &spill_stage;
        spill_top_idx = c.alloc<int32_t>(tokens, shape.top_k);
    }
    if (hc_cache != nullptr && moe.can_prefill_routed(tokens, cache_ptr, spill_stage_ptr)) {
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, hidden);
        moe.prefill_routed(c, nn::MoePrefillArgs{
                                  .x = x,
                                  .down_out = down_buf,
                                  .wts_out = wts,
                                  .cache = cache_ptr,
                                  .score = RouterScore::softmax,
                                  .prefill_miss_stage = spill_stage_ptr,
                                  .top_idx_out = use_spill_moe ? spill_top_idx.data : nullptr});
        if (!c.is_measuring() && spill_staged_prefill) {
            state_->active_spill_prefill->record_pe128(lw.moe.spill_index, tokens,
                                                       spill_top_idx.data, c.stream);
        }
        kernels::HcReadPrefillArgs ra{};
        ra.hc_state = hc_state.data;
        ra.tokens = tokens;
        ra.moe_down_bf16 = down_buf.data;
        ra.moe_wts = wts.data;
        ra.moe_top_k = shape.top_k;
        ra.shared_out = shared_out.data;
        ra.shared_gate_logit = shared_gate.data;
        ra.inject_in = inject_w;
        ra.cvec_dir = cvec_dir;
        emit_hc_read_prefill(c, ra, *hc_cache, next_hc, true, true);
        return;
    }

    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    moe.prefill(c, nn::MoePrefillArgs{
                       .x = x,
                       .out = moe_bf16,
                       .cache = cache_ptr,
                       .score = RouterScore::softmax,
                       .prefill_miss_stage = spill_stage_ptr,
                       .top_idx_out = use_spill_moe ? spill_top_idx.data : nullptr});
    if (!c.is_measuring() && spill_staged_prefill) {
        state_->active_spill_prefill->record_pe128(lw.moe.spill_index, tokens, spill_top_idx.data,
                                                   c.stream);
    }

    if (!c.is_measuring()) {
        kernels::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                                    nullptr, nullptr, cvec_dir);
    }
    if (hc_cache != nullptr) hc_cache->valid = false;
}

void Model::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, const DeferredStash* deferred,
                             uint16_t* taps_out, const int32_t* ple_tokens_dev, int slot_id,
                             const int32_t* block_table,
                             std::span<const PrefillSlotSlice> prefill_slices,
                             const BatchStepSlots* batch_slots, HcPrefillCache* hc_cache,
                             const HcWeights* next_hc,
                             std::span<const nn::LowRankRows> lora_rows) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int full_iv = eff_full_interval(model_);

    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, deferred, ple_tokens_dev, slot_id, prefill_slices,
                      batch_slots, is_prefill);
        hc_norm_valid = false;
        hc_q8_valid = false;
        if (hc_cache != nullptr) hc_cache->valid = false;
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj_local = (hc_cache != nullptr) ? nn::Tensor<float>{}
                                               : c.alloc<float>(tokens, hc_count);
        float* const inj_ptr =
            (hc_cache != nullptr) ? hc_cache->inj[hc_cache->inj_slot] : inj_local.data;
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? nn::any_dp4a_weight(tokens,
                                       {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                        lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                        lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                        lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : nn::any_dp4a_weight(tokens,
                                       {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                        lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                        lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready, hc_cache, is_prefill);
        const weights::Dense& attn_out_w = lw.full_attn ? lw.qsa.o : lw.gdn.out;
        const int hc_write_fp8_m =
            (!is_prefill && tokens <= k_max_step_rows) ? std::min(tokens, k_fp8_decode_strip_m)
                                                       : tokens;
        bool use_hc_write =
            hc_cache == nullptr && !is_prefill && hc_count == k_hc_count &&
            tokens <= k_max_step_rows &&
            seppia::kernels::dense::supports_fp8_a16(attn_out_w, hc_write_fp8_m) &&
            hc_uses_norm_down_fp8(lw.hc_mlp, tokens, hidden, eff_hc_lowrank(model_), true, false);
        if (use_hc_write && !lora_rows.empty()) {
            if (!c.is_measuring()) {
                perf::state().note_engine("lora_unfused_hc_write", "adapter rows need the BF16 activation",
                                          perf::NoteSeverity::info);
            }
            use_hc_write = false;
        }
        const kernels::HcWriteSpec hc_write_spec{hc_state.data, inj_ptr};
        const kernels::HcWriteSpec* const hc_write_ptr = use_hc_write ? &hc_write_spec : nullptr;
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa, deferred, slot_id,
                                block_table, prefill_slices, batch_slots, hc_write_ptr, lora_rows)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                deferred, slot_id, prefill_slices, batch_slots, hc_write_ptr,
                                lora_rows);
        hc_q8_valid = false;
        if (hc_cache != nullptr) {
            kernels::HcReadPrefillArgs ra{};
            ra.hc_state = hc_state.data;
            ra.tokens = tokens;
            ra.block_bf16 = attn_out.data;
            ra.inject_in = inj_ptr;
            emit_hc_read_prefill(c, ra, *hc_cache, &lw.hc_mlp, true, true);
            hc_norm_valid = false;
        } else if (use_hc_write) {
            hc_norm_valid = false;
        } else {
            if (!c.is_measuring()) {
                const auto q8 = q8_scratch_if(c, !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens));
                hc_q8_valid = kernels::hc_post_combine(
                    hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj_ptr,
                    lw.hc_mlp.norm, hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                    c.stream, q8.qs, q8.ds);
            }
            hc_norm_valid = true;
        }
    }

    {
        auto sc = c.scope();
        auto inj_local = (hc_cache != nullptr) ? nn::Tensor<float>{}
                                               : c.alloc<float>(tokens, hc_count);
        float* const inj_ptr =
            (hc_cache != nullptr) ? hc_cache->inj[hc_cache->inj_slot] : inj_local.data;
        const bool want_mlp_q8 =
            !is_prefill &&
            (nn::any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
             seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens,
                                                      nn::moe_shape(model_)));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_mlp_q8, nullptr, 0, -1, x_q8_ready,
                            hc_cache, is_prefill);
        bool next_q8 = false;
        const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(layer_idx);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj_ptr, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill, cvec_dir, batch_slots != nullptr, hc_cache,
                            next_hc);
        hc_norm_valid = (hc_cache == nullptr) && (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}

const int32_t* Model::slot0_block_table() const noexcept {
    if (!state_ || !state_->batch_pool_initialized || state_->slots.dev_block_tables == nullptr ||
        state_->slots.max_pages_per_slot <= 0 || state_->slots.host_slot_pages.empty() ||
        state_->slots.host_slot_pages[0].empty()) {
        return nullptr;
    }
    return state_->slots.dev_block_tables;
}

void Model::seal_step_all_layers(int m, const int32_t* block_table,
                                 cudaStream_t stream) const {
    if (!kv::is_sealed(state_->kv.format) || state_->kv.num_layers <= 0) return;
    spec::commit_gqa_solo(state_->kv.gqa_commit_target(state_->seal_kv_stash, gqa_shape_of(model_)),
                          0,
                          state_->step_in_dev ? state_->step_in_dev->pos : nullptr, m, false, true,
                          nullptr, block_table, state_->slots.max_pages_per_slot, stream);
}

bool Model::wants_sparse_qsa(int max_kv_tokens) const noexcept {
    const QsaDims d = qsa_dims_of(model_);
    return d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks &&
           (force_sparse_qsa_warmup_ || max_kv_tokens > d.idx_budget);
}

bool Model::can_overlap_draft_ctx_proj(int rows) const noexcept {
    if (drafter_ == nullptr || num_taps_ <= 0 || !state_ || !state_->draft_bg_stream) return false;
    const int last_tap = drafter_->last_tap_layer();
    return last_tap >= 0 && last_tap + 1 < model_.num_layers &&
           drafter_->supports_bg_context_proj(rows);
}

uint8_t Model::current_step_flags(bool paged, bool sparse_qsa,
                                         bool draft_ctx_proj) const noexcept {
    uint8_t flags = paged ? k_step_flag_paged : 0u;
    if (edit_plan_.kind != weights::edit::Kind::none) flags |= k_step_flag_cvec_steer;
    if (sparse_qsa) flags |= k_step_flag_sparse_qsa;
    if (draft_ctx_proj) flags |= k_step_flag_draft_ctx_proj;
    if (state_ != nullptr && state_->kv.resident.is_active()) flags |= k_step_flag_kv_resident;
    return flags;
}

void Model::set_l2_window_suspended(bool suspend) noexcept {
    if (!state_) return;
    state_->l2_persist.set_suspended(suspend, stream_.get(),
                                     state_->aux_stream ? state_->aux_stream.get() : nullptr);
}

void Model::forward_step(nn::Ctx& c, const nn::StepKey& key,
                                const nn::BatchRequest* batch_req) const {
    const int rows = static_cast<int>(key.bucket_rows);
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const bool is_batch = (key.step_kind == static_cast<uint8_t>(nn::StepKind::batch_verify));
    const bool is_solo_mega =
        (key.step_kind == static_cast<uint8_t>(nn::StepKind::solo_drafter_mega));
    const bool is_deferred =
        (key.step_kind != static_cast<uint8_t>(nn::StepKind::linear_decode));
    const bool use_tree_spec = (!is_batch && is_deferred && rows <= k_qwen4_max_tree_nodes);
    const bool solo_stash =
        step_key_uses_solo_stash(key, state_->kv.format, state_->kv.num_layers);
    if (solo_stash && !c.is_measuring()) {
        SEPPIA_CHECK(state_->has_solo_stash(rows), "qwen4: incomplete solo verification storage");
    }
    const int capture_slots =
        is_batch ? std::min<int>({state_->slots.max_slots, rows,
                                  std::max<int>(1, static_cast<int>(key.bucket_slots))})
                 : 1;
    const seppia::kernels::SlotInput* const slots_dev =
        is_batch ? sampler_.slot_inputs_dev() : nullptr;
    const seppia::kernels::TreeSpec* const batch_slot_trees_dev =
        (is_batch && step_key_batch_tree(key)) ? state_->dev_batch_slot_trees : nullptr;
    const BatchStepSlots batch_slots_val{
        slots_dev, capture_slots, batch_slot_trees_dev,
        state_->step_in_dev ? state_->step_in_dev->slot_rope_deltas : nullptr};
    const BatchStepSlots* const batch_slots_ptr = is_batch ? &batch_slots_val : nullptr;

    if (!c.is_measuring()) {
        if (is_batch && state_->slots.dev_block_tables != nullptr &&
            state_->slots.max_pages_per_slot > 0) {
            seppia::kernels::attn::patch_block_tables(state_->slots.dev_block_tables,
                                                      state_->slots.max_pages_per_slot, slots_dev,
                                                      capture_slots, c.stream);
        }
        if (is_batch && state_->step_in_dev != nullptr && state_->dev_batch_tokens != nullptr) {
            const bool batch_tree = step_key_batch_tree(key);
            spec::BatchStepPlan patch_plan{};
            patch_plan.exec_rows = rows;
            patch_plan.capture_slots = capture_slots;
            patch_plan.use_batch_tree = batch_tree;
            patch_plan.use_device_trees = batch_tree;
            patch_plan.use_device_drafts = !batch_tree;
            const spec::BatchStepStage patch_stage{
                .sampler = &sampler_,
                .stream = c.stream,
                .dev_tokens = state_->dev_batch_tokens,
                .dev_trees = state_->dev_batch_slot_trees,
                .dev_src_tokens_ptr = &state_->step_in_dev->dev_draft_tokens,
                .dev_src_stride = &state_->step_in_dev->dev_draft_stride,
                .dev_src_trees_ptr = &state_->step_in_dev->dev_draft_slot_trees,
                .dev_src_slot_idx = state_->step_in_dev->draft_src_idx,
            };
            spec::emit_batch_step_patch(patch_plan, patch_stage);
        }
    }

    const DeferredStash def{
        .use_banks = true,
        .solo_stash = solo_stash,
        .ple_conv_in = state_->ple_conv_in_stash,
        .qsa_k_idx = state_->qsa_k_idx_stash.data(),
        .tree_spec = use_tree_spec ? state_->dev_tree_spec : nullptr,
    };
    const DeferredStash* const def_ptr = is_deferred ? &def : nullptr;

    const int32_t* const tok_dev =
        is_batch ? state_->dev_batch_tokens
                 : (use_tree_spec ? (state_->dev_tree_spec ? state_->dev_tree_spec->tokens : nullptr)
                                  : (state_->step_in_dev ? state_->step_in_dev->tokens : nullptr));
    const int64_t* const pos_dev =
        is_batch ? nullptr : (state_->step_in_dev ? state_->step_in_dev->pos : nullptr);

    nn::Tensor<__nv_bfloat16> hc_state =
        (is_batch && rows > k_max_step_rows)
            ? c.alloc<__nv_bfloat16>(rows, hc_dim)
            : nn::Tensor<__nv_bfloat16>{state_->dev_hc_mid, rows, hc_dim};
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{
                is_batch ? state_->dev_batch_embed_stage : state_->dev_embed_stage, rows, hidden};
        } else {
            nn::Embedding emb{.table = weights_->embed, .paths = &cfg_.profile.precision.paths};
            emb_out = emb(c, tok_dev, rows);
        }
        if (!c.is_measuring()) {
            kernels::broadcast_hc_init(emb_out.data, hc_state.data, rows, hidden, hc_count,
                                          c.stream);
        }
    }

    const bool has_fp8_hc =
        (!weights_->layers.empty() &&
         (weights_->layers[0].hc_attn.down.format == weights::QuantFormat::fp8 ||
          weights_->layers[0].hc_attn.down_inject.format == weights::QuantFormat::fp8 ||
          weights_->layers[0].hc_attn.up.format == weights::QuantFormat::fp8)) ||
        weights_->hc_head.down.format == weights::QuantFormat::fp8 ||
        weights_->hc_head.up.format == weights::QuantFormat::fp8;
    HcPrefillCache hc_cache =
        (!has_fp8_hc && rows >= k_hc_prefill_min_tokens)
            ? init_hc_prefill_cache(c, rows,
                                    std::min(rows, seppia::kernels::dense::k_max_batch_decode_m))
            : HcPrefillCache{};
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm = hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{}
                                    : c.alloc<__nv_bfloat16>(rows, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;

    const QsaDims d = qsa_dims_of(model_);
    const bool sparse_qsa =
        step_key_sparse_qsa(key) && d.top_blocks > 0 && state_->max_qsa_blocks > d.top_blocks;
    const int32_t* const bt0 =
        (!is_batch && step_key_paged(key) && state_->slots.dev_block_tables != nullptr &&
         state_->slots.max_pages_per_slot > 0)
            ? state_->slots.dev_block_tables
            : nullptr;
    uint16_t* const taps_out =
        (num_taps_ > 0) ? (is_batch ? state_->dev_batch_taps : state_->dev_taps) : nullptr;
    const int bg_proj_after_layer =
        (!c.is_measuring() && step_key_draft_ctx_proj(key) && taps_out != nullptr &&
         can_overlap_draft_ctx_proj(rows))
            ? (drafter_->last_tap_layer() + 1)
            : -1;
    std::optional<cuda::StreamFork> bg_proj_fork;
    std::array<nn::LowRankRows, k_max_dynamic_loras> lora_parts{};
    const std::size_t lora_count = step_key_has_loras(key) ? weights_->loras.count : 0;
    for (std::size_t i = 0; i < lora_count; ++i) {
        lora_parts[i] = {i, 0, rows, c.is_measuring() ? nullptr : state_->step_in_dev->lora_scales[i]};
    }
    const std::span<const nn::LowRankRows> lora_rows(lora_parts.data(), lora_count);

    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  hc_cache.enabled ? nullptr : next_layer_norm_w(il, model_.num_layers, true, rows),
                  hc_cache.enabled ? false
                                   : next_layer_wants_hc_q8(il, model_.num_layers, true, rows),
                  0, pos_dev, nullptr, false, sparse_qsa, def_ptr, taps_out, tok_dev, 0, bt0, {},
                  batch_slots_ptr, hc_cache_ptr,
                  hc_cache.enabled ? next_layer_hc(il, model_.num_layers) : nullptr, lora_rows);
        if (il == bg_proj_after_layer) {
            bg_proj_fork.emplace(c.stream, state_->draft_bg_stream.get(), state_->draft_fork_event,
                                 state_->draft_join_event);
            drafter_->emit_graph_context_proj(taps_out, rows, bg_proj_fork->stream());
            bg_proj_fork->mark_done();
        }
    }

    static_assert(k_max_decode_m <= seppia::kernels::attn::k_gqa_max_m);
    if (!is_batch && !solo_stash && !c.is_measuring()) {
        seal_step_all_layers(rows, bt0, c.stream);
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? taps_out : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8, hc_cache_ptr, false);

    const bool is_argmax_head =
        key.head_kind == static_cast<uint8_t>(nn::StepHeadKind::pruned_argmax);
    const bool is_topk_head =
        key.head_kind == static_cast<uint8_t>(nn::StepHeadKind::pruned_topk);
    const bool is_prefill_last = (key.head_kind == k_head_prefill_last);
    const int fast_top_k = is_argmax_head ? 1 : (is_topk_head ? k_graph_top_k : 0);
    const nn::HeadSamplePath head_path =
        fast_top_k > 0
            ? nn::pick_head_path(nn::HeadSampleQuery{
                  .m = rows,
                  .top_k = fast_top_k,
                  .pruned_max_m = std::max(rows, seppia::kernels::head::pruned::k_max_batch_rows),
                  .pruned_max_k = k_graph_top_k,
                  .has_pruned =
                      c.is_measuring() ? can_use_pruned_unembed() : state_->pruned_head.ready,
                  .has_s8tc_q6k =
                      seppia::kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, rows, fast_top_k),
                  .has_exl3_topk =
                      seppia::kernels::dense::exl3_supports_gemv_topk(weights_->lm_head, 1, fast_top_k),
              })
            : nn::HeadSamplePath::dense_logits;

    if (is_batch) {
        nn::BatchRequest eff_req = batch_req != nullptr ? *batch_req : nn::BatchRequest{};
        eff_req.bucket_slots = capture_slots;
        eff_req.verify_bucket_rows = rows;
        if (eff_req.active_slots <= 0) eff_req.active_slots = capture_slots;
        if (eff_req.total_rows <= 0) eff_req.total_rows = rows;

        models::emit_lm_head(
            c, make_lm_head(), final_h,
            LmHeadEmitArgs{
                .path = head_path,
                .prefill_last = is_prefill_last,
                .top_k = std::max(1, fast_top_k),
                .active_rows_dev =
                    state_->step_in_dev != nullptr ? &state_->step_in_dev->active_rows : nullptr,
                .slots_dev = slots_dev,
                .capture_slots = capture_slots,
                .pruned = &state_->pruned_head,
                .round_bf16_out = false,
                .logits_dev = state_->dev_batch_logits,
                .sampler = is_prefill_last ? nullptr : &sampler_,
                .batch_req = is_prefill_last ? nullptr : &eff_req,
                .batch_slot_trees_dev = batch_slot_trees_dev,
                .apply_logit_modifiers = true,
            });
        if (!c.is_measuring()) {
            if (bg_proj_fork) bg_proj_fork->join();
            const seppia::kernels::SlotTreeCommit* const commits_dev =
                batch_slot_trees_dev != nullptr ? sampler_.slot_tree_commits_dev() : nullptr;
            emit_batch_deferred_commit(*state_, *weights_, model_, slots_dev,
                                       sampler_.slot_accepted_tokens_dev(), commits_dev,
                                       capture_slots, c.stream);
        }
    } else {
        models::emit_lm_head(
            c, make_lm_head(), final_h,
            LmHeadEmitArgs{
                .path = head_path,
                .top_k = std::max(1, fast_top_k),
                .pruned = &state_->pruned_head,
                .active_k_dev = (is_solo_mega && is_topk_head && state_->step_in_dev != nullptr)
                                    ? &state_->step_in_dev->solo_args.top_k
                                    : nullptr,
                .round_bf16_out = false,
                .logits_dev = state_->dev_logits,
                .solo_ids_out =
                    is_argmax_head ? (state_->step_out_dev ? state_->step_out_dev->argmax_tokens
                                                           : state_->dev_argmax)
                                   : state_->dev_topk_ids,
                .solo_vals_out = is_topk_head ? state_->dev_topk_vals : nullptr,
            });

        if (is_solo_mega && !c.is_measuring()) {
            const auto* tspec = state_->dev_tree_spec;
            auto* out_dev = state_->step_out_dev;
            if (is_argmax_head) {
                seppia::kernels::head::verify_accept_tree_greedy(
                    out_dev->argmax_tokens, tspec, &out_dev->solo_out.accept, &out_dev->tree_commit,
                    out_dev->solo_out.emitted, c.stream);
            } else {
                kernels::verify_accept_tree_topk_dev(
                    state_->dev_topk_ids, state_->dev_topk_vals, k_graph_top_k, tspec,
                    &state_->step_in_dev->solo_args, &out_dev->solo_out.accept,
                    &out_dev->tree_commit, out_dev->solo_out.emitted, c.stream);
            }
            if (bg_proj_fork) bg_proj_fork->join();
            emit_solo_deferred_commit(
                *state_, *weights_, model_, num_taps_, rows, 0,
                &state_->step_in_dev->solo_args.commit_pos0, &out_dev->tree_commit.count,
                &out_dev->tree_commit, taps_out != nullptr, taps_out, true, bt0, c.stream);
        }
    }

    if (bg_proj_fork) bg_proj_fork->join();
}

cuda::GraphOutcome Model::run_step_graph(nn::StepKey key, bool allow_graph,
                                         const nn::BatchRequest* batch_req, int solo_slot) {
    Stream s = stream_.get();
    if (weights_->loras.count > 0 &&
        bind_step_loras(state_->slot_loras, batch_req, solo_slot,
                        state_->step_io.in_host()->lora_scales)) {
        key.family_bits |= k_step_family_loras;
    }
    if (allow_graph && graphs_enabled_ && state_->has_ple && !weights_->ple_uva.active()) {
        const int slot = static_cast<int>(step_key_ple_slot(key));
        SEPPIA_CHECK(slot >= 0 && slot < PleStagingRing::k_slots &&
                         slot == state_->ple_ring.active_slot() &&
                         state_->ple_dev_raw[static_cast<std::size_t>(slot)].data() != nullptr,
                     "qwen4::run_step_graph: staged PLE graph slot mismatch or missing buffer");
    }
    if (state_->kv.resident.is_active()) state_->kv.resident.wait_d2h_on_compute(s);
    const bool is_spec_metric =
        (key.step_kind == static_cast<uint8_t>(nn::StepKind::solo_verify_only) ||
         key.step_kind == static_cast<uint8_t>(nn::StepKind::solo_drafter_mega) ||
         (key.step_kind == static_cast<uint8_t>(nn::StepKind::batch_verify) &&
          batch_req != nullptr && batch_req->is_spec_verify()));
    models::StepMetric metric = models::StepMetric::decode;
    if (key.step_kind == static_cast<uint8_t>(nn::StepKind::solo_drafter_mega)) {
        metric = models::StepMetric::mega_graph;
    } else if (key.step_kind == static_cast<uint8_t>(nn::StepKind::batch_verify) &&
               step_key_batch_tree(key)) {
        metric = models::StepMetric::batch_tree;
    } else if (is_spec_metric) {
        metric = models::StepMetric::spec;
    }
    models::StepLaunch launch{
        .graphs = &step_graphs_,
        .stream = s,
        .scratch_ptr = state_->decode_scratch.data(),
        .scratch_bytes = state_->decode_scratch.capacity_bytes(),
        .q8_ws = {state_->q8_workspace.data(), state_->q8_workspace.bytes()},
        .step_io = state_->step_io.ref(state_->step_in_dev, state_->step_out_dev),
        .spill_moe = weights_->spill_moe.get(),
        .pending_spill_settle_rows = &state_->pending_spill_settle_rows,
        .next_spill_settle_rows = static_cast<int>(key.bucket_rows),
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .metric = metric,
    };
    auto emit = [&](nn::Ctx& c) { forward_step(c, key, batch_req); };
    return models::run_graphed_step(launch, key, emit);
}

void Model::shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept {
    const int n_prev = ple_prev_count(*weights_);
    if (!state_->has_ple || tokens.empty() || n_prev <= 0 || slot_id < 0 ||
        static_cast<std::size_t>(slot_id) >= state_->host_slot_ple_prev.size()) {
        return;
    }
    auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)];
    auto next = prev;
    next.fill(-1);
    advance_ple_prev({prev.data(), static_cast<std::size_t>(n_prev)}, tokens, n_prev, next.data());
    prev = next;
}

void Model::commit_solo_non_gdn_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                                bool need_dflash_taps, Stream s) {
    if (keep_tokens <= 0) return;
    const seppia::kernels::TreeCommit* const tc_dev =
        compact_tree ? state_->dev_flush_tree_commit : nullptr;
    emit_solo_deferred_commit(*state_, *weights_, model_, num_taps_, keep_tokens, round_pos,
                              nullptr, nullptr, tc_dev,
                              compact_tree && need_dflash_taps && keep_tokens > 1, state_->dev_taps,
                              compact_tree && keep_tokens > 1, slot0_block_table(),
                              s ? s : stream_.get());
}

void Model::ensure_mega_rollback_arena() {
    if (state_->mega_rollback_arena) return;
    static_assert(MegaRollbackLayout::k_align_bytes == weights::k_align_bytes);
    const MegaRollbackLayout layout = plan_mega_rollback_arena(
        model_, state_->kv.format, state_->has_ple && state_->ple_conv != nullptr);
    if (layout.total_bytes == 0) return;

    state_->mega_rollback_arena.resize(layout.total_bytes, stream_.get());
    state_->mega_ple_conv_bak =
        layout.ple_bytes > 0
            ? reinterpret_cast<float*>(state_->mega_rollback_arena.at(layout.ple_offset))
            : nullptr;
    for (int f = 0; f < state_->kv.num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->mega_qsa_tail_bak[fi] =
            layout.qsa_layer_bytes > 0
                ? reinterpret_cast<float*>(state_->mega_rollback_arena.at(layout.qsa_offsets[fi]))
                : nullptr;
    }
    state_->mega_seal_win_bak =
        layout.seal_bytes > 0 ? state_->mega_rollback_arena.at(layout.seal_offset) : nullptr;
}

void Model::snapshot_mega_rollback_state(int round_pos, int tree_m, Stream s) {
    Stream stream = s ? s : stream_.get();
    ensure_mega_rollback_arena();
    const bool sealed = kv::is_sealed(state_->kv.format);
    const int n_full = state_->kv.num_layers;
    const std::size_t ple_b = state_->has_ple && state_->ple_conv != nullptr
                                  ? static_cast<std::size_t>(state_->ple_conv_slot_stride) *
                                        sizeof(float)
                                  : 0;
    const std::size_t qsa_b = n_full > 0
                                  ? static_cast<std::size_t>(state_->qsa_tail_slot_stride) *
                                        sizeof(float)
                                  : 0;
    const std::size_t seal_b =
        (sealed && n_full > 0)
            ? static_cast<std::size_t>(n_full) * 2u * static_cast<std::size_t>(model_.kv_heads) *
                  static_cast<std::size_t>(kv::k_seal_ring_tokens) *
                  static_cast<std::size_t>(model_.head_dim) * sizeof(uint16_t)
            : 0;
    if (ple_b == 0 && qsa_b == 0 && seal_b == 0) return;

    if (ple_b > 0 && state_->mega_ple_conv_bak != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->mega_ple_conv_bak, state_->ple_conv, ple_b,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (qsa_b > 0) {
        for (int f = 0; f < n_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (state_->qsa_k_tail[f] != nullptr && state_->mega_qsa_tail_bak[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(state_->mega_qsa_tail_bak[fi], state_->qsa_k_tail[f],
                                           qsa_b, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    if (seal_b > 0 && state_->mega_seal_win_bak != nullptr) {
        seppia::kernels::attn::GqaSealWinCopy wc{
            .begin_pos = static_cast<int64_t>(round_pos),
            .end_pos = static_cast<int64_t>(round_pos + tree_m),
            .layers = n_full,
            .backup_base = state_->mega_seal_win_bak,
            .shape = gqa_shape_of(model_),
        };
        std::copy_n(state_->kv.k_win_ptrs.data(), n_full, wc.k_win);
        std::copy_n(state_->kv.v_win_ptrs.data(), n_full, wc.v_win);
        seppia::kernels::attn::gqa_backup_seal_win(wc, stream);
    }
}

void Model::rollback_mega_truncated_state(const seppia::kernels::TreeCommit& keep_commit,
                                                 int keep_tokens, int raw_tokens, int round_pos,
                                                 Stream s) {
    if (keep_tokens >= raw_tokens || !state_->mega_rollback_arena) return;
    Stream stream = s ? s : stream_.get();
    if (state_->has_ple && state_->ple_conv != nullptr && state_->mega_ple_conv_bak != nullptr) {
        const std::size_t ple_b =
            static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(state_->ple_conv, state_->mega_ple_conv_bak, ple_b,
                                   cudaMemcpyDeviceToDevice, stream));
        if (keep_tokens > 0 && state_->ple_conv_in_stash != nullptr &&
            state_->dev_flush_tree_commit != nullptr) {
            if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
                cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
                state_->flush_gdn_h2d_in_flight = false;
            }
            if (state_->host_flush_tree_commit_pinned != nullptr) {
                *state_->host_flush_tree_commit_pinned = keep_commit;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit,
                                           state_->host_flush_tree_commit_pinned,
                                           sizeof(seppia::kernels::TreeCommit), cudaMemcpyHostToDevice,
                                           stream));
                if (state_->ev_flush_gdn_h2d_done) {
                    state_->ev_flush_gdn_h2d_done.record(stream);
                    state_->flush_gdn_h2d_in_flight = true;
                }
            } else if (StepInDev* hin = state_->step_io.in_host(); hin != nullptr) {
                wait_step_in_consumed();
                hin->prev_tree_commit = keep_commit;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit, &hin->prev_tree_commit,
                                           sizeof(seppia::kernels::TreeCommit), cudaMemcpyHostToDevice,
                                           stream));
                cuda::sync_setup(stream);
            }
            kernels::ple_dilated_conv1d_commit(
                state_->ple_conv_in_stash, state_->ple_conv, eff_hc_count(model_) * model_.hidden,
                state_->dev_flush_tree_commit, 0, stream);
        }
    }
    if (state_->kv.num_layers > 0) {
        const int n_full = state_->kv.num_layers;
        const std::size_t qsa_b =
            static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float);
        for (int f = 0; f < n_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (state_->qsa_k_tail[f] != nullptr && state_->mega_qsa_tail_bak[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(state_->qsa_k_tail[f], state_->mega_qsa_tail_bak[fi],
                                           qsa_b, cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (keep_tokens > 0) {
            const QsaDims d = qsa_dims_of(model_);
            seppia::kernels::attn::QsaIndexAppendBatch batch{
                .layers = n_full,
                .norm_eps = model_.rms_norm_eps,
                .rotary_dim = d.rotary_dim,
                .rope_theta = model_.rope_theta,
                .head_dim = d.idx_hd,
                .compress_ratio = d.idx_ratio,
                .tokens = keep_tokens,
                .pos0 = round_pos,
                .pos_dev = nullptr,
                .tokens_dev = nullptr,
                .block_table = slot0_block_table(),
                .max_pages = state_->slots.max_pages_per_slot,
            };
            fill_qsa_append_layers(batch, *state_, *weights_, model_);
            std::copy_n(state_->qsa_k_tail, n_full, batch.k_raw_tail);
            seppia::kernels::attn::qsa_index_append_batch(batch, stream);
        }
        if (kv::is_sealed(state_->kv.format) && state_->mega_seal_win_bak != nullptr) {
            seppia::kernels::attn::GqaSealWinCopy wc{
                .begin_pos = static_cast<int64_t>(round_pos + keep_tokens),
                .end_pos = static_cast<int64_t>(round_pos + raw_tokens),
                .layers = n_full,
                .backup_base = state_->mega_seal_win_bak,
                .shape = gqa_shape_of(model_),
            };
            std::copy_n(state_->kv.k_win_ptrs.data(), n_full, wc.k_win);
            std::copy_n(state_->kv.v_win_ptrs.data(), n_full, wc.v_win);
            seppia::kernels::attn::gqa_restore_seal_win(wc, stream);
        }
    }
}

void Model::sync_pending_draft_prompt() noexcept {
    if (!state_ || !state_->prefill_draft_pending) return;
    state_->prefill_draft_event.wait(stream_.get());
    state_->prefill_draft_pending = false;
}

void Model::emit_prefill_logits(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> hc_state,
                                       std::span<PrefillSlice> slices) const {
    const int hidden = model_.hidden;
    const int hc_dim = eff_hc_count(model_) * hidden;
    const int vocab = model_.vocab_size;

    std::vector<std::size_t> logit_indices;
    logit_indices.reserve(slices.size());
    for (std::size_t b = 0; b < slices.size(); ++b) {
        if (slices[b].wants_logits) logit_indices.push_back(b);
    }
    if (logit_indices.empty()) return;

    const std::size_t vocab_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    for (std::size_t base = 0; base < logit_indices.size(); base += k_lm_head_strip_rows) {
        const int strip = static_cast<int>(
            std::min(static_cast<std::size_t>(k_lm_head_strip_rows), logit_indices.size() - base));
        auto sc = c.scope();
        auto last_hc = c.alloc<__nv_bfloat16>(strip, hc_dim);
        for (int j = 0; j < strip; ++j) {
            const PrefillSlotSlice& sl =
                slices[logit_indices[base + static_cast<std::size_t>(j)]].kv;
            kernels::select_row_bf16(hc_state.data, sl.offset + sl.tokens - 1, hc_dim,
                                        row_ptr(last_hc.data, j, hc_dim), c.stream);
        }
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false, nullptr,
                                  0, -1, dummy_q8);

        if (strip == 1) {
            const std::size_t b = logit_indices[base];
            float* const dst = prefill_logit_dst(*state_, slices[b].kv.slot_id, vocab);
            make_lm_head().forward(c, final_h, {dst, 1, vocab});
            slices[b].logits_out = dst;
        } else {
            auto logits_tmp = c.alloc<float>(strip, vocab);
            make_lm_head().forward(c, final_h, logits_tmp);
            for (int j = 0; j < strip; ++j) {
                const std::size_t b = logit_indices[base + static_cast<std::size_t>(j)];
                float* const dst = prefill_logit_dst(*state_, slices[b].kv.slot_id, vocab);
                CUDA_CHECK(cudaMemcpyAsync(dst, row_ptr(logits_tmp.data, j, vocab), vocab_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
                slices[b].logits_out = dst;
            }
        }
    }
}

void Model::run_prefill_chunk(std::span<PrefillSlice> slices, bool packed_slices,
                                     int total_tokens, bool use_ple_async, bool ple_uva,
                                     int chunk_ple_slot,
                                     FunctionRef<void()> on_ple_consumed,
                                     const int32_t* mrope_host,
                                     std::span<const PrefillImageSpan> image_spans,
                                     spec::Drafter* active_drafter, bool async_solo_draft,
                                     bool paged_solo) {
    const int hidden = model_.hidden;
    const int hc_count = eff_hc_count(model_);
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    const bool record_taps =
        active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0 &&
        std::any_of(slices.begin(), slices.end(),
                    [](const PrefillSlice& s) noexcept { return s.record_taps; });

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream_.get(), {},
                              {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
    auto hc_state = c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    int hc_mode_tokens = total_tokens;
    if (packed_slices && !slices.empty()) {
        hc_mode_tokens = slices[0].kv.tokens;
        for (const PrefillSlice& s : slices) {
            hc_mode_tokens = std::min(hc_mode_tokens, s.kv.tokens);
        }
    }
    HcPrefillCache hc_cache = init_hc_prefill_cache(c, total_tokens, hc_mode_tokens);
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm = hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{}
                                    : c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    auto taps =
        record_taps ? c.alloc<uint16_t>(total_tokens, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
    auto mrope_dev =
        (mrope_host != nullptr) ? c.alloc<int32_t>(total_tokens, 3) : nn::Tensor<int32_t>{};
    if (mrope_host != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(mrope_dev.data, mrope_host,
                                   static_cast<std::size_t>(total_tokens) * 3 * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, c.stream));
    }
    auto ple_tok_dev = ple_uva ? c.alloc<int32_t>(total_tokens, 1) : nn::Tensor<int32_t>{};
    if (ple_uva) {
        if (!packed_slices) upload_slot_ple_prev(*state_, *weights_, slices[0].kv.slot_id, c.stream);
        upload_prefill_tokens_ring(slices, false, ple_tok_dev.data, packed_slices, c.stream);
    }

    {
        auto sc = c.scope();
        nn::Embedding emb{.table = weights_->embed, .paths = &cfg_.profile.precision.paths};
        nn::Tensor<__nv_bfloat16> emb_out{};
        const bool reuse_ple_tok =
            ple_uva && (slices[0].raw_tokens.data() == slices[0].safe_tokens.data());
        if (weights_->embed_on_host) {
            emb_out = c.alloc<__nv_bfloat16>(total_tokens, hidden);
            for (const PrefillSlice& s : slices) {
                emb.forward_host(c, s.safe_tokens,
                                 {row_ptr(emb_out.data, s.kv.offset, hidden), s.kv.tokens, hidden});
            }
        } else if (reuse_ple_tok) {
            emb_out = emb(c, ple_tok_dev.data, total_tokens);
        } else {
            auto tok_dev = c.alloc<int32_t>(total_tokens, 1);
            upload_prefill_tokens_ring(slices, true, tok_dev.data, false, c.stream);
            emb_out = emb(c, tok_dev.data, total_tokens);
        }
        if (!image_spans.empty()) {
            const int pos0 = slices[0].kv.start_pos;
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
            for (const PrefillImageSpan& ei : image_spans) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + total_tokens, ei.end);
                if (ov_lo < ov_hi) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        reinterpret_cast<std::byte*>(emb_out.data) +
                            static_cast<std::size_t>(ov_lo - pos0) * row_bytes,
                        static_cast<const std::byte*>(ei.emb_dev) +
                            static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes,
                        static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                        cudaMemcpyDeviceToDevice, c.stream));
                }
            }
        }
        kernels::broadcast_hc_init(emb_out.data, hc_state.data, total_tokens, hidden, hc_count,
                                      c.stream);
    }

    std::vector<PrefillSlotSlice> kv_slices;
    if (packed_slices) {
        kv_slices.reserve(slices.size());
        for (const PrefillSlice& s : slices) kv_slices.push_back(s.kv);
    }
    std::vector<nn::LowRankRows> lora_rows;
    for (const PrefillSlice& s : slices) {
        const int32_t lora = state_->slot_loras.at(static_cast<std::size_t>(s.kv.slot_id));
        if (lora == k_no_lora) continue;
        lora_rows.push_back({static_cast<std::size_t>(lora), s.kv.offset, s.kv.tokens});
    }
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_prefetch.wait_slot(chunk_ple_slot);
            state_->ple_ready_event[slot_idx].wait(stream_.get());
            state_->ple_ring.activate_slot(chunk_ple_slot);
        }
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false,
                  packed_slices ? 0 : slices[0].kv.start_pos, nullptr,
                  mrope_host != nullptr ? mrope_dev.data : nullptr, true, false, nullptr,
                  record_taps ? taps.data : nullptr, ple_uva ? ple_tok_dev.data : nullptr,
                  packed_slices ? 0 : slices[0].kv.slot_id,
                  packed_slices ? nullptr : slices[0].kv.block_table, kv_slices, nullptr,
                  hc_cache_ptr, next_layer_hc(il, model_.num_layers), lora_rows);
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_consumed_event[slot_idx].record(stream_.get());
            state_->ple_ring.set_dev_in_use(chunk_ple_slot, true);
            if (on_ple_consumed) on_ple_consumed();
        }
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    if (record_taps && last_slot >= 0) {
        auto tap_sc = c.scope();
        bool dummy_q8 = false;
        (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false, taps.data,
                         num_taps_, last_slot, dummy_q8, hc_cache_ptr);
    }

    emit_prefill_logits(c, hc_state, slices);

    if (active_drafter != nullptr) {
        auto tap_for = [&](const PrefillSlice& s) noexcept -> const uint16_t* {
            if (packed_slices && !s.record_taps) return nullptr;
            if (record_taps) return row_ptr(taps.data, s.kv.offset, num_taps_ * hidden);
            return wants_raw_hc_
                       ? reinterpret_cast<const uint16_t*>(row_ptr(hc_state.data, s.kv.offset, hc_dim))
                       : nullptr;
        };
        if (!packed_slices && async_solo_draft) {
            const PrefillSlice& s = slices[0];
            state_->fork_event.record(c.stream);
            state_->fork_event.wait(state_->aux_stream.get());
            models::notify_drafter_prefill({
                .drafter = active_drafter,
                .tokens = s.safe_tokens,
                .taps_dev = tap_for(s),
                .slot_id = 0,
                .pos0 = s.kv.start_pos,
                .force_slot_api = paged_solo,
                .stream = state_->aux_stream.get(),
            });
            state_->prefill_draft_event.record(state_->aux_stream.get());
            state_->prefill_draft_pending = true;
        } else {
            for (const PrefillSlice& s : slices) {
                models::notify_drafter_prefill({
                    .drafter = active_drafter,
                    .tokens = s.safe_tokens,
                    .taps_dev = tap_for(s),
                    .slot_id = s.kv.slot_id,
                    .pos0 = s.kv.start_pos,
                    .force_slot_api = packed_slices || paged_solo,
                    .stream = c.stream,
                });
            }
        }
    }

    for (const PrefillSlice& s : slices) {
        if (s.kv.slot_id == 0) state_->cur_pos = s.kv.start_pos + s.kv.tokens;
        shift_slot_ple_prev(s.kv.slot_id, s.raw_tokens);
        if (static_cast<std::size_t>(s.kv.slot_id) < state_->slots.host_slot_pos.size()) {
            state_->slots.host_slot_pos[static_cast<std::size_t>(s.kv.slot_id)] =
                s.kv.start_pos + s.kv.tokens;
        }
    }
}

ReclaimTargets Model::make_reclaim_targets(bool include_prefill_scratch) noexcept {
    ReclaimTargets targets{};
    targets.stream = stream_.get();
    targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
    targets.mode = cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
    targets.reservoir = &state_->kv.reservoir;
    if (include_prefill_scratch) {
        targets.scratch_arenas = {&state_->prefill_scratch, nullptr, nullptr, nullptr};
    }
    targets.moe_cache = &weights_->moe_cache;
    targets.spill_moe = weights_->spill_moe.get();
    targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
    targets.model = this;
    targets.drafter = drafter_;
    return targets;
}

PrefillOut Model::prefill_one(const PrefillRequest& req, spec::Drafter* drafter) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    cuda::L2SuspendScope l2_suspend(stream_.get(),
                                    state_->aux_stream ? state_->aux_stream.get() : nullptr);
    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->slots.max_slots,
                 "qwen4::prefill: slot_id out of range");
    const bool paged = !req.page_ids.empty();
    if (!paged) {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->kv.max_ctx,
                     "qwen4::prefill: prompt exceeds max_ctx_tokens");
        if (slot_id == 0 && !state_->slots.host_slot_pages.empty()) {
            state_->slots.host_slot_pages[0].clear();
        }
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      seppia::kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table = slot_block_table_ptr(*state_, slot_id, paged);

    spec::Drafter* const active_drafter = drafter;
    const int chunk_cap = prefill_chunk_cap();
    reset_slot_prefill_state(*state_, slot_id, req.start_pos);

    const bool has_images = !req.images.empty();
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva.active();
    const int short_bucket_rows = static_cast<int>(pick_step_row_bucket(total));
    if (!has_images && paged && req.start_pos > 0 && total <= k_short_prefill_tokens &&
        !req.cancel.is_requested() &&
        state_->batch_pool_initialized && (!state_->has_ple || use_uva_ple) &&
        short_bucket_rows <= state_->batch_logits_rows && state_->dev_batch_tokens != nullptr &&
        state_->host_batch_tokens_pinned != nullptr) {
        Stream stream = stream_.get();
        const int next_gdn_bank = state_->pending_gdn.next_bank();
        wait_step_in_consumed();
        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.cur_gdn_bank = next_gdn_bank;
        in.active_rows = total;
        in.active_slots = 1;
        for (int i = 0; i < nn::k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
        if (slot_id >= 0 && slot_id < nn::k_max_active_slots) {
            in.slot_rope_deltas[slot_id] =
                state_->rope_pos_delta[static_cast<std::size_t>(slot_id)];
        }

        sampler_.stage_prefill_slot(slot_id, req.start_pos, total, stream);
        std::memset(state_->host_batch_tokens_pinned, 0,
                    static_cast<std::size_t>(short_bucket_rows) * sizeof(int32_t));
        std::memcpy(state_->host_batch_tokens_pinned, req.tokens.data(),
                    static_cast<std::size_t>(total) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                                   static_cast<std::size_t>(short_bucket_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));

        stage_batch_host_embed(short_bucket_rows, stream);

        if (use_uva_ple) {
            const std::array<int32_t, 1> sid{slot_id};
            upload_slot_ple_prev_table(sid, stream);
        }

        const bool sparse_qsa = wants_sparse_qsa(req.start_pos + total);
        const bool overlap_ctx_proj =
            req.record_taps && active_drafter != nullptr && active_drafter->has_taps() &&
            can_overlap_draft_ctx_proj(short_bucket_rows);
        const nn::StepKey key =
            make_step_key(short_bucket_rows, k_head_prefill_last, nn::StepKind::batch_verify,
                          current_step_flags(true, sparse_qsa, overlap_ctx_proj), 1);
        const bool use_short_prefill_graph =
            graphs_enabled_ && (step_graphs_.is_preparing() || step_graphs_.find(key) != nullptr);
        (void)run_step_graph(key, use_short_prefill_graph, nullptr, slot_id);

        if (state_->num_gdn > 0) {
            const nn::SlotInput slot_in{
                .slot_id = slot_id,
                .token_id = req.tokens[0],
                .seq_tokens = req.start_pos,
                .new_page_id = -1,
                .new_logical_page = -1,
                .draft_tokens = total - 1,
                .offset_rows = 0,
            };
            const int32_t acc = total;
            state_->pending_gdn.arm_batch(next_gdn_bank, 1, 1, false, total,
                                          std::span<const nn::SlotInput>(&slot_in, 1),
                                          std::span<const int32_t>(&acc, 1), {});
            flush_pending_gdn_if_needed(stream);
        }

        float* logits_dst = nullptr;
        if (req.wants_logits) {
            logits_dst = prefill_logit_dst(*state_, slot_id, model_.vocab_size);
            if (logits_dst != state_->dev_batch_logits) {
                CUDA_CHECK(cudaMemcpyAsync(logits_dst, state_->dev_batch_logits,
                                           static_cast<std::size_t>(model_.vocab_size) *
                                               sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }

        if (active_drafter != nullptr) {
            if (overlap_ctx_proj && state_->dev_batch_taps != nullptr) {
                active_drafter->note_context_preprojected(state_->dev_batch_taps,
                                                          short_bucket_rows);
            }
            const uint16_t* const short_taps =
                (req.record_taps && active_drafter->has_taps())
                    ? ((wants_raw_hc_ && short_bucket_rows <= k_max_step_rows &&
                        state_->dev_hc_mid != nullptr)
                           ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                           : ((num_taps_ > 0 && state_->dev_batch_taps != nullptr)
                                  ? state_->dev_batch_taps
                                  : nullptr))
                    : nullptr;
            models::notify_drafter_prefill({
                .drafter = active_drafter,
                .tokens = req.tokens,
                .taps_dev = short_taps,
                .slot_id = slot_id,
                .pos0 = req.start_pos,
                .force_slot_api = true,
                .stream = stream,
            });
        }

        if (slot_id == 0) state_->cur_pos = req.start_pos + total;
        shift_slot_ple_prev(slot_id, req.tokens);
        if (static_cast<std::size_t>(slot_id) < state_->slots.host_slot_pos.size()) {
            state_->slots.host_slot_pos[static_cast<std::size_t>(slot_id)] = req.start_pos + total;
        }
        return PrefillOut{logits_dst, total, false};
    }
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    MropePositions mrope_pos{};
    VramLoan vis_loan;
    std::vector<PrefillEncodedImage> encoded_imgs;
    std::vector<PrefillImageSpan> img_spans;
    if (has_images) {
        std::vector<MropeImageSpan> mrope_imgs;
        mrope_imgs.reserve(req.images.size());
        const std::vector<PromptImage> active_imgs =
            vision::filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_len);
        const std::size_t vis_need =
            (!active_imgs.empty() && vision_ != nullptr)
                ? vision_encode_scratch_bytes(active_imgs)
                : std::size_t{0};
        vis_loan = reclaim_vram(make_reclaim_targets(true), vis_need);
        vision::ScratchScope vis_guard(
            vision_.get(), stream_.get(),
            models::should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                                  vis_loan.did_reclaim()));
        const int tile_px = vision_grid().tile_px;
        for (const PromptImage& im : req.images) {
            const int ny = math::ceil_div(im.height_px, tile_px);
            const int nx = math::ceil_div(im.width_px, tile_px);
            const int n_im = ny * nx;
            mrope_imgs.push_back(MropeImageSpan{im.token_pos, ny, nx});
            const bool needs_encode =
                im.token_pos + n_im > req.start_pos && im.token_pos < full_len;
            SEPPIA_CHECK((!needs_encode && !im.rgb) || vision_ != nullptr,
                         "qwen4::prefill: prompt contains images but vision is disabled");
            if (needs_encode) {
                if (req.cancel.is_requested()) return PrefillOut{nullptr, 0, true};
                encoded_imgs.push_back(
                    {im.token_pos, im.token_pos + n_im,
                     vision_->encode(im.rgb->data(), im.height_px, im.width_px,
                                     {state_->q8_workspace.data(), state_->q8_workspace.bytes()})});
            }
        }
        const int64_t prev_delta =
            state_->rope_pos_delta[static_cast<std::size_t>(slot_id)];
        mrope_pos = build_mrope_positions(req.start_pos, total, prev_delta, mrope_imgs);
        state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] = mrope_pos.rope_pos_delta;
        img_spans.reserve(encoded_imgs.size());
        for (const PrefillEncodedImage& ei : encoded_imgs) {
            img_spans.push_back({ei.begin, ei.end, ei.emb.data()});
        }
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && spec::has_negative_tokens(req.tokens)) {
        spec::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    const core::ScopeExit cancel_ple([st = state_.get()]() noexcept {
        if (st != nullptr && st->has_ple) st->ple_prefetch.cancel_noexcept();
    });
    VramLoan scratch_loan;
    moe::Spill::PrefillScope spill_guard;
    struct SpillPrefillBind {
        State* st = nullptr;
        ~SpillPrefillBind() noexcept {
            if (st != nullptr) st->active_spill_prefill = nullptr;
        }
    } spill_bind{};
    int eff_chunk_cap = chunk_cap;
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        const int est_chunk = std::min(total, std::max(64, chunk_cap));
        const std::size_t est_scratch = measure_prefill_scratch_bytes(est_chunk);
        const std::size_t cur_scratch = state_->prefill_scratch.capacity_bytes();
        const std::size_t need_extra =
            est_scratch > cur_scratch ? (est_scratch - cur_scratch) : std::size_t{0};
        spill_guard = weights_->spill_moe->start_prefill(total, need_extra, stream_.get(),
                                                         est_chunk, 0);
        if (spill_guard.is_staged()) {
            state_->active_spill_prefill = &spill_guard;
            spill_bind.st = state_.get();
            if (const auto free_avail = cuda::try_available_vram_above_floor(
                    -1, cfg_.inference_vram_floor_bytes())) {
                const std::size_t budget = *free_avail + cur_scratch;
                while (eff_chunk_cap > 128 &&
                       measure_prefill_scratch_bytes(std::min(total, eff_chunk_cap)) > budget) {
                    eff_chunk_cap = std::max(128, eff_chunk_cap / 2);
                }
            }
        } else {
            eff_chunk_cap = std::min(
                chunk_cap, std::min(seppia::kernels::cpu::moe::k_spill_tile_nt,
                                    128 / std::max(1, model_.top_k)));
        }
    }
    const std::size_t need_prefill_scratch =
        std::max(measure_prefill_scratch_bytes(std::min(total, eff_chunk_cap)), std::size_t{4096});
    if (state_->prefill_scratch.capacity_bytes() < need_prefill_scratch) {
        scratch_loan = grow_arena(state_->prefill_scratch, need_prefill_scratch,
                                  make_reclaim_targets());
    }
    int prefetched_slot = -1;
    int prefetched_done = -1;
    int done = 0;
    float* last_logits_ptr = nullptr;
    log::progress("prefill", "done=0 total=" + std::to_string(total));
    while (done < total) {
        if (req.cancel.is_requested()) {
            if (prefetched_slot >= 0) state_->ple_prefetch.cancel_pending();
            return PrefillOut{nullptr, done, true};
        }
        const int n = std::min(eff_chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        if (!paged) ensure_kv_capacity(pos0 + n);
        if (done > 0 && spill_guard.is_staged()) {
            spill_guard.prefetch_pass_start(stream_.get());
        }
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        const bool use_ple_async = wants_ple_async(*state_, *weights_, n);
        const bool ple_uva = state_->has_ple && weights_->ple_uva.active() && !use_ple_async;
        int chunk_ple_slot = 0;
        if (use_ple_async) {
            if (prefetched_slot >= 0 && prefetched_done == done) {
                chunk_ple_slot = prefetched_slot;
                prefetched_slot = prefetched_done = -1;
            } else {
                chunk_ple_slot = state_->ple_ring.acquire_prefetch_slot();
                submit_ple_prefetch(chunk_ple_slot, chunk_toks,
                                    slot_ple_prev_span(*state_, *weights_, slot_id));
            }
        }

        const auto prefetch_next_ple = [&]() {
            if (done + n >= total) return;
            const int next_done = done + n;
            const int next_n = std::min(eff_chunk_cap, total - next_done);
            if (!wants_ple_async(*state_, *weights_, next_n)) return;
            const int next_slot = state_->ple_ring.acquire_prefetch_slot();
            std::array<int32_t, k_max_ple_ngram> next_prev{};
            const int cnt = advance_ple_prev(slot_ple_prev_span(*state_, *weights_, slot_id),
                                             chunk_toks, ple_prev_count(*weights_), next_prev.data());
            submit_ple_prefetch(next_slot,
                                req.tokens.subspan(static_cast<std::size_t>(next_done),
                                                   static_cast<std::size_t>(next_n)),
                                {next_prev.data(), static_cast<std::size_t>(cnt)});
            prefetched_slot = next_slot;
            prefetched_done = next_done;
        };

        PrefillSlice slice{
            .kv = {slot_id, 0, n, pos0, block_table},
            .raw_tokens = chunk_toks,
            .safe_tokens = safe_toks,
            .record_taps = req.record_taps,
            .wants_logits = (done + n == total && req.wants_logits),
            .logits_out = last_logits_ptr,
        };
        std::optional<moe::SpillWindow> spill_win;
        if (weights_->spill_moe != nullptr && !spill_guard.is_staged()) {
            spill_win.emplace(weights_->spill_moe.get(), stream_.get());
        }
        run_prefill_chunk(std::span<PrefillSlice>(&slice, 1), false, n, use_ple_async, ple_uva,
                          chunk_ple_slot, prefetch_next_ple,
                          has_images
                              ? (mrope_pos.thw.data() +
                                 static_cast<std::size_t>(pos0 - mrope_pos.base_pos) * 3u)
                              : nullptr,
                          img_spans, active_drafter,
                          slot_id == 0 && done + n == total && state_->aux_stream && !has_images,
                          paged);
        if (spill_win) {
            spill_win->commit();
            weights_->spill_moe->settle_accepted(n);
        }
        last_logits_ptr = slice.logits_out;
        done += n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }
    sync_pending_draft_prompt();
    moe_tier_.refresh_stats();
    return PrefillOut{req.wants_logits ? last_logits_ptr : nullptr, done, false};
}

void Model::prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                    spec::Drafter* drafter) {
    SEPPIA_CHECK(out.size() >= reqs.size(), "qwen4::prefill: output span too small");
    if (reqs.empty()) return;
    auto run_serial = [&] {
        for (std::size_t b = 0; b < reqs.size(); ++b) out[b] = prefill_one(reqs[b], drafter);
    };
    if (reqs.size() == 1 || weights_->spill_moe != nullptr) {
        run_serial();
        return;
    }

    const bool use_uva_ple = state_->has_ple && weights_->ple_uva.active();
    bool all_small_graphed =
        graphs_enabled_ && state_->batch_pool_initialized && (!state_->has_ple || use_uva_ple) &&
        state_->dev_batch_tokens != nullptr && state_->host_batch_tokens_pinned != nullptr;
    for (const PrefillRequest& req : reqs) {
        if (!all_small_graphed) break;
        const int n = static_cast<int>(req.tokens.size());
        const int b_rows = static_cast<int>(pick_step_row_bucket(n));
        if (!req.images.empty() || req.page_ids.empty() || req.start_pos <= 0 || n <= 0 ||
            n > 16 || req.cancel.is_requested() || b_rows > state_->batch_logits_rows ||
            (req.slot_id != 0 && req.slot_id >= state_->batch_logits_rows)) {
            all_small_graphed = false;
        }
    }
    if (all_small_graphed) {
        std::size_t slot0_idx = reqs.size();
        for (std::size_t b = 0; b < reqs.size(); ++b) {
            if (reqs[b].slot_id == 0) {
                slot0_idx = b;
                continue;
            }
            out[b] = prefill_one(reqs[b], drafter);
        }
        if (slot0_idx < reqs.size()) {
            out[slot0_idx] = prefill_one(reqs[slot0_idx], drafter);
        }
        return;
    }

    const int effective_cap =
        std::min(prefill_chunk_cap(), state_->prefill_tok_ring.capacity_tokens());
    const char* fallback_reason =
        batch_spec().supports_packed_prefill() ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > effective_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        run_serial();
        return;
    }

    SEPPIA_CHECK(state_->slots.dev_block_tables != nullptr &&
                     state_->slots.max_pages_per_slot > 0 && state_->dev_batch_logits != nullptr,
                 "qwen4::prefill: batch pool buffers not initialized");
    SEPPIA_CHECK(total_tokens > 0 && total_tokens <= effective_cap,
                 "qwen4::prefill: total tokens out of range");

    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    cuda::L2SuspendScope l2_suspend(stream_.get(),
                                    state_->aux_stream ? state_->aux_stream.get() : nullptr);

    std::array<bool, nn::k_max_active_slots> seen_slots{};
    std::vector<PrefillSlice> slices;
    slices.reserve(reqs.size());
    int offset = 0;
    for (std::size_t b = 0; b < reqs.size(); ++b) {
        const PrefillRequest& req = reqs[b];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.start_pos >= 0 && req.start_pos + n <= state_->kv.max_ctx &&
                         req.start_pos + n <= static_cast<int>(req.page_ids.size()) *
                                                  seppia::kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill: invalid prompt bounds");
        SEPPIA_CHECK(req.slot_id >= 0 && req.slot_id < state_->slots.max_slots &&
                         req.slot_id < state_->batch_logits_rows &&
                         !seen_slots[static_cast<std::size_t>(req.slot_id)],
                     "qwen4::prefill: invalid or duplicate slot_id");
        seen_slots[static_cast<std::size_t>(req.slot_id)] = true;
        set_slot_pages(req.slot_id, req.page_ids);
        reset_slot_prefill_state(*state_, req.slot_id, req.start_pos);
        const int32_t* const bt = slot_block_table_ptr(*state_, req.slot_id, true);
        slices.push_back(PrefillSlice{
            .kv = {req.slot_id, offset, n, req.start_pos, bt},
            .raw_tokens = req.tokens,
            .safe_tokens = req.tokens,
            .record_taps = req.record_taps,
            .wants_logits = req.wants_logits,
        });
        out[b] = PrefillOut{nullptr, n, false};
        offset += n;
    }

    const core::ScopeExit cancel_ple([st = state_.get()]() noexcept {
        if (st != nullptr && st->has_ple) st->ple_prefetch.cancel_noexcept();
    });
    const bool use_ple_async = wants_ple_async(*state_, *weights_, total_tokens);
    const bool ple_uva = state_->has_ple && weights_->ple_uva.active() && !use_ple_async;

    int chunk_ple_slot = 0;
    if (use_ple_async) {
        chunk_ple_slot = state_->ple_ring.acquire_prefetch_slot();
        const PleParams& pp = weights_->ple_table.params;
        std::vector<int32_t> row_ids(static_cast<std::size_t>(total_tokens) * pp.n_heads);
        for (const PrefillSlice& s : slices) {
            hash_tokens(pp, s.raw_tokens, slot_ple_prev_span(*state_, *weights_, s.kv.slot_id),
                        {row_ptr(row_ids.data(), s.kv.offset, pp.n_heads),
                         static_cast<std::size_t>(s.kv.tokens) * pp.n_heads});
        }
        submit_ple_prefetch_rows(chunk_ple_slot, std::move(row_ids));
    }

    int min_slice_tokens = total_tokens;
    for (const PrefillSlice& s : slices) {
        min_slice_tokens = std::min(min_slice_tokens, s.kv.tokens);
    }
    const std::size_t need_prefill_scratch =
        std::max(measure_prefill_scratch_bytes(total_tokens, min_slice_tokens), std::size_t{4096});
    VramLoan scratch_loan;
    if (state_->prefill_scratch.capacity_bytes() < need_prefill_scratch) {
        scratch_loan = grow_arena(state_->prefill_scratch, need_prefill_scratch,
                                  make_reclaim_targets());
    }

    run_prefill_chunk(slices, true, total_tokens, use_ple_async, ple_uva, chunk_ple_slot, {},
                      nullptr, {}, drafter, false, false);

    for (std::size_t b = 0; b < reqs.size(); ++b) out[b].last_logits_dev = slices[b].logits_out;
    sync_pending_draft_prompt();
    moe_tier_.refresh_stats();
}

}  // namespace seppia::models::qwen4
