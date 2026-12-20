#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/hybrid.h"
#include "models/common/weight_layout.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

draft::Proposal make_greedy_proposal(const int32_t* tokens_dev, int count) noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = tokens_dev;
    p.max_tokens = count;
    p.host_count = count;
    return p;
}

template <class Cache, class Key, class Fn>
void replay_or_emit(Cache& cache, const Key& key, cudaStream_t s, Fn&& emit_body) {
    const auto replay = model::capture_or_replay(cache, key, s, emit_body);
    if (replay.status == model::GraphReplay::fallback) {
        perf::state().note("mtp_graph_fallback",
                           replay.error ? replay.error : "qwen35::mtp: graph capture failed");
        emit_body();
    }
    model::record_graph_result(perf::state().spec_graph, replay,
                               "qwen35::mtp: graph capture failed");
}

}  // namespace

draft::Proposal MtpDrafter::make_proposal(int produced, bool stochastic,
                                          int draft_vocab) const noexcept {
    draft::Proposal p = make_greedy_proposal(dev_draft_tokens_, produced);
    if (stochastic && produced > 0 && dev_sparse_ids_ != nullptr && dev_sparse_probs_ != nullptr) {
        p.sparse_ids_dev = dev_sparse_ids_;
        p.sparse_probs_dev = dev_sparse_probs_;
        p.sparse_stride_elems = k_mtp_sparse_k;
        p.sparse_k_elems = std::min(k_mtp_sparse_k, draft_vocab);
    }
    return p;
}

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    return make_greedy_proposal(dev_draft_tokens_, max_steps_);
}

void MtpDrafter::observe_tokens(std::span<const int32_t> tokens) noexcept {
    const int vocab = rt_.config().vocab_size;
    if (vocab_override_ > 0 || vocab <= k_default_mtp_vocab) return;
    const int special_cut = vocab > 512 ? (vocab - 512) : vocab;
    for (int32_t id : tokens) {
        if (id < 0 || id >= special_cut) continue;
        ++obs_total_;
        if (id >= k_default_mtp_vocab) ++obs_gt_t0_;
        if (id >= k_mtp_vocab_tier1) ++obs_gt_t1_;
        if (id >= k_mtp_vocab_tier2) ++obs_gt_t2_;
    }
}

int MtpDrafter::active_draft_vocab() const noexcept {
    const int vocab = rt_.config().vocab_size;
    if (vocab_override_ > 0) return std::min(vocab_override_, vocab);
    if (vocab <= k_default_mtp_vocab) return vocab;
    if (obs_total_ >= 16) {
        if (obs_gt_t2_ * 8 > obs_total_) return vocab;
        if (obs_gt_t1_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier2, vocab);
        if (obs_gt_t0_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier1, vocab);
    }
    return std::min(k_default_mtp_vocab, vocab);
}

void MtpDrafter::stage_single_host_embed(int32_t token, Stream stream) {
    const int32_t safe = draft::sanitize_token_id(token, image_token_id());
    SEPPIA_CHECK(safe >= 0 && safe < rt_.config().vocab_size,
                 "qwen35::mtp: token id out of range");
    const std::size_t rb = static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(rt_.weights().embed.data);
    CUDA_CHECK(cudaMemcpyAsync(dev_embed_stage_, base + static_cast<std::size_t>(safe) * rb, rb,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::stage_step_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps, float temperature,
                                   uint64_t seed, Stream stream) {
    const int n_kv = static_cast<int>(kv_tokens.size());
    SEPPIA_CHECK(n_kv >= 0 && n_kv <= k_max_decode_m,
                 "qwen35::mtp: kv_tokens exceeds staging cap");
    SEPPIA_CHECK(steps >= 0 && steps <= k_max_mtp_steps,
                 "qwen35::mtp: steps exceeds staging cap");

    const int64_t rope_delta = rt_.runtime_state().rope_pos_delta[0];
    for (int i = 0; i < n_kv; ++i) {
        host_step_stage_->kv_toks[i] =
            draft::sanitize_token_id(kv_tokens[static_cast<std::size_t>(i)], image_token_id());
    }
    host_step_stage_->anchor_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    host_step_stage_->top_k = sampling_top_k_;
    host_step_stage_->temperature = temperature;
    host_step_stage_->top_p = sampling_top_p_;
    host_step_stage_->seed = seed;
    host_step_stage_->kv_pos[0] = static_cast<int64_t>(slot0_window().cell_of(kv_pos0));
    host_step_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + rope_delta;
    for (int j = 0; j < steps; ++j) {
        host_step_stage_->step_pos[j * 2] =
            static_cast<int64_t>(slot0_window().cell_of(chain_pos0 + j));
        host_step_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + rope_delta;
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_step_stage_, host_step_stage_, sizeof(MtpStepStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 const __nv_bfloat16* host_emb_dev,
                                 nn::Tensor<const __nv_bfloat16> h_in,
                                 nn::Tensor<__nv_bfloat16> h_out) const {
    const int hidden = rt_.config().hidden;
    auto sc = c.scope();

    nn::Tensor<__nv_bfloat16> emb_out{};
    if (host_emb_dev != nullptr) {
        emb_out = {const_cast<__nv_bfloat16*>(host_emb_dev), tokens, hidden};
    } else if (rt_.weights().embed_on_host) {
        if (c.is_measuring() && host_tokens.empty()) {
            emb_out = c.alloc<__nv_bfloat16>(tokens, hidden);
        } else {
            nn::Embedding emb{};
            emb.table = rt_.weights().embed;
            emb.paths = &rt_.paths();
            emb_out = emb.forward_host(c, host_tokens);
        }
    } else {
        nn::Embedding emb{};
        emb.table = rt_.weights().embed;
        emb.paths = &rt_.paths();
        emb_out = emb(c, tok_dev, tokens);
    }

    auto e_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto concat = c.alloc<__nv_bfloat16>(tokens, 2 * hidden);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.config().rms_norm_eps, e_norm.data, c.stream);
        kernels::norm::rms_norm(h_in.data, weights_->hnorm, tokens, hidden,
                                rt_.config().rms_norm_eps, h_norm.data, c.stream);
        hybrid_ops::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden, 1,
                                       c.stream);
    }
    rt_.run_dense_proj(c, concat, weights_->eh_proj, h_out, false);
}

void MtpDrafter::emit_layer(nn::Ctx& c, nn::Tensor<__nv_bfloat16> h, int pos0, int rope_pos0,
                            const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                            const int64_t* batch_rope_off_dev) const {
    const bool batched = (batch_slots_dev != nullptr);
    const int rows = h.rows;
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;
    const kernels::attn::GqaShape shape{q_heads, kv_heads, head_dim};

    auto sc = c.scope();
    auto x = c.alloc<__nv_bfloat16>(rows, hidden);
    auto post_x = c.alloc<__nv_bfloat16>(rows, hidden);

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, rows, hidden, rt_.config().rms_norm_eps,
                                x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int qg_stride = qg_dim;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    nn::Tensor<__nv_bfloat16> k_solo{};
    nn::Tensor<__nv_bfloat16> v_solo{};
    if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(rows, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        qg_ptr = qkv.data;
        k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        qg_stride = (rows == 1) ? qg_dim : (qg_dim + 2 * kv_dim);
        k_stride = v_stride = (rows == 1) ? kv_dim : (qg_dim + 2 * kv_dim);
        if (!batched) {
            k_solo = {const_cast<__nv_bfloat16*>(k_src), 1, kv_dim};
            v_solo = {const_cast<__nv_bfloat16*>(v_src), 1, kv_dim};
        }
    } else {
        auto qg = c.alloc<__nv_bfloat16>(rows, qg_dim);
        k_solo = c.alloc<__nv_bfloat16>(rows, kv_dim);
        v_solo = c.alloc<__nv_bfloat16>(rows, kv_dim);
        rt_.run_dense_proj(c, x, aw.q, qg, false);
        rt_.run_dense_proj(c, x, aw.k, k_solo, false);
        rt_.run_dense_proj(c, x, aw.v, v_solo, false);
        qg_ptr = qg.data;
        k_src = k_solo.data;
        v_src = v_solo.data;
    }

    auto q = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
    auto o_out = c.alloc<__nv_bfloat16>(rows, hidden);
    auto dec_ws = c.alloc_ws(batched ? kernels::attn::gqa_decode_paged_scratch_bytes(rows, shape)
                                     : kernels::attn::gqa_decode_scratch_bytes(1, shape));

    if (!c.is_measuring()) {
        const __nv_bfloat16* const gate_ptr = qg_ptr + head_dim;
        const int gate_hs = 2 * head_dim;
        const int gate_rs = qg_stride;
        if (!batched) {
            hybrid_ops::q_extract_rmsnorm(qg_ptr, aw.q_norm, q.data, 1, q_heads, head_dim,
                                          rt_.config().rms_norm_eps, c.stream);
            kernels::norm::rms_norm(k_solo.data, aw.k_norm, kv_heads, head_dim,
                                    rt_.config().rms_norm_eps, k_solo.data, c.stream);

            kernels::rope::Args ra{};
            ra.q = q.data;
            ra.k = k_solo.data;
            ra.tokens = 1;
            ra.q_heads = q_heads;
            ra.kv_heads = kv_heads;
            ra.pos_offset = solo_pos_dev != nullptr ? 0 : rope_pos0;
            ra.positions = solo_pos_dev != nullptr ? (solo_pos_dev + 1) : nullptr;
            ra.pos_stride = 0;
            ra.params.theta = rt_.config().rope_theta;
            ra.params.head_dim = head_dim;
            ra.params.rotary_dim = rotary_dim;
            kernels::rope::apply_neox(ra, c.stream);

            kernels::attn::GqaPackKv pk{};
            pk.format = kv_fmt_;
            pk.k = k_solo.data;
            pk.v = v_solo.data;
            pk.tokens = 1;
            pk.pos0 = solo_pos_dev != nullptr ? 0 : pos0;
            pk.pos_dev = solo_pos_dev;
            pk.k_cache = slot_kv_k(0);
            pk.v_cache = slot_kv_v(0);
            pk.aux_cache = slot_kv_aux(0);
            pk.shape = shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = 1;
            dec.format = kv_fmt_;
            dec.k_cache = slot_kv_k(0);
            dec.v_cache = slot_kv_v(0);
            dec.aux_cache = slot_kv_aux(0);
            dec.pos0 = solo_pos_dev != nullptr ? 0 : pos0;
            dec.pos_dev = solo_pos_dev;
            dec.max_ctx_tokens = max_ctx_tokens_;
            dec.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.shape = shape;
            dec.sms = rt_.facts().sms;
            kernels::attn::gqa_decode(dec, c.stream);
        } else {
            const hybrid_ops::QsaDirectKvStore kv_store{
                .k_cache = slot_pool_.kv_k_slab(),
                .v_cache = slot_pool_.kv_v_slab(),
                .aux_cache = slot_pool_.kv_aux_slab(),
                .kv_fmt = kv_fmt_,
                .block_tables = slot_pool_.block_tables_dev(),
                .max_pages_per_slot = slot_pool_.max_pages_per_slot(),
                .k_page_stride_bytes = slot_pool_.k_page_stride_bytes(),
                .v_page_stride_bytes = slot_pool_.v_page_stride_bytes(),
                .aux_page_stride_bytes = slot_pool_.aux_page_stride_bytes(),
            };
            hybrid_ops::qsa_qkv_prep_slots_bf16(
                qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm, q.data,
                nullptr, nullptr, batch_slots_dev, rows, rows, q_heads, kv_heads, head_dim,
                rotary_dim, rt_.config().rms_norm_eps, rt_.config().rope_theta, true, c.stream,
                &kv_store, nullptr, batch_rope_off_dev);

            kernels::attn::GqaDecodePaged dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.format = kv_fmt_;
            dec.k_cache = slot_pool_.kv_k_slab();
            dec.v_cache = slot_pool_.kv_v_slab();
            dec.aux_cache = slot_pool_.kv_aux_slab();
            dec.k_page_stride_bytes = slot_pool_.k_page_stride_bytes();
            dec.v_page_stride_bytes = slot_pool_.v_page_stride_bytes();
            dec.aux_page_stride_bytes = slot_pool_.aux_page_stride_bytes();
            dec.block_tables = slot_pool_.block_tables_dev();
            dec.max_pages_per_slot = slot_pool_.max_pages_per_slot();
            dec.slots_dev = batch_slots_dev;
            dec.bucket_slots = rows;
            dec.max_rows = rows;
            dec.read_only_verify = false;
            dec.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.shape = shape;
            dec.sms = rt_.facts().sms;
            kernels::attn::gqa_decode_paged(dec, c.stream);
        }
    }

    rt_.run_dense_proj(c, attn_out, aw.o, o_out, false);
    if (!c.is_measuring()) {
        hybrid_ops::hc_post_combine(h.data, nullptr, o_out.data, nullptr, nullptr, nullptr,
                                    lw.post_norm, post_x.data, rows, hidden, 1,
                                    rt_.config().rms_norm_eps, c.stream);
    }

    bool next_q8 = false;
    rt_.run_moe_block(c, lw.moe, post_x, h, nullptr, {}, false, nullptr, false, next_q8, nullptr);
}

void MtpDrafter::emit_head(nn::Ctx& c, int rows, int step_idx,
                           nn::Tensor<const __nv_bfloat16> final_h, int draft_vocab,
                           bool stochastic, bool batched) const {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.config().vocab_size;
    const int valid_v = std::clamp(draft_vocab, 1, vocab);
    const weights::Dense& hw = rt_.weights().lm_head;
    const int top_k = stochastic ? std::min(k_mtp_sparse_k, valid_v) : 1;

    auto hsc = c.scope();
    auto batch_ids = batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals = (batched && stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids = (!batched && stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals = (!batched && stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok = dev_draft_tokens_ + step_idx;
    int32_t* const cand_ids = batched ? batch_ids.data : (stochastic ? stoch_ids.data : solo_out_tok);
    float* const cand_vals = batched ? batch_vals.data : (stochastic ? stoch_vals.data : nullptr);

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (batched) {
            MtpBatchParams* bp = batch_staging_.device_params();
            if (stochastic) {
                hybrid_ops::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, bp->in.temperature, bp->in.top_k,
                    bp->in.top_p, bp->in.seed, step_idx, MtpBatchStaging::k_max_steps,
                    bp->out.draft_tokens, c.stream);
            } else {
                hybrid_ops::mtp_scatter_draft_step_tokens(
                    cand_ids, rows, MtpBatchStaging::k_max_steps, step_idx, bp->out.draft_tokens,
                    c.stream);
            }
            return;
        }
        if (stochastic) {
            const std::size_t off =
                static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(k_mtp_sparse_k);
            kernels::head::sample_sparse_topk(
                cand_ids, cand_vals, top_k, &dev_step_stage_->temperature, &dev_step_stage_->top_k,
                &dev_step_stage_->top_p, &dev_step_stage_->seed, step_idx, solo_out_tok,
                dev_sparse_ids_ + off, dev_sparse_probs_ + off, c.stream, nullptr);
        }
    };

    const auto& pu = rt_.runtime_state().pruned_unembed;
    if (pu.ready && hw.row_map == nullptr && rows <= kernels::head::pruned::k_max_batch_rows &&
        (!stochastic || top_k <= k_graph_top_k)) {
        if (!c.is_measuring()) {
            if (!stochastic) {
                kernels::head::pruned::argmax(final_h.data, rows, pu.weights, pu.index, cand_ids,
                                              pu.ws, c.stream, nullptr, 0.0f);
                if (batched) emit_commit();
            } else {
                kernels::head::pruned::topk(final_h.data, rows, top_k, pu.weights, pu.index,
                                            cand_ids, cand_vals, pu.ws, c.stream, nullptr, false);
                emit_commit();
            }
        }
        return;
    }

    if (kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                      stage_vals.data, stage_ids.data, rt_.facts(), rt_.paths(),
                                      c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
                                      0.0f, cand_ids, cand_vals ? cand_vals : out_val.data,
                                      c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }
    if (kernels::head::supports_q6k_lm_head_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::head::q6k_topk_blocks(valid_v);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::head::q6k_lm_head_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                            q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                            c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
                                      0.0f, cand_ids, cand_vals ? cand_vals : out_val.data,
                                      c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }

    weights::Dense pruned_w = hw;
    if (pruned_w.row_map == nullptr) pruned_w.rows = valid_v;
    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(pruned_w.rows), 4u));
    auto step_logits = c.alloc<float>(rows, stride);
    nn::LmHead head{pruned_w, &rt_.facts(), &rt_.paths()};
    head.forward(c, final_h, {step_logits.data, rows, pruned_w.rows});
    auto stage_vals = c.alloc<float>(rows, kernels::head::k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(rows, kernels::head::k_topk_chunks * top_k);
    auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
    if (!c.is_measuring()) {
        kernels::head::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k, 1.0f,
                                       0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                       cand_vals ? cand_vals : out_val.data, c.stream,
                                       pruned_w.row_map);
        emit_commit();
    }
}

void MtpDrafter::emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                           const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> h_in,
                           const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                           const int64_t* batch_rope_off_dev, int draft_vocab,
                           bool stochastic) const {
    const int hidden = rt_.config().hidden;
    const bool batched = (batch_slots_dev != nullptr);
    auto step_sc = c.scope();
    nn::Tensor<__nv_bfloat16> h_cur{dev_h_cur_, rows, hidden};
    emit_input_proj(c, rows, tok_dev, {}, host_emb_dev, h_in, h_cur);
    emit_layer(c, h_cur, 0, 0, solo_pos_dev, batch_slots_dev, batch_rope_off_dev);
    auto final_h = c.alloc<__nv_bfloat16>(rows, hidden);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h_cur.data, weights_->head_norm, rows, hidden,
                                rt_.config().rms_norm_eps, final_h.data, c.stream);
    }
    emit_head(c, rows, step_idx, final_h, draft_vocab, stochastic, batched);
}

void MtpDrafter::emit_chain(nn::Ctx& c, int steps, nn::Tensor<const __nv_bfloat16> first_h_in,
                            int draft_vocab, bool stochastic) const {
    const int hidden = rt_.config().hidden;
    for (int j = 0; j < steps; ++j) {
        const int32_t* tok_ptr =
            (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> h_in =
            (j == 0) ? first_h_in : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, 1, hidden};
        emit_step(c, 1, j, tok_ptr, nullptr, h_in, pos_ptr, nullptr, nullptr, draft_vocab,
                  stochastic);
    }
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    if (abs_pos0 < 0 || !slot_pool_.initialized() || slot0_pending_h_pos() != abs_pos0) {
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }
    if (!slot0_window().contains(abs_pos0)) slot0_window().reanchor_at(abs_pos0);

    const int steps = std::min(max_steps_, slot0_window().remaining_from(abs_pos0));
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    const int hidden = rt_.config().hidden;
    const int draft_vocab = active_draft_vocab();
    const bool stochastic = temperature > 0.0f;
    const nn::Tensor<const __nv_bfloat16> pending_h{slot0_pending_h(), 1, hidden};
    auto s = static_cast<cudaStream_t>(stream);

    stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
    if (!rt_.weights().embed_on_host && graphs_enabled_) {
        const MtpGraphKey key{MtpGraphMode::propose_full, 0, steps, draft_vocab, nullptr, 1,
                              stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, steps, pending_h, draft_vocab, stochastic);
        });
        return make_proposal(steps, stochastic, draft_vocab);
    }

    if (!rt_.weights().embed_on_host) {
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_chain(c, steps, pending_h, draft_vocab, stochastic);
        return make_proposal(steps, stochastic, draft_vocab);
    }

    int32_t cur_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    for (int j = 0; j < steps; ++j) {
        stage_single_host_embed(cur_tok, stream);
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> h_in =
            (j == 0) ? pending_h : nn::Tensor<const __nv_bfloat16>{dev_h_cur_, 1, hidden};
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_step(c, 1, j, nullptr, dev_embed_stage_, h_in, pos_ptr, nullptr, nullptr, draft_vocab,
                  stochastic);
        if (j + 1 < steps) {
            CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            cur_tok = *host_step_tok_;
        }
    }
    return make_proposal(steps, stochastic, draft_vocab);
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen35::mtp::advance: missing verified tokens or taps");
    observe_tokens(verified_tokens);
    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int abs_pos0 = first_verified_pos - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    int commit_acc = accepted;
    if (chain_pos0 >= 0 && !slot0_window().contains(chain_pos0)) {
        slot0_window().reanchor_at(chain_pos0);
        commit_acc = 0;
    } else if (commit_acc > 0 && !slot0_window().contains(abs_pos0)) {
        commit_acc = 0;
    }
    const int hidden = rt_.config().hidden;
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_h{
        h_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hidden), 1, hidden};
    const bool stochastic = temperature > 0.0f;
    const int steps = std::min(max_steps_, slot0_window().remaining_from(chain_pos0));
    if (steps <= 0) {
        if (commit_acc > 0) {
            commit_verified_kv(verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                               verified_taps_bf16_dev, abs_pos0, stream);
        }
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }

    const int draft_vocab = active_draft_vocab();
    auto s = static_cast<cudaStream_t>(stream);
    if (!rt_.weights().embed_on_host && graphs_enabled_ && commit_acc <= k_max_decode_m &&
        h_rows == rt_.final_hidden_dev()) {
        stage_step_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature,
                          seed, stream);
        const MtpGraphKey key{MtpGraphMode::advance_full, commit_acc, steps, draft_vocab, h_rows,
                              1, stochastic};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            if (commit_acc > 0) {
                emit_kv_only_slot(c, 0, commit_acc, dev_step_stage_->kv_toks, {},
                                  {h_rows, commit_acc, hidden}, 0, 0, dev_step_stage_->kv_pos);
            }
            emit_chain(c, steps, anchor_h, draft_vocab, stochastic);
        });
        return make_proposal(steps, stochastic, draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, slot0_window().remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)), h_rows,
                              abs_pos0, stream);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(slot0_pending_h(), anchor_h.data,
                               static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, s));
    slot0_pending_h_pos() = chain_pos0;
    return propose(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0 + 1, temperature,
                   seed, stream);
}

void MtpDrafter::commit_pending_kv(int32_t token, int abs_pos, Stream stream) {
    if (abs_pos < 0 || !slot_pool_.initialized() || slot0_pending_h_pos() != abs_pos ||
        !slot0_window().contains(abs_pos)) {
        return;
    }
    const std::array<int32_t, 1> arr{token};
    commit_verified_kv_slot(0, arr, reinterpret_cast<const uint16_t*>(slot0_pending_h()), abs_pos,
                            stream);
}

void MtpDrafter::commit_verified_kv_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                         const uint16_t* taps_bf16_dev, int abs_pos0,
                                         Stream stream) {
    if (tokens.empty() || taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    observe_tokens(tokens);
    const MtpSlotView& st = slot_pool_.slot(slot_id);
    const int rem = st.window.remaining_from(abs_pos0);
    if (rem <= 0) return;
    const int n = std::min(static_cast<int>(tokens.size()), rem);
    if (n <= 0) return;
    const std::span<const int32_t> clipped = tokens.subspan(0, static_cast<std::size_t>(n));
    const auto* h_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (slot_id == 0 && !rt_.weights().embed_on_host && graphs_enabled_ && n <= k_max_decode_m &&
        (h_rows == rt_.final_hidden_dev() || h_rows == slot0_pending_h())) {
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(0, clipped, abs_pos0, abs_pos0, 0, 0.0f, 0ULL, stream);
        const MtpGraphKey key{MtpGraphMode::commit_kv, n, 0, 0, h_rows, 1, false};
        replay_or_emit(draft_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_kv_only_slot(c, 0, n, dev_step_stage_->kv_toks, {},
                              {h_rows, n, rt_.config().hidden}, 0, 0, dev_step_stage_->kv_pos);
        });
        return;
    }
    run_kv_pairs_slot(slot_id, clipped, h_rows, abs_pos0, stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                    int abs_pos0, Stream stream) {
    commit_verified_kv_slot(0, tokens, taps_bf16_dev, abs_pos0, stream);
}

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int n = std::min(static_cast<int>(tokens.size()), draft::k_suffix_max_tokens);
    if (n > 0) {
        std::memcpy(host_override_stage_, tokens.data(),
                    static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_override_tokens_, host_override_stage_,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    }
    return make_greedy_proposal(dev_override_tokens_, n);
}

}  // namespace seppia::models::qwen35
