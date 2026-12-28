#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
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
#include <cmath>
#include <optional>

namespace seppia::models::qwen35 {

draft::Proposal MtpBackend::make_proposal(int produced, bool stochastic,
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

void MtpBackend::observe_tokens(std::span<const int32_t> tokens) noexcept {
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

int MtpBackend::active_draft_vocab() const noexcept {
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

void MtpBackend::stage_solo_sampling(float temperature, uint64_t seed, Stream stream) {
    if (sampling_stage_in_flight_ && sampling_stage_done_) {
        cuda::sync_stage(sampling_stage_done_);
        sampling_stage_in_flight_ = false;
    }
    host_sampling_stage_->top_k = sampling_top_k_;
    host_sampling_stage_->temperature = temperature;
    host_sampling_stage_->top_p = sampling_top_p_;
    host_sampling_stage_->seed = seed;
    CUDA_CHECK(cudaMemcpyAsync(dev_sampling_stage_, host_sampling_stage_,
                               sizeof(MtpSoloSamplingStage), cudaMemcpyHostToDevice,
                               static_cast<cudaStream_t>(stream)));
    sampling_stage_done_.record(stream);
    sampling_stage_in_flight_ = true;
}

void MtpBackend::stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks,
                                  nn::TapScalar* dst_dev) const {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.weights().embed.rows;
    if (rt_.weights().embed.format == weights::DenseFormat::bf16) {
        const std::size_t rb = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        const auto* const emb_base = static_cast<const std::byte*>(rt_.weights().embed.data);
        auto s = static_cast<cudaStream_t>(c.stream);
        for (std::size_t bi = 0; bi < toks.size(); ++bi) {
            const int32_t tok = draft::sanitize_token_id(toks[bi], image_token_id());
            const int32_t safe = (tok >= 0 && tok < vocab) ? tok : 0;
            CUDA_CHECK(cudaMemcpyAsync(dst_dev + bi * static_cast<std::size_t>(hidden),
                                       emb_base + static_cast<std::size_t>(safe) * rb, rb,
                                       cudaMemcpyHostToDevice, s));
        }
        return;
    }
    auto sc = c.scope();
    nn::Embedding emb{};
    emb.table = rt_.weights().embed;
    emb.paths = &rt_.paths();
    auto out = emb.forward_host(c, toks);
    CUDA_CHECK(cudaMemcpyAsync(
        dst_dev, out.data, toks.size() * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(c.stream)));
}

void MtpBackend::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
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

void MtpBackend::emit_layer(nn::Ctx& c, nn::Tensor<__nv_bfloat16> h, int pos0, int rope_pos0,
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
        SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                     "qwen35::mtp::emit_layer: pool not initialized");
        const __nv_bfloat16* const gate_ptr = qg_ptr + head_dim;
        const int gate_hs = 2 * head_dim;
        const int gate_rs = qg_stride;
        if (!batched) {
            const MtpSlotView& s0 = pool_->slot(0);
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
            pk.k_cache = s0.kv_k;
            pk.v_cache = s0.kv_v;
            pk.aux_cache = s0.kv_aux;
            pk.shape = shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = 1;
            dec.format = kv_fmt_;
            dec.k_cache = s0.kv_k;
            dec.v_cache = s0.kv_v;
            dec.aux_cache = s0.kv_aux;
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
                .k_cache = pool_->kv_k_slab(),
                .v_cache = pool_->kv_v_slab(),
                .aux_cache = pool_->kv_aux_slab(),
                .kv_fmt = kv_fmt_,
                .block_tables = pool_->block_tables_dev(),
                .max_pages_per_slot = pool_->max_pages_per_slot(),
                .k_page_stride_bytes = pool_->k_page_stride_bytes(),
                .v_page_stride_bytes = pool_->v_page_stride_bytes(),
                .aux_page_stride_bytes = pool_->aux_page_stride_bytes(),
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
            dec.k_cache = pool_->kv_k_slab();
            dec.v_cache = pool_->kv_v_slab();
            dec.aux_cache = pool_->kv_aux_slab();
            dec.k_page_stride_bytes = pool_->k_page_stride_bytes();
            dec.v_page_stride_bytes = pool_->v_page_stride_bytes();
            dec.aux_page_stride_bytes = pool_->aux_page_stride_bytes();
            dec.block_tables = pool_->block_tables_dev();
            dec.max_pages_per_slot = pool_->max_pages_per_slot();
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

void MtpBackend::emit_head(nn::Ctx& c, int rows, int step_idx,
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
            SEPPIA_CHECK(host_ != nullptr, "qwen35::mtp::emit_head: host not bound");
            MtpBatchParams* bp = host_->batch_staging().device_params();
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
                cand_ids, cand_vals, top_k, &dev_sampling_stage_->temperature,
                &dev_sampling_stage_->top_k, &dev_sampling_stage_->top_p,
                &dev_sampling_stage_->seed, step_idx, solo_out_tok, dev_sparse_ids_ + off,
                dev_sparse_probs_ + off, c.stream, nullptr);
        }
    };

    const auto& pu = rt_.pruned_head();
    if (pu.ready && hw.row_map == nullptr && rows <= kernels::head::pruned::k_max_batch_rows &&
        (!stochastic || top_k <= k_graph_top_k)) {
        if (!c.is_measuring()) {
            if (!stochastic) {
                pu.argmax_rows(final_h.data, rows, cand_ids, c.stream, nullptr, 0.0f);
                if (batched) emit_commit();
            } else {
                pu.topk_rows(final_h.data, rows, top_k, cand_ids, cand_vals, c.stream, nullptr,
                             false);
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

void MtpBackend::emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                           const nn::TapScalar* host_emb_dev, nn::Tensor<const nn::TapScalar> h_in,
                           const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                           const int64_t* batch_rope_off_dev, int draft_vocab,
                           bool stochastic) const {
    const int hidden = rt_.config().hidden;
    const bool batched = (batch_slots_dev != nullptr);
    auto step_sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.q8_workspace().data() != nullptr) {
        q8_scope.emplace(rt_.q8_workspace().data(), rt_.q8_workspace().bytes());
    }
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

void MtpBackend::emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                                   std::span<const int32_t> host_tokens,
                                   nn::Tensor<const nn::TapScalar> h_in, int pos0, int rope_pos0,
                                   const int64_t* pos_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;

    auto sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.q8_workspace().data() != nullptr) {
        q8_scope.emplace(rt_.q8_workspace().data(), rt_.q8_workspace().bytes());
    }
    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x = c.alloc<__nv_bfloat16>(tokens, hidden);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, h_in, h);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, tokens, hidden, rt_.config().rms_norm_eps,
                                x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice =
        aw.has_fused_qkv() ? weights::slice_rows(aw.qkv, qg_dim, 2 * kv_dim) : std::nullopt;

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (kv_slice.has_value()) {
        auto kv = c.alloc<__nv_bfloat16>(tokens, 2 * kv_dim);
        rt_.run_dense_proj(c, x, *kv_slice, kv, false);
        if (tokens == 1) {
            k = {kv.data, 1, kv_dim};
            v = {kv.data ? (kv.data + kv_dim) : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                hybrid_ops::split_cols_bf16(kv.data, k.data, v.data, tokens, kv_dim, kv_dim,
                                            c.stream);
            }
        }
    } else if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(tokens, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            hybrid_ops::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
    }

    if (!c.is_measuring()) {
        SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                     "qwen35::mtp::emit_kv_only_slot: pool not initialized");
        const MtpSlotView& sv = pool_->slot(slot_id);
        kernels::norm::rms_norm(k.data, aw.k_norm, tokens * kv_heads, head_dim,
                                rt_.config().rms_norm_eps, k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.config().rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        kernels::rope::apply_neox(ra, c.stream);

        kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev != nullptr ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = sv.kv_k;
        pk.v_cache = sv.kv_v;
        pk.aux_cache = sv.kv_aux;
        pk.shape = kernels::attn::GqaShape{q_heads, kv_heads, head_dim};
        kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpBackend::emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots,
                                    const int32_t* tok_dev, nn::Tensor<const nn::TapScalar> h_in,
                                    const kernels::SlotInput* slots_dev,
                                    const int64_t* rope_off_dev) const {
    const int hidden = rt_.config().hidden;
    const int q_heads = rt_.config().q_heads;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const int rotary_dim = rt_.config().effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const FullAttnWeights& aw = lw.attn;

    auto sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.q8_workspace().data() != nullptr) {
        q8_scope.emplace(rt_.q8_workspace().data(), rt_.q8_workspace().bytes());
    }
    auto h = c.alloc<__nv_bfloat16>(total_rows, hidden);
    auto x = c.alloc<__nv_bfloat16>(total_rows, hidden);
    emit_input_proj(c, total_rows, tok_dev, {}, nullptr, h_in, h);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, lw.input_norm, total_rows, hidden,
                                rt_.config().rms_norm_eps, x.data, c.stream);
    }

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice =
        aw.has_fused_qkv() ? weights::slice_rows(aw.qkv, qg_dim, 2 * kv_dim) : std::nullopt;

    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    if (kv_slice.has_value()) {
        auto kv = c.alloc<__nv_bfloat16>(total_rows, 2 * kv_dim);
        rt_.run_dense_proj(c, x, *kv_slice, kv, false);
        k_src = kv.data;
        v_src = kv.data ? (kv.data + kv_dim) : nullptr;
        k_stride = v_stride = 2 * kv_dim;
    } else if (aw.has_fused_qkv()) {
        auto qkv = c.alloc<__nv_bfloat16>(total_rows, qg_dim + 2 * kv_dim);
        rt_.run_dense_proj(c, x, aw.qkv, qkv, false);
        k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        k_stride = v_stride = qg_dim + 2 * kv_dim;
    } else {
        auto k = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
        auto v = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
        rt_.run_dense_proj(c, x, aw.k, k, false);
        rt_.run_dense_proj(c, x, aw.v, v, false);
        k_src = k.data;
        v_src = v.data;
    }

    if (!c.is_measuring()) {
        SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                     "qwen35::mtp::emit_kv_only_slots: pool not initialized");
        const hybrid_ops::QsaDirectKvStore kv_store{
            .k_cache = pool_->kv_k_slab(),
            .v_cache = pool_->kv_v_slab(),
            .aux_cache = pool_->kv_aux_slab(),
            .kv_fmt = kv_fmt_,
            .block_tables = pool_->block_tables_dev(),
            .max_pages_per_slot = pool_->max_pages_per_slot(),
            .k_page_stride_bytes = pool_->k_page_stride_bytes(),
            .v_page_stride_bytes = pool_->v_page_stride_bytes(),
            .aux_page_stride_bytes = pool_->aux_page_stride_bytes(),
        };
        hybrid_ops::qsa_qkv_prep_slots_bf16(
            nullptr, 0, k_src, k_stride, v_src, v_stride, nullptr, aw.k_norm, nullptr, nullptr,
            nullptr, slots_dev, bucket_slots, total_rows, 0, kv_heads, head_dim, rotary_dim,
            rt_.config().rms_norm_eps, rt_.config().rope_theta, true, c.stream, &kv_store, nullptr,
            rope_off_dev);
    }
}

}  // namespace seppia::models::qwen35
