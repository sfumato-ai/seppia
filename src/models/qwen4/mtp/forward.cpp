#include "models/qwen4/mtp.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace seppia::models::qwen4 {

void MtpBackend::stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks,
                                  nn::TapScalar* dst_dev) {
    if (c.is_measuring() || toks.empty()) return;
    auto* const dst = reinterpret_cast<__nv_bfloat16*>(dst_dev);
    const int hidden = rt_.model_.hidden;
    const int vocab = rt_.weights_->embed.rows;
    const std::size_t rb = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    const auto* const base = static_cast<const std::byte*>(rt_.weights_->embed.data);
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const int32_t san = spec::sanitize_token_id(toks[i], image_token_id());
        const int32_t safe = (san >= 0 && san < vocab) ? san : 0;
        CUDA_CHECK(cudaMemcpyAsync(dst + i * static_cast<std::size_t>(hidden),
                                   base + static_cast<std::size_t>(safe) * rb, rb,
                                   cudaMemcpyHostToDevice, c.stream));
    }
}

void MtpBackend::stage_solo_sampling(float temperature, uint64_t seed, int, int32_t top_k,
                                     float top_p, Stream stream) {
    wait_sample_stage();
    host_solo_sampling_->top_k = top_k;
    host_solo_sampling_->temperature = temperature;
    host_solo_sampling_->top_p = top_p;
    host_solo_sampling_->seed = seed;
    CUDA_CHECK(cudaMemcpyAsync(dev_solo_sampling_, host_solo_sampling_, sizeof(MtpSoloSampleParams),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    sample_h2d_done_.record(stream);
    sample_h2d_in_flight_ = true;
}

void MtpBackend::emit_kv_only(nn::Ctx& c, const spec::MtpKvArgs& args) {
    const nn::Tensor<const __nv_bfloat16> hc_in{
        reinterpret_cast<const __nv_bfloat16*>(args.h_in.data), args.h_in.rows, args.h_in.cols};
    if (args.slots_dev != nullptr) {
        emit_kv_only_slots(c, args.tokens, args.bucket_slots, args.tok_dev, hc_in, args.slots_dev,
                           args.rope_off_dev);
    } else {
        emit_kv_only_slot(c, args.slot_id, args.tokens, args.tok_dev, args.host_tokens, hc_in,
                          args.cell0, args.rope_pos0, args.pos_dev);
    }
}

void MtpBackend::emit_step(nn::Ctx& c, const spec::MtpStepArgs& args) {
    const nn::Tensor<const __nv_bfloat16> hc_in{
        reinterpret_cast<const __nv_bfloat16*>(args.h_in.data), args.h_in.rows, args.h_in.cols};
    emit_step_impl(c, args.exec_slots, args.step_idx, args.tok_dev,
                   reinterpret_cast<const __nv_bfloat16*>(args.host_embed_dev), hc_in,
                   args.solo_pos_dev, args.slots_dev, args.rope_off_dev, args.draft_vocab,
                   args.stochastic, args.slots_dev != nullptr);
}

void MtpBackend::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                               std::span<const int32_t> host_tokens,
                               const __nv_bfloat16* host_emb_dev,
                               nn::Tensor<const __nv_bfloat16> hc_in,
                               nn::Tensor<__nv_bfloat16> hc_out) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = eff_hc_count(rt_.model_);
    const int hd = hc_count * hidden;

    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> emb_out{};
    if (host_emb_dev != nullptr) {
        emb_out = {const_cast<__nv_bfloat16*>(host_emb_dev), tokens, hidden};
    } else if (rt_.weights_->embed_on_host) {
        if (c.is_measuring() && host_tokens.empty()) {
            emb_out = c.alloc<__nv_bfloat16>(tokens, hidden);
        } else {
            nn::Embedding emb{};
            emb.table = rt_.weights_->embed;
            emb.paths = &rt_.cfg_.profile.precision.paths;
            emb_out = emb.forward_host(c, host_tokens);
        }
    } else {
        nn::Embedding emb{};
        emb.table = rt_.weights_->embed;
        emb.paths = &rt_.cfg_.profile.precision.paths;
        emb_out = emb(c, tok_dev, tokens);
    }

    auto e_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hd);
    if (!c.is_measuring()) {
        seppia::kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.model_.rms_norm_eps, e_norm.data, c.stream);
        kernels::grouped_rms_norm_bf16(hc_in.data, weights_->hnorm, h_norm.data, tokens,
                                          hc_count, hidden, rt_.model_.rms_norm_eps, c.stream);
    }

    if (weights_->has_fused_eh()) {
        auto concat = c.alloc<__nv_bfloat16>(tokens * hc_count, 2 * hidden);
        if (!c.is_measuring()) {
            kernels::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden,
                                           hc_count, c.stream);
        }
        rt_.make_linear(weights_->eh_proj)
            .forward(c, concat, {hc_out.data, tokens * hc_count, hidden});
    } else {
        auto e_proj = rt_.make_linear(weights_->fc_embedding)(c, e_norm);
        auto h_proj =
            rt_.make_linear(weights_->fc_hidden)(c, {h_norm.data, tokens * hc_count, hidden});
        if (!c.is_measuring()) {
            kernels::mtp_add_broadcast_bf16(h_proj.as<const __nv_bfloat16>(),
                                               e_proj.as<const __nv_bfloat16>(), hc_out.data,
                                               tokens, hidden, hc_count, c.stream);
        }
    }
}

void MtpBackend::emit_head(nn::Ctx& c, int rows, int step_idx,
                         nn::Tensor<const __nv_bfloat16> final_h, int draft_vocab, bool stochastic,
                         bool batched) const {
    const int hidden = rt_.model_.hidden;
    const int vocab = rt_.model_.vocab_size;
    const int valid_v = std::clamp(draft_vocab, 1, vocab);
    const weights::Dense& hw = rt_.weights_->lm_head;
    const int top_k = stochastic ? std::min(k_mtp_sparse_k, valid_v) : 1;

    auto hsc = c.scope();
    auto batch_ids = batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals =
        (batched && stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids = (!batched && stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals = (!batched && stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok = dev_draft_tokens_ + step_idx;
    int32_t* const cand_ids =
        batched ? batch_ids.data : (stochastic ? stoch_ids.data : solo_out_tok);
    float* const cand_vals =
        batched ? batch_vals.data : (stochastic ? stoch_vals.data : nullptr);

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (batched) {
            SEPPIA_CHECK(drafter_ != nullptr, "qwen4::mtp: unbound drafter for batched head");
            spec::MtpBatchParams* const bp = drafter_->batch_staging().device_params();
            if (stochastic) {
                kernels::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, bp->in.temperature, bp->in.top_k,
                    bp->in.top_p, bp->in.seed, step_idx, spec::MtpBatchStaging::k_max_steps,
                    bp->out.draft_tokens, c.stream);
            } else {
                kernels::mtp_scatter_draft_step_tokens(
                    cand_ids, rows, spec::MtpBatchStaging::k_max_steps, step_idx,
                    bp->out.draft_tokens, c.stream);
            }
            return;
        }
        if (stochastic) {
            const std::size_t off =
                static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(k_mtp_sparse_k);
            seppia::kernels::head::sample_sparse_topk(
                cand_ids, cand_vals, top_k, &dev_solo_sampling_->temperature,
                &dev_solo_sampling_->top_k, &dev_solo_sampling_->top_p, &dev_solo_sampling_->seed,
                step_idx, solo_out_tok, dev_sparse_ids_ + off, dev_sparse_probs_ + off, c.stream,
                nullptr);
        }
    };

    if (seppia::kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                      stage_vals.data, stage_ids.data, rt_.cfg_.facts,
                                      rt_.cfg_.profile.precision.paths, c.stream);
            seppia::kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
                                      0.0f, cand_ids, cand_vals ? cand_vals : out_val.data,
                                      c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }
    if (seppia::kernels::head::supports_q6k_lm_head_topk(hw, rows, top_k)) {
        const int n_blocks = seppia::kernels::head::q6k_topk_blocks(valid_v);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            seppia::kernels::head::q6k_lm_head_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                            q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                            c.stream);
            seppia::kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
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
    nn::LmHead head{};
    head.w = pruned_w;
    head.facts = &rt_.cfg_.facts;
    head.paths = &rt_.cfg_.profile.precision.paths;
    head.forward(c, final_h, {step_logits.data, rows, pruned_w.rows});
    if (stochastic) {
        auto stage_vals = c.alloc<float>(rows, seppia::kernels::head::k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, seppia::kernels::head::k_topk_chunks * top_k);
        if (!c.is_measuring()) {
            seppia::kernels::head::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k,
                                           1.0f, 0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                           cand_vals, c.stream, pruned_w.row_map);
            emit_commit();
        }
        return;
    }
    if (!c.is_measuring()) {
        const seppia::kernels::head::Workspace hws{rt_.state_->head_scratch,
                                           rt_.state_->head_scratch_bytes,
                                           rt_.state_->head_counters,
                                           rt_.state_->head_counter_bytes};
        nn::Sampler sampler{};
        sampler.argmax(c, {step_logits.data, rows, pruned_w.rows}, cand_ids, stride, hws);
        if (batched) emit_commit();
    }
}

void MtpBackend::emit_step_impl(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                         const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                         const int64_t* solo_pos_dev, const seppia::kernels::SlotInput* batch_slots_dev,
                         const int64_t* batch_rope_off_dev, int draft_vocab, bool stochastic,
                         bool batched) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = eff_hc_count(rt_.model_);
    const int hd = hc_count * hidden;
    const int q_heads = rt_.model_.q_heads;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;
    const seppia::kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto sc = c.scope();
    if (!c.is_measuring() && rt_.state_ != nullptr && rt_.state_->q8_workspace.data() != nullptr &&
        c.q8_ws.data == nullptr) {
        c.q8_ws = {rt_.state_->q8_workspace.data(), rt_.state_->q8_workspace.bytes()};
    }
    nn::Tensor<__nv_bfloat16> hc_state{dev_hc_cur_, rows, hd};
    emit_input_proj(c, rows, tok_dev, {}, host_emb_dev, hc_in, hc_state);

    auto hc_norm = c.alloc<__nv_bfloat16>(rows, hd);
    bool hc_mlp_q8 = false;
    {
        auto asc = c.scope();
        auto inj_attn = c.alloc<float>(rows, hc_count);
        const bool want_qkv_q8 =
            lw.qsa.qkv.data != nullptr
                ? seppia::kernels::dense::can_prepare_q8_1(lw.qsa.qkv, rows)
                : (seppia::kernels::dense::can_prepare_q8_1(lw.qsa.q, rows) ||
                   seppia::kernels::dense::can_prepare_q8_1(lw.qsa.k, rows) ||
                   seppia::kernels::dense::can_prepare_q8_1(lw.qsa.v, rows));
        bool x_q8 = false;
        auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, inj_attn.data, false, want_qkv_q8,
                                nullptr, 0, -1, x_q8);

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
        if (lw.qsa.qkv.data != nullptr) {
            auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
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
            const auto qg = rt_.run_linear_bf16_prepared(c, lw.qsa.q, x, x_q8);
            k_solo = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
            v_solo = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
            qg_ptr = qg.data;
            k_src = k_solo.data;
            v_src = v_solo.data;
        }

        auto q = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
        auto attn_out = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
        auto dec_ws = c.alloc_ws(batched
                                     ? seppia::kernels::attn::gqa_decode_paged_scratch_bytes(rows, shape)
                                     : seppia::kernels::attn::gqa_decode_scratch_bytes(1, shape));

        if (!c.is_measuring()) {
            SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                         "qwen4::mtp::emit_step: slot pool not initialized");
            const __nv_bfloat16* const gate_ptr = qg_ptr + head_dim;
            const int gate_hs = 2 * head_dim;
            const int gate_rs = qg_stride;
            if (!batched) {
                const spec::MtpSlotView& s0 = pool_->slot(0);
                kernels::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, 1, q_heads, head_dim,
                                              rt_.model_.rms_norm_eps, c.stream);
                seppia::kernels::norm::rms_norm(k_solo.data, lw.qsa.k_norm, kv_heads, head_dim,
                                        rt_.model_.rms_norm_eps, k_solo.data, c.stream);

                seppia::kernels::rope::Args ra{};
                ra.q = q.data;
                ra.k = k_solo.data;
                ra.tokens = 1;
                ra.q_heads = q_heads;
                ra.kv_heads = kv_heads;
                ra.pos_offset = 0;
                ra.positions = solo_pos_dev + 1;
                ra.pos_stride = 0;
                ra.params.theta = rt_.model_.rope_theta;
                ra.params.head_dim = head_dim;
                ra.params.rotary_dim = rotary_dim;
                seppia::kernels::rope::apply_neox(ra, c.stream);

                seppia::kernels::attn::GqaPackKv pk{};
                pk.format = kv_fmt_;
                pk.k = k_solo.data;
                pk.v = v_solo.data;
                pk.tokens = 1;
                pk.pos0 = 0;
                pk.pos_dev = solo_pos_dev;
                pk.k_cache = s0.kv_k;
                pk.v_cache = s0.kv_v;
                pk.aux_cache = s0.kv_aux;
                pk.shape = shape;
                seppia::kernels::attn::gqa_pack_kv(pk, c.stream);

                seppia::kernels::attn::GqaDecode dec{};
                dec.q = q.data;
                dec.gate = gate_ptr;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.m = 1;
                dec.format = kv_fmt_;
                dec.k_cache = s0.kv_k;
                dec.v_cache = s0.kv_v;
                dec.aux_cache = s0.kv_aux;
                dec.pos0 = 0;
                dec.pos_dev = solo_pos_dev;
                dec.max_ctx_tokens = max_ctx_tokens_;
                dec.selected_blocks = nullptr;
                dec.top_blocks = 0;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                seppia::kernels::attn::gqa_decode(dec, c.stream);
            } else {
                const kernels::QsaDirectKvStore kv_store{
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
                kernels::qsa_qkv_prep_slots_bf16(
                    qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, lw.qsa.q_norm,
                    lw.qsa.k_norm, q.data, nullptr, nullptr, batch_slots_dev, rows, rows, q_heads,
                    kv_heads, head_dim, rotary_dim, rt_.model_.rms_norm_eps, rt_.model_.rope_theta,
                    true, c.stream, &kv_store, nullptr, batch_rope_off_dev);

                seppia::kernels::attn::GqaDecodePaged dec{};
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
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                dec.sms = rt_.cfg_.facts.sms;
                seppia::kernels::attn::gqa_decode_paged(dec, c.stream);
            }
        }

        auto o_out = rt_.make_linear(lw.qsa.o)(c, attn_out);
        const weights::Dense& mlp_down =
            lw.hc_mlp.has_merged_down_inject() ? lw.hc_mlp.down_inject : lw.hc_mlp.down;
        const bool want_mlp_hc_q8 =
            !c.is_measuring() && seppia::kernels::dense::can_prepare_q8_1(mlp_down, rows);
        if (!c.is_measuring()) {
            const seppia::kernels::dense::Q8Scratch q8 =
                want_mlp_hc_q8 ? seppia::kernels::dense::q8_1_scratch(c.q8_ws) : seppia::kernels::dense::Q8Scratch{};
            hc_mlp_q8 = kernels::hc_post_combine(
                hc_state.data, nullptr, o_out.as<const __nv_bfloat16>(), nullptr, nullptr,
                inj_attn.data, lw.hc_mlp.norm,
                hc_norm.data, rows, hidden, hc_count, rt_.model_.rms_norm_eps, c.stream,
                want_mlp_hc_q8 ? q8.qs : nullptr, want_mlp_hc_q8 ? q8.ds : nullptr);
        }
    }

    bool next_hc_q8 = false;
    {
        auto msc = c.scope();
        auto inj_mlp = c.alloc<float>(rows, hc_count);
        const bool want_mlp_q8 =
            seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, rows) ||
            seppia::kernels::dense::can_prepare_q8_1(lw.moe.shared_up, rows) ||
            seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, rows,
                                                     nn::moe_shape(rt_.model_));
        bool x_mlp_q8 = false;
        auto x_mlp = rt_.run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj_mlp.data, hc_mlp_q8,
                                    want_mlp_q8, nullptr, 0, -1, x_mlp_q8);
        const weights::Dense& head_down = weights_->hc_head.has_merged_down_inject()
                                              ? weights_->hc_head.down_inject
                                              : weights_->hc_head.down;
        const bool want_head_hc_q8 = seppia::kernels::dense::can_prepare_q8_1(head_down, rows);
        rt_.run_moe_and_combine(c, lw, x_mlp, x_mlp_q8, hc_state, inj_mlp.data,
                                weights_->hc_head.norm, hc_norm, want_head_hc_q8, next_hc_q8,
                                false);
    }

    bool final_q8 = false;
    auto final_h = rt_.run_hc_mix(c, weights_->hc_head, hc_state, hc_norm, nullptr, next_hc_q8,
                                  false, nullptr, 0, -1, final_q8);

    emit_head(c, rows, step_idx, final_h, draft_vocab, stochastic, batched);
}

void MtpBackend::emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0,
                                 const int64_t* pos_dev) const {
    const int hd = hc_dim();
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    auto sc = c.scope();
    if (!c.is_measuring() && rt_.state_ != nullptr && rt_.state_->q8_workspace.data() != nullptr &&
        c.q8_ws.data == nullptr) {
        c.q8_ws = {rt_.state_->q8_workspace.data(), rt_.state_->q8_workspace.bytes()};
    }
    auto hc_state = c.alloc<__nv_bfloat16>(tokens, hd);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, hc_in, hc_state);

    const int qg_dim = rt_.model_.q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice = (lw.qsa.qkv.data != nullptr)
                              ? weights::slice_rows(lw.qsa.qkv, qg_dim, 2 * kv_dim)
                              : std::nullopt;
    const bool want_kv_q8 =
        kv_slice.has_value()
            ? seppia::kernels::dense::can_prepare_q8_1(*kv_slice, tokens)
            : (lw.qsa.qkv.data != nullptr
                   ? seppia::kernels::dense::can_prepare_q8_1(lw.qsa.qkv, tokens)
                   : (seppia::kernels::dense::can_prepare_q8_1(lw.qsa.k, tokens) ||
                      seppia::kernels::dense::can_prepare_q8_1(lw.qsa.v, tokens)));

    bool x_q8 = false;
    auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, nullptr, false, want_kv_q8, nullptr, 0,
                            -1, x_q8);

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (kv_slice.has_value()) {
        auto kv = rt_.run_linear_bf16_prepared(c, *kv_slice, x, x_q8);
        if (tokens == 1) {
            k = {kv.data, 1, kv_dim};
            v = {kv.data ? (kv.data + kv_dim) : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                kernels::split_cols_bf16(kv.data, k.data, v.data, tokens, kv_dim, kv_dim,
                                            c.stream);
            }
        }
    } else if (lw.qsa.qkv.data != nullptr) {
        auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            kernels::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
        v = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
    }

    if (!c.is_measuring()) {
        SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                     "qwen4::mtp::emit_kv_only_slot: slot pool not initialized");
        const spec::MtpSlotView& sv = pool_->slot(slot_id);
        seppia::kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                rt_.model_.rms_norm_eps, k.data, c.stream);

        seppia::kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = pos_dev != nullptr ? 0 : rope_pos0;
        ra.positions = pos_dev != nullptr ? (pos_dev + 1) : nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.model_.rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        seppia::kernels::rope::apply_neox(ra, c.stream);

        seppia::kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev != nullptr ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = sv.kv_k;
        pk.v_cache = sv.kv_v;
        pk.aux_cache = sv.kv_aux;
        pk.shape = seppia::kernels::attn::GqaShape{
            .q_heads = rt_.model_.q_heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
        };
        seppia::kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpBackend::emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots,
                                  const int32_t* tok_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                                  const seppia::kernels::SlotInput* slots_dev,
                                  const int64_t* rope_off_dev) const {
    const int hd = hc_dim();
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    auto sc = c.scope();
    if (!c.is_measuring() && rt_.state_ != nullptr && rt_.state_->q8_workspace.data() != nullptr &&
        c.q8_ws.data == nullptr) {
        c.q8_ws = {rt_.state_->q8_workspace.data(), rt_.state_->q8_workspace.bytes()};
    }
    auto hc_state = c.alloc<__nv_bfloat16>(total_rows, hd);
    emit_input_proj(c, total_rows, tok_dev, {}, nullptr, hc_in, hc_state);

    const int qg_dim = rt_.model_.q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const auto kv_slice = (lw.qsa.qkv.data != nullptr)
                              ? weights::slice_rows(lw.qsa.qkv, qg_dim, 2 * kv_dim)
                              : std::nullopt;
    const bool want_kv_q8 =
        kv_slice.has_value()
            ? seppia::kernels::dense::can_prepare_q8_1(*kv_slice, total_rows)
            : (lw.qsa.qkv.data != nullptr
                   ? seppia::kernels::dense::can_prepare_q8_1(lw.qsa.qkv, total_rows)
                   : (seppia::kernels::dense::can_prepare_q8_1(lw.qsa.k, total_rows) ||
                      seppia::kernels::dense::can_prepare_q8_1(lw.qsa.v, total_rows)));

    bool x_q8 = false;
    auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, nullptr, false, want_kv_q8, nullptr, 0,
                            -1, x_q8);

    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int k_stride = kv_dim;
    int v_stride = kv_dim;
    if (kv_slice.has_value()) {
        auto kv = rt_.run_linear_bf16_prepared(c, *kv_slice, x, x_q8);
        k_src = kv.data;
        v_src = kv.data ? (kv.data + kv_dim) : nullptr;
        k_stride = v_stride = 2 * kv_dim;
    } else if (lw.qsa.qkv.data != nullptr) {
        auto qkv = rt_.run_linear_bf16_prepared(c, lw.qsa.qkv, x, x_q8);
        k_src = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        k_stride = v_stride = qg_dim + 2 * kv_dim;
    } else {
        auto k = rt_.run_linear_bf16_prepared(c, lw.qsa.k, x, x_q8);
        auto v = rt_.run_linear_bf16_prepared(c, lw.qsa.v, x, x_q8);
        k_src = k.data;
        v_src = v.data;
    }

    if (!c.is_measuring()) {
        SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                     "qwen4::mtp::emit_kv_only_slots: slot pool not initialized");
        const kernels::QsaDirectKvStore kv_store{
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
        kernels::qsa_qkv_prep_slots_bf16(
            nullptr, 0, k_src, k_stride, v_src, v_stride, nullptr, lw.qsa.k_norm, nullptr, nullptr,
            nullptr, slots_dev, bucket_slots, total_rows, 0, kv_heads, head_dim, rotary_dim,
            rt_.model_.rms_norm_eps, rt_.model_.rope_theta, true, c.stream, &kv_store, nullptr,
            rope_off_dev);
    }
}

}  // namespace seppia::models::qwen4
