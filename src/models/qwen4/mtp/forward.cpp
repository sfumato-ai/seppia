#include "models/qwen4/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/weight_layout.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>

namespace seppia::models::qwen4 {
namespace {

constexpr int k_conf_top_k = 8;

int32_t* conf_ids_dev(MtpStepStage* stage) noexcept {
    return reinterpret_cast<int32_t*>(reinterpret_cast<std::byte*>(stage) + k_stage_conf_off);
}

float* conf_vals_dev(MtpStepStage* stage) noexcept {
    return reinterpret_cast<float*>(reinterpret_cast<std::byte*>(stage) + k_stage_conf_off + 64);
}

float* conf_vals_host(int32_t* host_tok_stage) noexcept {
    return reinterpret_cast<float*>(reinterpret_cast<std::byte*>(host_tok_stage) + k_host_conf_off);
}

float topk_peak_prob(const float* vals, int k) noexcept {
    const float z0 = vals[0];
    float sum = 1.0f;
    for (int i = 1; i < k; ++i) {
        if (vals[i] > -1e30f) sum += std::exp(vals[i] - z0);
    }
    return 1.0f / sum;
}

constexpr const char* k_mtp_graph_fallback_reason = "qwen4::mtp: graph capture failed";

}  // namespace


void MtpDrafter::stage_single_host_embed(int32_t token, Stream stream) {
    const int32_t safe = draft::sanitize_token_id(token, image_token_id());
    SEPPIA_CHECK(safe >= 0 && safe < rt_.model_.vocab_size, "qwen4::mtp: token id out of range");
    const std::size_t rb = static_cast<std::size_t>(rt_.model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(rt_.weights_->embed.data);
    CUDA_CHECK(cudaMemcpyAsync(dev_embed_stage_, base + static_cast<std::size_t>(safe) * rb, rb,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::stage_step_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps, float temperature,
                                   uint64_t seed, Stream stream) {
    const int n_kv = static_cast<int>(kv_tokens.size());
    SEPPIA_CHECK(n_kv >= 0 && n_kv <= k_max_decode_m, "qwen4::mtp: kv_tokens exceeds staging cap");
    SEPPIA_CHECK(steps >= 0 && steps <= k_max_mtp_steps, "qwen4::mtp: steps exceeds staging cap");

    const int64_t rope_delta = rt_.state_->rope_pos_delta[0];
    for (int i = 0; i < n_kv; ++i) {
        host_step_stage_->kv_toks[i] = draft::sanitize_token_id(kv_tokens[static_cast<std::size_t>(i)], image_token_id());
    }
    host_step_stage_->anchor_tok = draft::sanitize_token_id(anchor_token, image_token_id());
    host_step_stage_->top_k = sampling_top_k_;
    host_step_stage_->temperature = temperature;
    host_step_stage_->top_p = sampling_top_p_;
    host_step_stage_->seed = seed;
    host_step_stage_->kv_pos[0] = static_cast<int64_t>(slot0_window().cell_of(kv_pos0));
    host_step_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + rope_delta;
    for (int j = 0; j < steps; ++j) {
        host_step_stage_->step_pos[j * 2] = static_cast<int64_t>(slot0_window().cell_of(chain_pos0 + j));
        host_step_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + rope_delta;
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_step_stage_, host_step_stage_, sizeof(MtpStepStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 const __nv_bfloat16* host_emb_dev,
                                 nn::Tensor<const __nv_bfloat16> hc_in,
                                 nn::Tensor<__nv_bfloat16> hc_out) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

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
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.model_.rms_norm_eps, e_norm.data, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_in.data, weights_->hnorm, h_norm.data, tokens,
                                          hc_count, hidden, rt_.model_.rms_norm_eps, c.stream);
    }

    if (weights_->has_fused_eh()) {
        auto concat = c.alloc<__nv_bfloat16>(tokens * hc_count, 2 * hidden);
        if (!c.is_measuring()) {
            kernels_q4::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden,
                                           hc_count, c.stream);
        }
        rt_.make_linear(weights_->eh_proj)
            .forward(c, concat, {hc_out.data, tokens * hc_count, hidden});
    } else {
        auto e_proj = rt_.make_linear(weights_->fc_embedding)(c, e_norm);
        auto h_proj =
            rt_.make_linear(weights_->fc_hidden)(c, {h_norm.data, tokens * hc_count, hidden});
        if (!c.is_measuring()) {
            kernels_q4::mtp_add_broadcast_bf16(h_proj.data, e_proj.data, hc_out.data, tokens,
                                               hidden, hc_count, c.stream);
        }
    }
}

void MtpDrafter::emit_head(nn::Ctx& c, int rows, int step_idx,
                           nn::Tensor<const __nv_bfloat16> final_h, int draft_vocab,
                           bool stochastic, bool batched) const {
    const int hidden = rt_.model_.hidden;
    const int vocab = rt_.model_.vocab_size;
    const int valid_v = std::clamp(draft_vocab, 1, vocab);
    const weights::Dense& hw = rt_.weights_->lm_head;
    const int top_k =
        stochastic ? std::min(k_mtp_sparse_k, valid_v)
                   : ((!batched && tau_ > 0.0f && max_steps_ > 1) ? std::min(k_conf_top_k, valid_v)
                                                                  : 1);

    auto hsc = c.scope();
    auto batch_ids = batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals =
        (batched && stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids = (!batched && stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals = (!batched && stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok = dev_draft_tokens_ + step_idx;
    int32_t* const cand_ids =
        batched ? batch_ids.data
                : (stochastic ? stoch_ids.data
                              : ((top_k > 1) ? conf_ids_dev(dev_step_stage_) : solo_out_tok));
    float* const cand_vals =
        batched ? batch_vals.data
                : (stochastic ? stoch_vals.data
                              : ((top_k > 1) ? conf_vals_dev(dev_step_stage_) : nullptr));

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (batched) {
            if (stochastic) {
                MtpBatchParams* bp = batch_staging_.device_params();
                kernels_q4::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, bp->in.temperature, bp->in.top_k,
                    bp->in.top_p, bp->in.seed, step_idx, MtpBatchStaging::k_max_steps,
                    bp->out.draft_tokens, c.stream);
            } else {
                kernels_q4::mtp_scatter_draft_step_tokens(
                    cand_ids, rows, MtpBatchStaging::k_max_steps, step_idx,
                    batch_staging_.device_params()->out.draft_tokens, c.stream);
            }
            return;
        }
        if (stochastic) {
            const std::size_t off =
                static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(k_mtp_sparse_k);
            kernels::head::sample_sparse_topk(
                cand_ids, cand_vals, top_k, &dev_step_stage_->temperature, &dev_step_stage_->top_k,
                &dev_step_stage_->top_p, &dev_step_stage_->seed, step_idx, solo_out_tok,
                dev_sparse_ids_ + off, dev_sparse_probs_ + off, c.stream,
                conf_vals_dev(dev_step_stage_));
        } else if (top_k > 1) {
            CUDA_CHECK(cudaMemcpyAsync(solo_out_tok, cand_ids, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    };

    if (kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(final_h.data, rows, hidden, hw, valid_v, top_k,
                                      stage_vals.data, stage_ids.data, rt_.cfg_.facts,
                                      rt_.cfg_.profile.precision.paths, c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k,
                                         1.0f, 0.0f, cand_ids,
                                         cand_vals ? cand_vals : out_val.data, c.stream,
                                         hw.row_map);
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
                                               q8_qs.data, q8_d.data, stage_vals.data,
                                               stage_ids.data, c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k,
                                         1.0f, 0.0f, cand_ids,
                                         cand_vals ? cand_vals : out_val.data, c.stream,
                                         hw.row_map);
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
    if (stochastic || top_k > 1) {
        auto stage_vals = c.alloc<float>(rows, kernels::head::k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, kernels::head::k_topk_chunks * top_k);
        if (!c.is_measuring()) {
            kernels::head::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k,
                                              1.0f, 0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                              cand_vals, c.stream, pruned_w.row_map);
            emit_commit();
        }
        return;
    }
    if (!c.is_measuring()) {
        const kernels::head::Workspace hws{rt_.state_->head_scratch,
                                           rt_.state_->head_scratch_bytes,
                                           rt_.state_->head_counters,
                                           rt_.state_->head_counter_bytes};
        nn::Sampler sampler{};
        sampler.argmax(c, {step_logits.data, rows, pruned_w.rows}, cand_ids, stride, hws);
        if (batched) emit_commit();
    }
}

void MtpDrafter::emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                           const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                           const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                           const int64_t* batch_rope_off_dev, int draft_vocab,
                           bool stochastic) const {
    const bool batched = (batch_slots_dev != nullptr);
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = rt_.model_.q_heads;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto sc = c.scope();
    std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && rt_.state_ != nullptr && rt_.state_->q8_workspace.data() != nullptr) {
        q8_scope.emplace(rt_.state_->q8_workspace.data(), rt_.state_->q8_workspace.bytes());
    }
    nn::Tensor<__nv_bfloat16> hc_state{dev_hc_cur_, rows, hc_dim};
    emit_input_proj(c, rows, tok_dev, {}, host_emb_dev, hc_in, hc_state);

    auto hc_norm = c.alloc<__nv_bfloat16>(rows, hc_dim);
    bool hc_mlp_q8 = false;
    {
        auto asc = c.scope();
        auto inj_attn = c.alloc<float>(rows, hc_count);
        const bool want_qkv_q8 =
            lw.qsa.qkv.data != nullptr
                ? kernels::dense::can_prepare_q8_1(lw.qsa.qkv, rows)
                : (kernels::dense::can_prepare_q8_1(lw.qsa.q, rows) ||
                   kernels::dense::can_prepare_q8_1(lw.qsa.k, rows) ||
                   kernels::dense::can_prepare_q8_1(lw.qsa.v, rows));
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
                                     ? kernels::attn::gqa_decode_paged_scratch_bytes(rows, shape)
                                     : kernels::attn::gqa_decode_scratch_bytes(1, shape));

        if (!c.is_measuring()) {
            const __nv_bfloat16* const gate_ptr = qg_ptr + head_dim;
            const int gate_hs = 2 * head_dim;
            const int gate_rs = qg_stride;
            if (!batched) {
                kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, 1, q_heads, head_dim,
                                              rt_.model_.rms_norm_eps, c.stream);
                kernels::norm::rms_norm(k_solo.data, lw.qsa.k_norm, kv_heads, head_dim,
                                        rt_.model_.rms_norm_eps, k_solo.data, c.stream);

                kernels::rope::Args ra{};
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
                kernels::rope::apply_neox(ra, c.stream);

                kernels::attn::GqaPackKv pk{};
                pk.format = kv_fmt_;
                pk.k = k_solo.data;
                pk.v = v_solo.data;
                pk.tokens = 1;
                pk.pos0 = 0;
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
                dec.pos0 = 0;
                dec.pos_dev = solo_pos_dev;
                dec.max_ctx_tokens = max_ctx_tokens_;
                dec.selected_blocks = nullptr;
                dec.top_blocks = 0;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                kernels::attn::gqa_decode(dec, c.stream);
            } else {
                const kernels_q4::QsaDirectKvStore kv_store{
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
                kernels_q4::qsa_qkv_prep_slots_bf16(
                    qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, lw.qsa.q_norm,
                    lw.qsa.k_norm, q.data, nullptr, nullptr, batch_slots_dev, rows, rows, q_heads,
                    kv_heads, head_dim, rotary_dim, rt_.model_.rms_norm_eps, rt_.model_.rope_theta,
                    true, c.stream, &kv_store, nullptr, batch_rope_off_dev);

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
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                dec.sms = rt_.cfg_.facts.sms;
                kernels::attn::gqa_decode_paged(dec, c.stream);
            }
        }

        auto o_out = rt_.make_linear(lw.qsa.o)(c, attn_out);
        const weights::Dense& mlp_down =
            lw.hc_mlp.has_merged_down_inject() ? lw.hc_mlp.down_inject : lw.hc_mlp.down;
        const bool want_mlp_hc_q8 =
            !c.is_measuring() && kernels::dense::can_prepare_q8_1(mlp_down, rows);
        if (!c.is_measuring()) {
            const kernels::dense::Q8Scratch q8 =
                want_mlp_hc_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_mlp_q8 = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, o_out.data, nullptr, nullptr, inj_attn.data, lw.hc_mlp.norm,
                hc_norm.data, rows, hidden, hc_count, rt_.model_.rms_norm_eps, c.stream,
                want_mlp_hc_q8 ? q8.qs : nullptr, want_mlp_hc_q8 ? q8.ds : nullptr);
        }
    }

    bool next_hc_q8 = false;
    {
        auto msc = c.scope();
        auto inj_mlp = c.alloc<float>(rows, hc_count);
        const bool want_mlp_q8 =
            kernels::dense::can_prepare_q8_1(lw.moe.shared_gate, rows) ||
            kernels::dense::can_prepare_q8_1(lw.moe.shared_up, rows) ||
            kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, rows,
                                                     nn::moe_shape(rt_.model_));
        bool x_mlp_q8 = false;
        auto x_mlp = rt_.run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj_mlp.data, hc_mlp_q8,
                                    want_mlp_q8, nullptr, 0, -1, x_mlp_q8);
        const weights::Dense& head_down = weights_->hc_head.has_merged_down_inject()
                                              ? weights_->hc_head.down_inject
                                              : weights_->hc_head.down;
        const bool want_head_hc_q8 = kernels::dense::can_prepare_q8_1(head_down, rows);
        rt_.run_moe_and_combine(c, lw, x_mlp, x_mlp_q8, hc_state, inj_mlp.data,
                                weights_->hc_head.norm, hc_norm, want_head_hc_q8, next_hc_q8,
                                false);
    }

    bool final_q8 = false;
    auto final_h = rt_.run_hc_mix(c, weights_->hc_head, hc_state, hc_norm, nullptr, next_hc_q8,
                                  false, nullptr, 0, -1, final_q8);

    emit_head(c, rows, step_idx, final_h, draft_vocab, stochastic, batched);
}

void MtpDrafter::emit_chain(nn::Ctx& c, int start_step, int end_step,
                            nn::Tensor<const __nv_bfloat16> first_hc_in, int draft_vocab,
                            bool stochastic) const {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    for (int j = start_step; j < end_step; ++j) {
        const int32_t* tok_ptr =
            (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
        const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const __nv_bfloat16> hc_in =
            (j == start_step) ? first_hc_in
                              : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
        emit_step(c, 1, j, tok_ptr, nullptr, hc_in, pos_ptr, nullptr, nullptr, draft_vocab,
                  stochastic);
    }
}

draft::Proposal MtpDrafter::run_chain(int32_t anchor_token, int abs_pos0,
                                      nn::Tensor<const __nv_bfloat16> first_hc_in,
                                      float temperature, uint64_t seed, Stream stream) {
    const int rem = slot0_window().remaining_from(abs_pos0);
    if (rem <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
    const int steps = std::min(max_steps_, rem);
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    auto s = static_cast<cudaStream_t>(stream);
    const bool stochastic = temperature > 0.0f;
    const int draft_vocab = active_draft_vocab();
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;

    stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);

    const float tau = (max_steps_ > 1) ? tau_ : 0.0f;
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const float* const d_conf = conf_vals_dev(dev_step_stage_);
    int produced = 0;
    float cum_prob = 1.0f;

    if (!rt_.weights_->embed_on_host) {
        for (int j = 0; j < steps; ++j) {
            const int32_t* tok_ptr =
                (j == 0) ? &dev_step_stage_->anchor_tok : (dev_draft_tokens_ + (j - 1));
            const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const __nv_bfloat16> hc_in =
                (j == 0) ? first_hc_in : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_step(c, 1, j, tok_ptr, nullptr, hc_in, pos_ptr, nullptr, nullptr, draft_vocab,
                      stochastic);
            ++produced;
            if (tau > 0.0f && j + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf,
                                           static_cast<std::size_t>(k_conf_top_k) * sizeof(float),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                if (cum_prob < tau) break;
            }
        }
    } else {
        int32_t cur_tok = draft::sanitize_token_id(anchor_token, image_token_id());
        for (int j = 0; j < steps; ++j) {
            stage_single_host_embed(cur_tok, stream);
            const int64_t* pos_ptr = dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const __nv_bfloat16> hc_in =
                (j == 0) ? first_hc_in : nn::Tensor<const __nv_bfloat16>{dev_hc_cur_, 1, hc_dim};
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_step(c, 1, j, nullptr, dev_embed_stage_, hc_in, pos_ptr, nullptr, nullptr,
                      draft_vocab, stochastic);
            ++produced;
            if (j + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                if (tau > 0.0f) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        h_conf, d_conf, static_cast<std::size_t>(k_conf_top_k) * sizeof(float),
                        cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                if (tau > 0.0f) {
                    cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                    if (cum_prob < tau) break;
                }
                cur_tok = *host_step_tok_;
            }
        }
    }

    return make_proposal(produced, stochastic, draft_vocab);
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    if (abs_pos0 < 0 || slot0_pending_hc_pos() != abs_pos0) {
        return make_greedy_proposal(dev_draft_tokens_, 0);
    }
    if (!slot0_window().contains(abs_pos0)) {
        slot0_window().reanchor_at(abs_pos0);
    }

    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const nn::Tensor<const __nv_bfloat16> pending_hc{slot0_pending_hc(), 1, hc_dim};
    const bool stochastic = temperature > 0.0f;

    if (!rt_.weights_->embed_on_host && graphs_enabled_) {
        const int steps = std::min(max_steps_, slot0_window().remaining_from(abs_pos0));
        if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
        const int draft_vocab = active_draft_vocab();
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
        const bool adaptive = (steps > 1 && tau_ > 0.0f);
        const int init_steps = adaptive ? 1 : steps;
        const MtpGraphKey key{
            adaptive ? MtpGraphMode::propose_d1 : MtpGraphMode::propose_full, 0, init_steps,
            draft_vocab, nullptr, 1, stochastic};
        model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, 0, init_steps, pending_hc, draft_vocab, stochastic);
        });
        const int produced =
            adaptive ? run_adaptive_tail(steps, draft_vocab, stochastic, 1.0f, false, stream)
                     : steps;
        return make_proposal(produced, stochastic, draft_vocab);
    }

    return run_chain(anchor_token, abs_pos0, pending_hc, temperature, seed, stream);
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen4::mtp::advance: missing verified tokens or taps");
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
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_hc{
        hc_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hc_dim), 1, hc_dim};
    const bool stochastic = temperature > 0.0f;

    if (!rt_.weights_->embed_on_host && graphs_enabled_ && commit_acc <= k_max_decode_m &&
        hc_rows == rt_.state_->dev_hc_mid) {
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
        stage_step_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature,
                          seed, stream);
        const bool adaptive = (steps > 1 && tau_ > 0.0f);
        const int init_steps = adaptive ? 1 : steps;
        const MtpGraphKey key{
            adaptive ? MtpGraphMode::advance_d1 : MtpGraphMode::advance_full, commit_acc,
            init_steps, draft_vocab, hc_rows, 1, stochastic, 0, 0, anchor_hc.data};
        model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            if (commit_acc > 0) {
                emit_kv_only_slot(c, 0, commit_acc, dev_step_stage_->kv_toks, {},
                                  {hc_rows, commit_acc, hc_dim}, 0, 0, dev_step_stage_->kv_pos);
            }
            emit_chain(c, 0, init_steps, anchor_hc, draft_vocab, stochastic);
        });
        const int produced =
            adaptive ? run_adaptive_tail(steps, draft_vocab, stochastic, 1.0f, false, stream)
                     : steps;
        return make_proposal(produced, stochastic, draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, slot0_window().remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                              hc_rows, abs_pos0, stream);
        }
    }
    return run_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0, anchor_hc,
                     temperature, seed, stream);
}

int MtpDrafter::run_adaptive_tail(int steps, int draft_vocab, bool stochastic, float initial_conf,
                                  bool have_initial_conf, Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const float* const d_conf = conf_vals_dev(dev_step_stage_);
    const nn::Tensor<const __nv_bfloat16> cur_hc{dev_hc_cur_, 1, hc_dim()};
    const std::size_t conf_bytes =
        stochastic ? sizeof(float) : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
    int produced = 1;
    float cum_prob = 1.0f;
    for (int j = 1; j < steps; ++j) {
        if (j == 1 && have_initial_conf) {
            cum_prob *= initial_conf;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf, conf_bytes, cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
        }
        if (cum_prob < tau_) break;
        const MtpGraphKey kj{MtpGraphMode::tail_after_d1, j, 1, draft_vocab, nullptr, 1,
                             stochastic};
        model::replay_or_emit(draft_graphs_, kj, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, j, j + 1, cur_hc, draft_vocab, stochastic);
        });
        ++produced;
    }
    return produced;
}

int32_t MtpDrafter::run_d1_step(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                int kv_pos0, int chain_pos0, int steps,
                                nn::Tensor<const __nv_bfloat16> first_hc_in,
                                const __nv_bfloat16* kv_hc_rows, MtpGraphMode mode,
                                const void* taps_key, float temperature, uint64_t seed,
                                float* out_conf, Stream stream) {
    const int accepted = static_cast<int>(kv_tokens.size());
    const int draft_vocab = active_draft_vocab();
    const int hd = hc_dim();
    const bool stochastic = temperature > 0.0f;
    auto s = static_cast<cudaStream_t>(stream);

    const bool split_kv = accepted > k_max_decode_m || rt_.weights_->embed_on_host;
    if (split_kv && accepted > 0) {
        run_kv_pairs_slot(0, kv_tokens, kv_hc_rows, kv_pos0, stream);
    }
    const std::span<const int32_t> staged_kv = split_kv ? std::span<const int32_t>{} : kv_tokens;
    const int staged_acc = static_cast<int>(staged_kv.size());
    stage_step_inputs(anchor_token, staged_kv, staged_acc > 0 ? kv_pos0 : chain_pos0, chain_pos0,
                      steps, temperature, seed, stream);
    auto emit_body = [&] {
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        if (staged_acc > 0) {
            emit_kv_only_slot(c, 0, staged_acc, dev_step_stage_->kv_toks, {},
                              {kv_hc_rows, staged_acc, hd}, 0, 0, dev_step_stage_->kv_pos);
        }
        emit_chain(c, 0, 1, first_hc_in, draft_vocab, stochastic);
    };
    const bool stable_taps = (taps_key == nullptr || taps_key == rt_.state_->dev_hc_mid);
    if (!rt_.weights_->embed_on_host && graphs_enabled_ && !split_kv && stable_taps) {
        MtpGraphKey key{mode, staged_acc, 1, draft_vocab, taps_key, 1, stochastic, 0, 0};
        key.anchor_taps_ptr = first_hc_in.data;
        model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, emit_body);
    } else if (!rt_.weights_->embed_on_host) {
        emit_body();
    } else {
        stage_single_host_embed(anchor_token, stream);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_step(c, 1, 0, nullptr, dev_embed_stage_, first_hc_in, dev_step_stage_->step_pos,
                  nullptr, nullptr, draft_vocab, stochastic);
    }

    CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    float* const h_conf = conf_vals_host(host_tok_stage_);
    const bool want_conf = (out_conf != nullptr) && (stochastic || (tau_ > 0.0f && max_steps_ > 1));
    if (want_conf) {
        const std::size_t conf_bytes =
            stochastic ? sizeof(float) : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(h_conf, conf_vals_dev(dev_step_stage_), conf_bytes,
                                   cudaMemcpyDeviceToHost, s));
    }
    cuda::sync_download(s);
    if (out_conf != nullptr) {
        *out_conf = want_conf ? (stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k))
                              : 1.0f;
    }
    last_d1_tok_ = *host_step_tok_;
    return last_d1_tok_;
}

int32_t MtpDrafter::propose_d1(int32_t anchor_token, int token_pos, float temperature,
                               uint64_t seed, float* out_conf, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{anchor_token};
    observe_tokens(anchor_arr);
    const int abs_pos0 = token_pos - 1;
    SEPPIA_CHECK(abs_pos0 >= 0 && slot0_pending_hc_pos() == abs_pos0 &&
                     slot0_window().contains(abs_pos0),
                 "qwen4::mtp::propose_d1: invalid pending state");
    const int steps = std::min(max_steps_, slot0_window().remaining_from(abs_pos0));
    return run_d1_step(anchor_token, {}, abs_pos0, abs_pos0, steps, {slot0_pending_hc(), 1, hc_dim()},
                       nullptr, MtpGraphMode::propose_d1, nullptr, temperature, seed, out_conf,
                       stream);
}

int32_t MtpDrafter::advance_d1(std::span<const int32_t> verified_tokens,
                               const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                               float temperature, uint64_t seed, float* out_conf, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen4::mtp::advance_d1: missing verified tokens or taps");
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
    const int steps = std::min(max_steps_, slot0_window().remaining_from(chain_pos0));
    const int hd = hc_dim();
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const nn::Tensor<const __nv_bfloat16> anchor_hc{
        hc_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hd), 1, hd};
    return run_d1_step(verified_tokens[static_cast<std::size_t>(accepted)],
                       verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                       commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, anchor_hc,
                       hc_rows, MtpGraphMode::advance_d1, hc_rows, temperature, seed, out_conf,
                       stream);
}

draft::Proposal MtpDrafter::continue_after_d1(int abs_pos0, bool stochastic, float initial_conf,
                                              Stream stream) {
    const int rem = slot0_window().remaining_from(abs_pos0);
    if (rem <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);
    const int steps = std::min(max_steps_, rem);
    if (steps <= 0) return make_greedy_proposal(dev_draft_tokens_, 0);

    const int draft_vocab = active_draft_vocab();
    int produced = 1;
    if (steps > 1) {
        const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * rt_.model_.hidden;
        const nn::Tensor<const __nv_bfloat16> cur_hc{dev_hc_cur_, 1, hc_dim};
        auto s = static_cast<cudaStream_t>(stream);
        if (!rt_.weights_->embed_on_host && graphs_enabled_) {
            if (tau_ > 0.0f) {
                produced = run_adaptive_tail(steps, draft_vocab, stochastic, initial_conf, true,
                                             stream);
            } else {
                const MtpGraphKey key{MtpGraphMode::tail_after_d1, 0, steps, draft_vocab, nullptr,
                                      1, stochastic};
                model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, [&] {
                    nn::Ctx c =
                        nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
                    emit_chain(c, 1, steps, cur_hc, draft_vocab, stochastic);
                });
                produced = steps;
            }
        } else if (!rt_.weights_->embed_on_host) {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_chain(c, 1, steps, cur_hc, draft_vocab, stochastic);
            produced = steps;
        } else {
            int32_t cur_tok = last_d1_tok_;
            float cum_prob = initial_conf;
            float* const h_conf = conf_vals_host(host_tok_stage_);
            const float* const d_conf = conf_vals_dev(dev_step_stage_);
            const std::size_t conf_bytes =
                stochastic ? sizeof(float)
                           : (static_cast<std::size_t>(k_conf_top_k) * sizeof(float));
            for (int j = 1; j < steps; ++j) {
                if (tau_ > 0.0f && cum_prob < tau_) break;
                stage_single_host_embed(cur_tok, stream);
                const int64_t* pos_ptr =
                    dev_step_stage_->step_pos + static_cast<std::size_t>(j) * 2;
                nn::Ctx c =
                    nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
                emit_step(c, 1, j, nullptr, dev_embed_stage_, cur_hc, pos_ptr, nullptr, nullptr,
                          draft_vocab, stochastic);
                ++produced;
                if (j + 1 < steps) {
                    CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    if (tau_ > 0.0f) {
                        CUDA_CHECK(
                            cudaMemcpyAsync(h_conf, d_conf, conf_bytes, cudaMemcpyDeviceToHost, s));
                    }
                    cuda::sync_download(s);
                    if (tau_ > 0.0f) {
                        cum_prob *= stochastic ? h_conf[0] : topk_peak_prob(h_conf, k_conf_top_k);
                    }
                    cur_tok = *host_step_tok_;
                }
            }
        }
    }

    return make_proposal(produced, stochastic, draft_vocab);
}

void MtpDrafter::commit_pending_kv(int32_t token, int abs_pos, Stream stream) {
    if (abs_pos < 0 || slot0_pending_hc_pos() != abs_pos || !slot0_window().contains(abs_pos)) {
        return;
    }
    const std::array<int32_t, 1> arr{token};
    commit_verified_kv_slot(0, arr, reinterpret_cast<const uint16_t*>(slot0_pending_hc()), abs_pos,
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
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (slot_id == 0 && !rt_.weights_->embed_on_host && graphs_enabled_ && n <= k_max_decode_m &&
        (hc_rows == rt_.state_->dev_hc_mid || hc_rows == slot0_pending_hc())) {
        const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * rt_.model_.hidden;
        auto s = static_cast<cudaStream_t>(stream);
        stage_step_inputs(0, clipped, abs_pos0, abs_pos0, 0, 0.0f, 0ULL, stream);
        const MtpGraphKey key{MtpGraphMode::commit_kv, n, 0, 0, hc_rows, 1, false};
        model::replay_or_emit(draft_graphs_, key, s, perf::state().spec_graph,
                              "mtp_graph_fallback", k_mtp_graph_fallback_reason, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_kv_only_slot(c, 0, n, dev_step_stage_->kv_toks, {}, {hc_rows, n, hc_dim}, 0, 0,
                              dev_step_stage_->kv_pos);
        });
        return;
    }
    run_kv_pairs_slot(slot_id, clipped, hc_rows, abs_pos0, stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                    int abs_pos0, Stream stream) {
    commit_verified_kv_slot(0, tokens, taps_bf16_dev, abs_pos0, stream);
}


}  // namespace seppia::models::qwen4
