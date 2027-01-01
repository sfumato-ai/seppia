#include "models/qwen4/mtp.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/qwen4/kernels.h"
#include "nn/attn.h"
#include "nn/embedding.h"
#include "nn/linear.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace seppia::models::qwen4 {

void MtpBackend::stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks,
                                  nn::TapScalar* dst_dev) {
    if (c.is_measuring() || toks.empty()) return;
    const int hidden = rt_.model_.hidden;
    const int vocab = rt_.weights_->embed.rows;
    nn::Embedding emb{};
    emb.table = rt_.weights_->embed;
    emb.paths = &rt_.paths();
    std::array<int32_t, nn::k_max_active_slots> safe_toks{};
    for (std::size_t off = 0; off < toks.size(); off += safe_toks.size()) {
        const std::size_t count = std::min(safe_toks.size(), toks.size() - off);
        for (std::size_t i = 0; i < count; ++i) {
            const int32_t sanitized = spec::sanitize_token_id(toks[off + i], image_token_id());
            safe_toks[i] = (sanitized >= 0 && sanitized < vocab) ? sanitized : 0;
        }
        emb.forward_host(c, std::span<const int32_t>(safe_toks.data(), count),
                         nn::Tensor<Bf16>{dst_dev + off * static_cast<std::size_t>(hidden),
                                          static_cast<int>(count), hidden});
    }
}

void MtpBackend::stage_solo_sampling(float temperature, uint64_t seed, uint64_t rng_counter, int,
                                     int32_t top_k, float top_p, Stream stream) {
    wait_sample_stage();
    host_solo_sampling_->top_k = top_k;
    host_solo_sampling_->temperature = temperature;
    host_solo_sampling_->top_p = top_p;
    host_solo_sampling_->seed = seed;
    host_solo_sampling_->rng_counter = rng_counter;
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
    const seppia::kernels::head::Workspace hws{rt_.state_->head_scratch,
                                               rt_.state_->head_scratch_bytes,
                                               rt_.state_->head_counters,
                                               rt_.state_->head_counter_bytes};
    spec::emit_mtp_head(
        c, spec::MtpHeadArgs{
               .rows = rows,
               .hidden = rt_.model_.hidden,
               .step_idx = step_idx,
               .draft_vocab = draft_vocab,
               .max_sparse_k = k_mtp_sparse_k,
               .stochastic = stochastic,
               .batched = batched,
               .allow_pruned_argmax = false,
               .allow_pruned_topk = false,
               .final_h = final_h,
               .lm_head = rt_.weights_->lm_head,
               .facts = &rt_.cfg_.facts,
               .paths = &rt_.cfg_.profile.precision.paths,
               .argmax_ws = &hws,
               .solo_tokens_dev = dev_draft_tokens_,
               .solo_sparse_ids_dev = dev_sparse_ids_,
               .solo_sparse_probs_dev = dev_sparse_probs_,
               .solo_temp_dev = &dev_solo_sampling_->temperature,
               .solo_top_k_dev = &dev_solo_sampling_->top_k,
               .solo_top_p_dev = &dev_solo_sampling_->top_p,
               .solo_seed_dev = &dev_solo_sampling_->seed,
               .solo_rng_counter_dev = &dev_solo_sampling_->rng_counter,
               .drafter = drafter_,
           });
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
                : nn::any_dp4a_weight(rows, {&lw.qsa.q, &lw.qsa.k, &lw.qsa.v});
        bool x_q8 = false;
        auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, inj_attn.data, false, want_qkv_q8,
                                nullptr, 0, -1, x_q8);

        auto o_out = c.alloc<__nv_bfloat16>(rows, hidden);
        if (!c.is_measuring()) {
            SEPPIA_CHECK(pool_ != nullptr && pool_->initialized(),
                         "qwen4::mtp::emit_step: slot pool not initialized");
        }
        static constexpr seppia::kernels::SlotInput k_measure_slot{};
        const nn::GqaLayerWeights gqa_w{
            .qkv = lw.qsa.qkv,
            .q = lw.qsa.q,
            .k = lw.qsa.k,
            .v = lw.qsa.v,
            .o = lw.qsa.o,
            .q_norm = lw.qsa.q_norm,
            .k_norm = lw.qsa.k_norm,
        };
        nn::GqaKvTarget kv_target{};
        kv_target.format = kv_fmt_;
        kv_target.max_ctx_tokens = max_ctx_tokens_;
        if (pool_ != nullptr && pool_->initialized()) {
            if (batched) {
                kv_target.k_cache = pool_->kv_k_slab();
                kv_target.v_cache = pool_->kv_v_slab();
                kv_target.aux_cache = pool_->kv_aux_slab();
                kv_target.k_page_stride_bytes = pool_->k_page_stride_bytes();
                kv_target.v_page_stride_bytes = pool_->v_page_stride_bytes();
                kv_target.aux_page_stride_bytes = pool_->aux_page_stride_bytes();
            } else {
                const spec::MtpSlotView& s0 = pool_->slot(0);
                kv_target.k_cache = s0.kv_k;
                kv_target.v_cache = s0.kv_v;
                kv_target.aux_cache = s0.kv_aux;
            }
        }
        nn::run_gqa_layer(
            c, gqa_w,
            nn::GqaLayerArgs{
                .facts = &rt_.cfg_.facts,
                .paths = &rt_.cfg_.profile.precision.paths,
                .shape = shape,
                .rms_norm_eps = rt_.model_.rms_norm_eps,
                .gate_layout = nn::GqaGateLayout::interleaved_q,
                .rope =
                    {
                        .theta = rt_.model_.rope_theta,
                        .rotary_dim = rotary_dim,
                        .slot_rope_deltas_dev = batched ? batch_rope_off_dev : nullptr,
                    },
                .kv = kv_target,
                .x_norm = x,
                .h = {nullptr, rows, hidden},
                .o_out = o_out,
                .phase = nn::GqaPhase::decode,
                .q8_in = x_q8 ? nn::Q8Input::ready : nn::Q8Input::prepare,
                .pos_dev = batched ? nullptr : solo_pos_dev,
                .rope_pos_dev = (!batched && solo_pos_dev != nullptr) ? (solo_pos_dev + 1) : nullptr,
                .block_table = (batched && pool_ != nullptr) ? pool_->block_tables_dev() : nullptr,
                .max_pages = (batched && pool_ != nullptr) ? pool_->max_pages_per_slot() : 0,
                .slots_dev = batched ? (batch_slots_dev != nullptr ? batch_slots_dev : &k_measure_slot)
                                     : nullptr,
                .bucket_slots = batched ? rows : 0,
            });

        if (!c.is_measuring()) {
            const auto q8 = nn::q8_scratch_if(c, hc_down_is_dp4a(lw.hc_mlp, rows));
            hc_mlp_q8 = kernels::hc_post_combine(
                hc_state.data, nullptr, o_out.as<const __nv_bfloat16>(), nullptr, nullptr,
                inj_attn.data, lw.hc_mlp.norm, hc_norm.data, rows, hidden, hc_count,
                rt_.model_.rms_norm_eps, c.stream, q8.qs, q8.ds);
        }
    }

    bool next_hc_q8 = false;
    {
        auto msc = c.scope();
        auto inj_mlp = c.alloc<float>(rows, hc_count);
        const bool want_mlp_q8 =
            nn::any_dp4a_weight(rows, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
            seppia::kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, rows,
                                                     nn::moe_shape(rt_.model_));
        bool x_mlp_q8 = false;
        auto x_mlp = rt_.run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj_mlp.data, hc_mlp_q8,
                                    want_mlp_q8, nullptr, 0, -1, x_mlp_q8);
        rt_.run_moe_and_combine(c, lw, x_mlp, x_mlp_q8, hc_state, inj_mlp.data,
                                weights_->hc_head.norm, hc_norm,
                                hc_down_is_dp4a(weights_->hc_head, rows), next_hc_q8, false);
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
