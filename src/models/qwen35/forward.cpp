#include "models/qwen35/internal.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/footprint.h"
#include "nn/attn.h"
#include "nn/dispatch.h"
#include "nn/embedding.h"
#include "nn/gdn.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "weights/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::models::qwen35 {
namespace {

void splice_vision_embeds_runs(const uint16_t* vision_embeds_dev,
                               std::span<const int32_t> vision_dst_rows, void* h_dev, int hidden,
                               Stream stream) {
    if (vision_embeds_dev == nullptr || vision_dst_rows.empty()) return;
    const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    auto* dst_base = static_cast<std::byte*>(h_dev);
    std::size_t i = 0;
    while (i < vision_dst_rows.size()) {
        const int32_t dst_start = vision_dst_rows[i];
        std::size_t run = 1;
        while (i + run < vision_dst_rows.size() &&
               vision_dst_rows[i + run] == dst_start + static_cast<int32_t>(run)) {
            ++run;
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(dst_start) * row_b,
                                   vision_embeds_dev + i * static_cast<std::size_t>(hidden),
                                   run * row_b, cudaMemcpyDeviceToDevice, stream));
        i += run;
    }
}

bool layer_wants_input_q8(const LayerWeights& lw, int tokens) noexcept {
    if (lw.full_attn) {
        return nn::any_dp4a_weight(tokens, {&lw.attn.qkv, &lw.attn.q, &lw.attn.k, &lw.attn.v});
    }
    return nn::any_dp4a_weight(
        tokens, {&lw.gdn.qkv_z, &lw.gdn.qkv, &lw.gdn.z, &lw.gdn.ba, &lw.gdn.b, &lw.gdn.a});
}

std::pair<const void*, std::size_t> next_layer_dense_prefetch(const Weights& weights,
                                                              const MoeWeights& mw) noexcept {
    const std::size_t n_layers = weights.layers.size();
    for (std::size_t i = 0; i < n_layers; ++i) {
        if (&weights.layers[i].moe != &mw) continue;
        const weights::Dense* target = nullptr;
        if (i + 1 < n_layers) {
            const LayerWeights& next = weights.layers[i + 1];
            if (next.full_attn) {
                target = next.attn.has_fused_qkv() ? &next.attn.qkv : &next.attn.q;
            } else {
                target = (next.gdn.qkv_z.data != nullptr) ? &next.gdn.qkv_z : &next.gdn.qkv;
            }
        } else {
            target = &weights.lm_head;
        }
        if (target != nullptr) {
            const std::size_t bytes = nn::dense_l2_warm_bytes(*target);
            if (bytes > 0) return {target->data, bytes};
        }
        break;
    }
    return {nullptr, 0};
}

}  // namespace

void Model::run_dense_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const weights::Dense& w,
                           nn::Tensor<__nv_bfloat16> out, bool x_q8_ready, int q8_slot,
                           bool prefer_a16_decode) const {
    nn::run_dense_proj(c, x, w, out, cfg_.facts, cfg_.profile.precision.paths, x_q8_ready, q8_slot,
                       prefer_a16_decode);
}

void Model::run_linear_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                             nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                             nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                             const BatchStepSlots* bs, bool is_solo_deferred,
                             const kernels::TreeSpec* solo_tree_spec, bool x_q8_ready,
                             bool& post_q8_ready,
                             std::span<const PrefillSlotSlice> pf_slices) const {
    const auto gi = static_cast<std::size_t>(gdn_idx);
    const int tokens = x_norm.rows;
    const auto shape = make_gdn_shape(
        model_, static_cast<std::size_t>(num_gdn_), cfg_.facts.l2_bytes, lw.gdn.head_map,
        bs != nullptr ? bs->bucket_slots : 1, cfg_.profile.precision.paths.l2_persist_state);
    const bool want_post_q8 =
        !is_prefill && nn::any_dp4a_weight(
                           tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    nn::run_gdn_layer(
        c, lw.gdn,
        nn::GdnLayerArgs{
            .facts = &cfg_.facts,
            .paths = &cfg_.profile.precision.paths,
            .shape = shape,
            .rms_norm_eps = model_.rms_norm_eps,
            .conv_elems = model_.gdn_conv_layer_elems(),
            .x_norm = x_norm,
            .h = h,
            .post_norm_w = lw.post_norm,
            .post_norm_out = post_norm_out,
            .mode = is_prefill ? nn::GdnMode::prefill
                               : (is_solo_deferred ? nn::GdnMode::solo_deferred
                                                   : nn::GdnMode::decode),
            .q8_in = x_q8_ready ? nn::Q8Input::ready : nn::Q8Input::prepare,
            .want_post_q8 = want_post_q8,
            .post_q8_ready_out = &post_q8_ready,
            .slots_dev = bs != nullptr ? bs->slots_dev : nullptr,
            .bucket_slots = bs != nullptr ? bs->bucket_slots : 0,
            .slot_trees_dev = bs != nullptr ? bs->slot_trees_dev : nullptr,
            .solo_tree_spec = solo_tree_spec,
            .pf_slices = pf_slices,
            .conv_state = {gdn_conv_[0][gi], gdn_conv_[1][gi]},
            .rec_state = gdn_rec_[gi],
            .conv_slot_stride_elems = gdn_conv_slot_stride_elems_,
            .rec_slot_stride_elems = gdn_rec_slot_stride_elems_,
            .qkv_conv_stash = {reinterpret_cast<Bf16*>(gdn_qkv_conv_stash_[0][gi]),
                               reinterpret_cast<Bf16*>(gdn_qkv_conv_stash_[1][gi])},
            .conv_in_stash = {reinterpret_cast<Bf16*>(gdn_conv_in_stash_[0][gi]),
                              reinterpret_cast<Bf16*>(gdn_conv_in_stash_[1][gi])},
            .a_stash = {reinterpret_cast<Bf16*>(gdn_a_stash_[0][gi]),
                        reinterpret_cast<Bf16*>(gdn_a_stash_[1][gi])},
            .b_stash = {reinterpret_cast<Bf16*>(gdn_b_stash_[0][gi]),
                        reinterpret_cast<Bf16*>(gdn_b_stash_[1][gi])},
            .cur_bank_host = pending_gdn_.cur_bank() & 1,
            .cur_bank_dev = dev_step_in_ != nullptr ? &dev_step_in_->cur_gdn_bank : nullptr,
            .prev_slot_offsets = dev_step_in_ != nullptr ? dev_step_in_->prev_slot_offsets : nullptr,
            .prev_slot_accepted =
                dev_step_in_ != nullptr ? dev_step_in_->prev_slot_accepted : nullptr,
            .prev_slot_commits = dev_step_in_ != nullptr ? dev_step_in_->prev_slot_commits : nullptr,
            .prev_tree_commit = dev_step_in_ != nullptr ? &dev_step_in_->prev_tree_commit : nullptr,
            .head_counters_dev = dev_gdn_head_counters_,
        });
}

void Model::run_full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                                nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                                nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                                int64_t pos0, const int64_t* pos_dev, int kv_len,
                                const int32_t* block_table, const BatchStepSlots* bs,
                                const kernels::TreeSpec* solo_tree_spec,
                                const int32_t* mrope_thw_dev, bool x_q8_ready, bool& post_q8_ready,
                                std::span<const PrefillSlotSlice> pf_slices) const {
    const auto fi = static_cast<std::size_t>(full_idx);
    const int tokens = x_norm.rows;
    const bool want_post_q8 =
        !is_prefill && nn::any_dp4a_weight(
                           tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    nn::run_gqa_layer(
        c, lw.attn,
        nn::GqaLayerArgs{
            .facts = &cfg_.facts,
            .paths = &cfg_.profile.precision.paths,
            .shape = {model_.q_heads, model_.kv_heads, model_.head_dim},
            .rms_norm_eps = model_.rms_norm_eps,
            .gate_layout = nn::GqaGateLayout::interleaved_q,
            .rope =
                {
                    .theta = model_.rope_theta,
                    .rotary_dim = model_.effective_rotary_dim(),
                    .qk_scale_factor = 1.0f,
                    .kind = RopeKind::neox,
                    .apply_rope = true,
                    .mrope_thw_dev = mrope_thw_dev,
                    .slot_rope_deltas_host = rope_pos_delta_,
                    .slot_rope_deltas_dev = bs != nullptr ? bs->slot_rope_deltas_dev : nullptr,
                },
            .kv =
                {
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .k_sink = kv_.k_sink_ptrs[fi],
                    .v_sink = kv_.v_sink_ptrs[fi],
                    .k_win = kv_.k_win_ptrs[fi],
                    .v_win = kv_.v_win_ptrs[fi],
                    .seal_kv_stash = seal_kv_stash_[fi],
                    .format = kv_.format,
                    .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
                    .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
                    .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
                    .sink_slot_stride_bytes = static_cast<int64_t>(kv_.sink_slot_stride_bytes),
                    .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
                    .max_ctx_tokens = kv_.max_ctx,
                },
            .x_norm = x_norm,
            .h = h,
            .post_norm_w = lw.post_norm,
            .post_norm_out = post_norm_out,
            .phase = is_prefill ? nn::GqaPhase::prefill : nn::GqaPhase::decode,
            .q8_in = x_q8_ready ? nn::Q8Input::ready : nn::Q8Input::prepare,
            .allow_direct_kv_store = !is_prefill,
            .want_post_q8 = want_post_q8,
            .pos0 = pos0,
            .pos_dev = pos_dev,
            .rope_pos_dev = pos_dev != nullptr ? (pos_dev + 1) : nullptr,
            .kv_len = kv_len,
            .slot_id = 0,
            .block_table = (bs != nullptr || block_table == nullptr) ? dev_block_tables_ : block_table,
            .max_pages = slots_.max_pages_per_slot,
            .slots_dev = bs != nullptr ? bs->slots_dev : nullptr,
            .bucket_slots = bs != nullptr ? bs->bucket_slots : 0,
            .slot_trees_dev = bs != nullptr ? bs->slot_trees_dev : nullptr,
            .solo_tree_spec = solo_tree_spec,
            .pf_slices = pf_slices,
            .post_q8_ready_out = &post_q8_ready,
        });
}

void Model::run_moe_block(nn::Ctx& c, const MoeWeights& mw, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> h, const float* next_norm_w,
                          nn::Tensor<__nv_bfloat16> next_norm_out, bool is_prefill,
                          const int32_t* active_rows_dev, bool want_next_q8, bool& next_q8_ready,
                          const float* cvec_dir) const {
    const bool use_spill = (weights_->spill_moe != nullptr && mw.spill_index >= 0);
    const auto [next_ptr, next_bytes] =
        use_spill ? next_layer_dense_prefetch(*weights_, mw) : std::pair<const void*, std::size_t>{nullptr, 0};
    nn::run_moe_layer(
        c, mw,
        nn::MoeLayerArgs{
            .facts = &cfg_.facts,
            .paths = &cfg_.profile.precision.paths,
            .shape = nn::moe_shape(model_),
            .shared_inter =
                model_.shared_inter_size > 0 ? model_.shared_inter_size : k_shared_inter,
            .rms_norm_eps = model_.rms_norm_eps,
            .router_score = RouterScore::softmax,
            .x = x,
            .h = h,
            .next_norm_w = next_norm_w,
            .next_norm_out = next_norm_out,
            .cvec_dir = cvec_dir,
            .is_prefill = is_prefill,
            .active_rows_dev = active_rows_dev,
            .want_next_q8 = want_next_q8,
            .next_q8_ready_out = &next_q8_ready,
            .router_ws = {router_scratch_, router_scratch_bytes_, router_counters_,
                          router_counter_bytes_},
            .moe_ws = {moe_scratch_, moe_scratch_bytes_, moe_counters_, moe_counter_bytes_},
            .moe_cache = &weights_->moe_cache,
            .spill_moe = weights_->spill_moe.get(),
            .active_spill_prefill = active_spill_prefill_,
            .next_prefetch_ptr = next_ptr,
            .next_prefetch_bytes = next_bytes,
            .aux_stream = aux_stream_ ? aux_stream_.get() : nullptr,
            .fork_event = &fork_event_,
            .join_event = &join_event_,
        });
}

void Model::forward_step(nn::Ctx& c, const nn::StepKey& key, const BatchStepSlots* bs) {
    auto sc = c.scope();
    const int tokens = static_cast<int>(key.bucket_rows);
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    const auto mode = static_cast<nn::StepKind>(key.step_kind);
    const auto head_kind = static_cast<nn::StepHeadKind>(key.head_kind);
    const bool prefill_last = has_step_flag(key, k_step_flag_prefill_last);
    const bool is_solo_deferred =
        (mode == nn::StepKind::solo_verify_only || mode == nn::StepKind::solo_drafter_mega);
    const bool is_solo_mega = (mode == nn::StepKind::solo_drafter_mega);
    const bool use_solo_tree =
        (is_solo_mega || (is_solo_deferred && has_step_flag(key, k_step_flag_solo_tree))) &&
        tokens <= k_qwen35_max_tree_nodes;
    const kernels::TreeSpec* const solo_tree_spec = use_solo_tree ? dev_tree_spec_ : nullptr;

    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(tokens, hidden);

    if (!c.is_measuring()) {
        if (bs != nullptr && !weights_->embed_on_host) {
            const bool tree_mode =
                has_step_flag(key, k_step_flag_batch_tree) && bs->slot_trees_dev != nullptr;
            models::BatchStepPlan patch_plan{};
            patch_plan.exec_rows = tokens;
            patch_plan.capture_slots = bs->bucket_slots;
            patch_plan.use_batch_tree = tree_mode;
            patch_plan.use_device_trees = tree_mode;
            patch_plan.use_device_drafts = !tree_mode;
            const models::BatchStepStage patch_stage{
                .sampler = &sampler_,
                .stream = c.stream,
                .dev_tokens = dev_step_in_->tokens,
                .dev_trees = dev_batch_trees_,
                .dev_src_tokens_ptr = &dev_step_in_->dev_draft_tokens,
                .dev_src_stride = &dev_step_in_->dev_draft_stride,
                .dev_src_trees_ptr = &dev_step_in_->dev_draft_slot_trees,
                .dev_src_slot_idx = dev_step_in_->draft_src_idx,
            };
            models::emit_batch_step_patch(patch_plan, patch_stage);
        }
        if (weights_->embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(
                h.data, dev_embed_stage_,
                static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
        } else {
            const int32_t* const tok_dev =
                (solo_tree_spec != nullptr) ? solo_tree_spec->tokens : dev_step_in_->tokens;
            const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
            emb.forward(c, tok_dev, tokens, h);
        }
        if (bs != nullptr) {
            kernels::norm::zero_inactive_rows_bf16(h.data, bs->slots_dev, bs->bucket_slots, tokens,
                                                   hidden, c.stream);
        }
    }

    bool x_q8_ready = false;
    if (!c.is_measuring()) {
        const auto q8 = nn::q8_scratch_if(c, layer_wants_input_q8(weights_->layers[0], tokens));
        x_q8_ready = kernels::norm::grouped_rms_norm_bf16(
            h.data, weights_->layers[0].input_norm, x_norm.data, tokens, 1, hidden,
            model_.rms_norm_eps, c.stream, q8.qs, q8.ds);
    }

    const int32_t* active_rows_dev =
        (mode == nn::StepKind::batch_verify && bs != nullptr && dev_step_in_ != nullptr)
            ? &dev_step_in_->active_rows
            : nullptr;
    const int bg_proj_after_layer =
        (!c.is_measuring() && has_step_flag(key, k_step_flag_draft_ctx_proj) && num_taps_ > 0 &&
         dev_taps_ != nullptr && can_overlap_draft_ctx_proj(tokens))
            ? (drafter_->caps().last_tap_layer + 1)
            : -1;
    std::optional<cuda::StreamFork> draft_fork;

    const int64_t* const step_pos_dev = dev_step_in_ != nullptr ? dev_step_in_->pos : nullptr;
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];

        bool post_q8_ready = false;
        if (lw.full_attn) {
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf,
                                false, 0, step_pos_dev, 0, dev_block_tables_, bs, solo_tree_spec,
                                nullptr, x_q8_ready, post_q8_ready);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, false,
                             bs, is_solo_deferred, solo_tree_spec, x_q8_ready, post_q8_ready);
        }

        const bool has_next = (il + 1 < model_.num_layers);
        const float* next_norm_w =
            has_next ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                     : weights_->final_norm;
        const bool want_next_q8 =
            has_next &&
            layer_wants_input_q8(weights_->layers[static_cast<std::size_t>(il + 1)], tokens);
        const weights::edit::Visit mlp_edit =
            has_step_flag(key, k_step_flag_cvec_steer) ? edit_plan_.mlp_at(il) : weights::edit::Visit{};
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, false, active_rows_dev,
                      want_next_q8, x_q8_ready, cvec_dir);

        if (!c.is_measuring() && num_taps_ > 0 && dev_taps_ != nullptr &&
            tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            const std::size_t dst_stride = static_cast<std::size_t>(num_taps_) * row_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(dev_taps_) +
                    static_cast<std::size_t>(slot) * row_bytes,
                dst_stride, h.data, row_bytes, row_bytes, static_cast<std::size_t>(tokens),
                cudaMemcpyDeviceToDevice, c.stream));
        }
        if (il == bg_proj_after_layer) {
            draft_fork.emplace(c.stream, draft_bg_stream_.get(), draft_fork_event_,
                               draft_join_event_);
            drafter_->emit_graph_context_proj(dev_taps_, tokens, draft_fork->stream());
            draft_fork->mark_done();
        }
    }

    if (!c.is_measuring() && bs == nullptr) {
        models::commit_gqa_solo(gqa_commit_target(), 0, dev_step_in_ ? dev_step_in_->pos : nullptr,
                              tokens, false, true, nullptr, dev_block_tables_,
                              slots_.max_pages_per_slot, c.stream);
    }

    if (!c.is_measuring() && dev_final_h_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            dev_final_h_, h.data, static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, c.stream));
    }

    const int want_k = (head_kind == nn::StepHeadKind::pruned_topk) ? k_graph_top_k : 1;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    if (!prefill_last && (head_kind == nn::StepHeadKind::pruned_argmax ||
                          head_kind == nn::StepHeadKind::pruned_topk)) {
        head_path = nn::pick_head_path(nn::HeadSampleQuery{
            .m = tokens,
            .top_k = want_k,
            .pruned_max_m = std::max(tokens, kernels::head::pruned::k_max_batch_rows),
            .pruned_max_k = k_graph_top_k,
            .has_pruned = pruned_head_.ready ||
                          (c.is_measuring() && pruned_unembed_reserve_bytes() > 0),
            .has_s8tc_q6k =
                kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, tokens, want_k),
        });
    }

    const bool is_batch_verify = (mode == nn::StepKind::batch_verify && !prefill_last);
    nn::BatchRequest eff_req{};
    if (is_batch_verify) {
        eff_req.bucket_slots = static_cast<int>(key.bucket_slots);
        eff_req.verify_bucket_rows = tokens;
        eff_req.active_slots = static_cast<int>(key.bucket_slots);
        eff_req.total_rows = tokens;
    }

    const models::LmHeadEmitArgs head_args{
        .path = head_path,
        .prefill_last = prefill_last,
        .top_k = want_k,
        .active_rows_dev = dev_step_in_ != nullptr ? &dev_step_in_->active_rows : nullptr,
        .slots_dev = bs != nullptr ? bs->slots_dev : nullptr,
        .capture_slots = bs != nullptr ? bs->bucket_slots : 0,
        .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
        .active_k_dev = (solo_tree_spec != nullptr && want_k > 1 && dev_step_in_ != nullptr)
                            ? &dev_step_in_->solo_args.top_k
                            : nullptr,
        .round_bf16_out = false,
        .logits_dev = dev_batch_logits_,
        .solo_ids_out =
            (want_k == 1) ? (dev_step_out_ != nullptr ? dev_step_out_->argmax_tokens : nullptr)
                          : dev_topk_ids_,
        .solo_vals_out = dev_topk_vals_,
        .sampler = is_batch_verify ? &sampler_ : nullptr,
        .batch_req = is_batch_verify ? &eff_req : nullptr,
        .batch_slot_trees_dev = (is_batch_verify && bs != nullptr) ? bs->slot_trees_dev : nullptr,
        .apply_logit_modifiers = true,
    };
    models::emit_lm_head(c, lm_head_, x_norm, head_args);

    if (!c.is_measuring() && is_batch_verify && bs != nullptr && num_full_ > 0) {
        const kernels::SlotTreeCommit* const commits_dev =
            (bs->slot_trees_dev != nullptr) ? sampler_.slot_tree_commits_dev() : nullptr;
        static_assert(nn::k_max_spec_verify_rows <= kv::k_seal_max_commit_rows);
        models::commit_gqa_batch(gqa_commit_target(), bs->slots_dev,
                               sampler_.slot_accepted_tokens_dev(), commits_dev, bs->bucket_slots,
                               commits_dev != nullptr, dev_block_tables_,
                               slots_.max_pages_per_slot, c.stream);
    }

    if (!c.is_measuring() && is_solo_mega && solo_tree_spec != nullptr) {
        auto* out_dev = dev_step_out_;
        if (head_kind == nn::StepHeadKind::pruned_argmax) {
            kernels::head::verify_accept_tree_greedy(
                out_dev->argmax_tokens, solo_tree_spec, &out_dev->solo_out.accept,
                &out_dev->tree_commit, out_dev->solo_out.emitted, c.stream);
        } else {
            kernels::control::verify_accept_tree_topk_dev(
                dev_topk_ids_, dev_topk_vals_, k_graph_top_k, solo_tree_spec,
                &dev_step_in_->solo_args, &out_dev->solo_out.accept, &out_dev->tree_commit,
                out_dev->solo_out.emitted, c.stream);
        }
        if (draft_fork) {
            draft_fork->join();
            draft_fork.reset();
        }
        if (num_taps_ > 0 && dev_taps_ != nullptr) {
            kernels::control::compact_rows_u16(dev_taps_, num_taps_ * hidden, &out_dev->tree_commit,
                                               c.stream);
        }
        if (num_full_ > 0 && !kv::is_sealed(kv_.format)) {
            models::commit_gqa_solo(gqa_commit_target(), 0, &dev_step_in_->solo_args.commit_pos0, 0,
                                  true, false, &out_dev->tree_commit, dev_block_tables_,
                                  slots_.max_pages_per_slot, c.stream);
        }
    }

    if (draft_fork) {
        draft_fork->join();
        draft_fork.reset();
    }
}

void Model::run_prefill_chunk(std::span<const int32_t> tokens,
                              std::span<const PrefillSlotSlice> slices,
                              const uint16_t* vision_embeds_dev,
                              std::span<const int32_t> vision_dst_rows,
                              const int32_t* mrope_thw_dev, bool wants_logits, bool record_taps,
                              spec::Drafter* active_drafter) {
    const int n_tok = static_cast<int>(tokens.size());
    if (n_tok <= 0) return;

    int max_kv_len = n_tok;
    for (const PrefillSlotSlice& sl : slices) {
        max_kv_len = std::max(max_kv_len, sl.start_pos + sl.tokens);
    }
    ensure_prefill_scratch(n_tok, max_kv_len);

    Stream stream = stream_.get();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);

    nn::Ctx c = nn::Ctx::over(prefill_scratch_.data(), prefill_scratch_.capacity_bytes(), stream,
                              {}, {q8_workspace_.data(), q8_workspace_.bytes()});
    auto tok_dev = c.alloc<int32_t>(1, n_tok);
    auto h = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto prefill_taps = (record_taps && num_taps_ > 0) ? c.alloc<uint16_t>(n_tok, num_taps_ * hidden)
                                                       : nn::Tensor<uint16_t>{};

    if (weights_->embed_on_host) {
        prefill_embed_stage_.upload_bf16_rows(
            weights_->embed, model_.vocab_size, hidden, tokens, h.data, stream,
            "qwen35: prefill host-embed staging fell back to pageable");
    } else {
        prefill_tok_ring_.upload(tok_dev.data, tokens, stream,
                                 "qwen35::prefill: token upload fell back to pageable H2D");
        const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
        emb.forward(c, tok_dev.data, n_tok, h);
    }

    splice_vision_embeds_runs(vision_embeds_dev, vision_dst_rows, h.data, hidden, stream);

    kernels::norm::grouped_rms_norm_bf16(h.data, weights_->layers[0].input_norm, x_norm.data, n_tok,
                                         1, hidden, model_.rms_norm_eps, stream);

    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool post_q8_ready = false;
        if (lw.full_attn) {
            const int64_t p0 = slices.empty() ? 0 : slices[0].start_pos;
            const int32_t* bt = slices.empty() ? dev_block_tables_ : slices[0].block_table;
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                p0, nullptr, max_kv_len, bt, nullptr, nullptr, mrope_thw_dev, false,
                                post_q8_ready, slices);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, post_q8_ready, slices);
        }
        const float* next_norm_w =
            (il + 1 < model_.num_layers)
                ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                : weights_->final_norm;
        const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(il);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        bool next_q8 = false;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, true, nullptr, false,
                      next_q8, cvec_dir);
        if (prefill_taps.data != nullptr && tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(prefill_taps.data) +
                    static_cast<std::size_t>(slot) * row_b,
                static_cast<std::size_t>(num_taps_) * row_b, h.data, row_b, row_b,
                static_cast<std::size_t>(n_tok), cudaMemcpyDeviceToDevice, stream));
        }
    }

    if (wants_final_h_ && dev_final_h_ != nullptr) {
        const int save_rows = std::min(n_tok, batch_logits_rows_);
        const int start_row = n_tok - save_rows;
        CUDA_CHECK(cudaMemcpyAsync(
            dev_final_h_, h.data + static_cast<std::size_t>(start_row) * hidden,
            static_cast<std::size_t>(save_rows) * hidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
    }

    if (active_drafter != nullptr) {
        const uint16_t* const all_taps =
            (prefill_taps.data != nullptr)
                ? prefill_taps.data
                : ((record_taps && wants_final_h_) ? reinterpret_cast<const uint16_t*>(h.data)
                                                   : nullptr);
        const int row_elems = (record_taps && num_taps_ > 0) ? (num_taps_ * hidden) : hidden;
        models::notify_drafter_prefill({
            .drafter = active_drafter,
            .tokens = tokens,
            .slices = slices,
            .taps_dev = all_taps,
            .tap_row_elems = row_elems,
            .stream = stream,
        });
    }

    if (wants_logits) {
        if (slices.size() <= 1) {
            auto last_x = c.alloc<__nv_bfloat16>(1, hidden);
            kernels::norm::select_row_bf16(x_norm.data, n_tok - 1, hidden, last_x.data, stream);
            const int slot_id = slices.empty() ? 0 : slices[0].slot_id;
            float* dst = dev_batch_logits_ + static_cast<std::size_t>(slot_id) * model_.vocab_size;
            lm_head_.forward(c, last_x, nn::Tensor<float>{dst, 1, model_.vocab_size});
        } else {
            const int n_sl = static_cast<int>(slices.size());
            auto last_rows = c.alloc<__nv_bfloat16>(n_sl, hidden);
            auto tmp_logits = c.alloc<float>(n_sl, model_.vocab_size);
            for (int i = 0; i < n_sl; ++i) {
                const auto& sl = slices[static_cast<std::size_t>(i)];
                const int last_idx = sl.offset + std::max(0, sl.tokens - 1);
                kernels::norm::select_row_bf16(x_norm.data, last_idx, hidden,
                                               last_rows.data + static_cast<std::size_t>(i) * hidden,
                                               stream);
            }
            lm_head_.forward(c, last_rows, tmp_logits);
            for (int i = 0; i < n_sl; ++i) {
                const int slot_id = slices[static_cast<std::size_t>(i)].slot_id;
                CUDA_CHECK(cudaMemcpyAsync(
                    dev_batch_logits_ + static_cast<std::size_t>(slot_id) * model_.vocab_size,
                    tmp_logits.data + static_cast<std::size_t>(i) * model_.vocab_size,
                    static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

std::size_t Model::measure_decode_scratch_bytes(int max_rows) {
    const int cap_rows = std::clamp(std::max(k_max_decode_m, max_rows), 1, k_max_step_rows);
    const int eff_slots = std::max(1, slots_.max_slots);
    const int64_t* const rope_deltas =
        dev_step_in_ != nullptr ? dev_step_in_->slot_rope_deltas : nullptr;
    const bool has_fast_head =
        pruned_head_.ready || pruned_unembed_reserve_bytes() > 0 ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const models::DecodeScratchProbeConfig probe_cfg{
        .max_decode_m = k_max_decode_m,
        .max_rows = cap_rows,
        .row_buckets = k_step_row_buckets,
        .probe_prefill_last = true,
        .has_fast_head = has_fast_head,
        .probe_solo_mega = true,
        .max_pruned_rows = cap_rows,
    };
    const auto measure_one = [&](int rows, nn::StepHeadKind hk, nn::StepKind mode,
                                 bool prefill_last) {
        nn::Ctx m = nn::Ctx::measure();
        const bool is_batch = (mode == nn::StepKind::batch_verify);
        const uint16_t b_slots = static_cast<uint16_t>(is_batch ? std::min(eff_slots, rows) : 1);
        const uint8_t flags = static_cast<uint8_t>(
            current_step_flags(true) | (prefill_last ? k_step_flag_prefill_last : uint8_t{0}));
        const nn::StepKey key =
            make_step_key(static_cast<uint16_t>(rows), b_slots, hk, mode, flags);
        const BatchStepSlots dummy_bs{dev_batch_slots_, static_cast<int>(b_slots), nullptr,
                                      rope_deltas};
        forward_step(m, key, is_batch ? &dummy_bs : nullptr);
        return m.total_bytes();
    };
    return models::measure_decode_scratch(probe_cfg, measure_one);
}

void Model::ensure_decode_scratch() {
    const int max_rows = std::max(k_max_decode_m, batch_logits_rows_);
    const std::size_t need = measure_decode_scratch_bytes(max_rows);
    if (decode_scratch_.capacity_bytes() < need) {
        decode_scratch_.resize(need, stream_.get());
    }
}

std::size_t Model::measure_prefill_scratch_bytes(int chunk_tokens, int max_kv_len) const {
    nn::Ctx m = nn::Ctx::measure();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    (void)m.alloc<int32_t>(1, chunk_tokens);
    auto h = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto x_norm = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto post_norm_buf = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    if (num_taps_ > 0) (void)m.alloc<uint16_t>(chunk_tokens, num_taps_ * hidden);
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool q8 = false;
        if (lw.full_attn) {
            run_full_attn_layer(m, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                0, nullptr, max_kv_len, nullptr, nullptr, nullptr, nullptr, false,
                                q8);
        } else {
            run_linear_layer(m, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, q8);
        }
        run_moe_block(m, lw.moe, post_norm_buf, h, nullptr, x_norm, true, nullptr, false, q8);
    }
    const int max_sl = std::max(1, slots_.max_slots);
    auto last_x = m.alloc<__nv_bfloat16>(max_sl, hidden);
    auto tmp_logits = m.alloc<float>(max_sl, model_.vocab_size);
    lm_head_.forward(m, last_x, tmp_logits);
    return math::align_up(m.total_bytes(), weights::k_align_bytes);
}

void Model::allocate_scratch() {
    ensure_decode_scratch();

    int cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    if (kv_.max_ctx > 0) cap = std::min(cap, kv_.max_ctx);
    const int init_kv_len = kv_.max_ctx > 0 ? std::min(kv_.max_ctx, 4096) : 4096;
    std::size_t peak_prefill = 0;
    const auto measure_peak = [&](int cap_m) {
        std::size_t peak = 4096;
        for (int g : nn::prefill_measure_grid(std::max(1, cap_m))) {
            peak = std::max(peak, measure_prefill_scratch_bytes(g, init_kv_len));
        }
        return peak;
    };
    prefill_chunk_cap_ = models::clamp_prefill_chunk_to_vram(
        cap, k_min_vram_clamped_chunk, cfg_.vram_floor_bytes, prefill_scratch_.capacity_bytes(),
        pruned_unembed_reserve_bytes(), "qwen35", measure_peak, peak_prefill);
    if (prefill_scratch_.capacity_bytes() < peak_prefill) {
        prefill_scratch_.resize(peak_prefill, stream_.get());
        prefill_scratch_cap_bytes_ = peak_prefill;
    }
    prefill_scratch_hwm_ = prefill_chunk_cap_;
    prefill_measured_kv_len_ = init_kv_len;
}

void Model::ensure_prefill_scratch(int chunk_tokens, int max_kv_len) {
    const int cap = std::max(1, chunk_tokens);
    if (cap <= prefill_scratch_hwm_ && max_kv_len <= prefill_measured_kv_len_ &&
        prefill_scratch_.capacity_bytes() > 0) {
        return;
    }
    const int eff_cap = std::max(cap, prefill_scratch_hwm_);
    const int eff_kv = std::max(max_kv_len, prefill_measured_kv_len_);
    std::size_t need = 4096;
    for (int g : nn::prefill_measure_grid(std::max(1, eff_cap))) {
        need = std::max(need, measure_prefill_scratch_bytes(g, eff_kv));
    }
    if (prefill_scratch_.capacity_bytes() < need) {
        prefill_scratch_.resize(need, stream_.get());
        prefill_scratch_cap_bytes_ = need;
    }
    prefill_scratch_hwm_ = eff_cap;
    prefill_measured_kv_len_ = eff_kv;
}

}  // namespace seppia::models::qwen35
