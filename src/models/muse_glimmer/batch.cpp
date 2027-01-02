#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/dispatch.h"
#include "nn/embedding.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::muse_glimmer {
namespace {

constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

bool record_batch_pages(models::KvSlots& slots, const nn::BatchRequest& req) {
    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const nn::SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            slots.record_page(si.slot_id, si.new_logical_page, si.new_page_id);
        }
        if (si.draft_tokens > 0) any_draft = true;
    }
    return any_draft;
}

void fill_device_draft_step_in(StepInDev& in, const models::BatchStepPlan& plan,
                               const nn::BatchRequest& req) noexcept {
    in = {};
    in.active_rows = plan.exec_rows;
    in.active_slots = req.active_slots;
    if (plan.use_device_trees) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
    } else {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
    }
    std::copy_n(req.dev_drafts.slot_src_idx.data(), nn::k_max_active_slots, in.draft_src_idx);
}

void advance_batch_slot_positions(models::KvSlots& slots, int& cur_pos, const nn::BatchRequest& req,
                                  const nn::BatchOut& res) noexcept {
    for (int i = 0; i < req.active_slots; ++i) {
        const nn::SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= slots.max_slots) continue;
        const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                : 0;
        if (acc > 0) {
            slots.host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) cur_pos = si.seq_tokens + acc;
        }
    }
}

}  // namespace

nn::SlotSample Model::sample_logits(const SampleRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_,
                 "muse_glimmer::sample_logits: init_batch_pool not called");
    if (req.row_idx >= 0) {
        flush_pending_swa_if_needed(stream_.get());
    }
    return sampler_.sample_row({
        .slot_id = req.slot_id,
        .max_slots = slots_.max_slots,
        .logits_dev = req.row_idx >= 0 ? req.logits_dev : dev_batch_logits_,
        .fallback_logits_dev = req.row_idx >= 0 ? dev_batch_logits_ : dev_logits_,
        .logits_stride_elems =
            req.logits_stride_elems > 0 ? req.logits_stride_elems : model_.vocab_size,
        .row_idx = req.row_idx,
        .batch_rows = batch_logits_rows_,
        .sampling = req.sampling,
        .bitmask_host = req.bitmask_host,
        .bitmask_stride_words = req.bitmask_stride_words,
        .stream = stream_.get(),
    });
}

nn::BatchOut Model::step_batch(const nn::BatchRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_swa_if_needed(stream);
    if (req.active_slots <= 0) return nn::BatchOut{};

    const models::BatchStepPlan plan = models::plan_batch_step(
        req, slots_.max_slots, batch_logits_rows_, batch_spec().supports_batch_trees,
        !embed_on_host_, k_step_row_buckets);
    SEPPIA_CHECK(req.active_slots <= plan.capture_slots && plan.capture_slots >= 1 &&
                     plan.exec_rows <= batch_logits_rows_,
                 "muse_glimmer::step_batch: bucket dimensions out of range");

    const bool any_draft = record_batch_pages(slots_, req);
    const bool has_pruned = pruned_head_.ready && plan.exec_rows <= k_max_step_rows;
    const bool has_s8tc_q6k = seppia::kernels::dense::supports_s8tc_q6k_topk(lm_head_, plan.exec_rows, 1);
    const nn::SamplerGraphKey sk =
        sampler_.pick_graph_key(plan.effective_req, has_pruned, has_s8tc_q6k);
    const nn::HeadSamplePath head_path = sk.head_path;
    const int head_top_k =
        head_path == nn::HeadSamplePath::dense_logits ? 0
                                            : (head_path == nn::HeadSamplePath::pruned_argmax ? 1
                                                                                    : k_graph_top_k);

    sampler_.stage_request(plan.effective_req, stream);
    seppia::kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      sampler_.slot_inputs_dev(), plan.capture_slots, stream);

    const models::BatchStepStage stage{
        .sampler = &sampler_,
        .stream = stream,
        .host_tokens_pinned = host_batch_tokens_pinned_,
        .dev_tokens = dev_batch_tokens_,
        .host_trees_pinned = host_batch_slot_trees_pinned_,
        .dev_trees = dev_batch_slot_trees_,
        .dev_src_tokens_ptr = &step_in_dev_->dev_draft_tokens,
        .dev_src_stride = &step_in_dev_->dev_draft_stride,
        .dev_src_trees_ptr = &step_in_dev_->dev_draft_slot_trees,
        .dev_src_slot_idx = step_in_dev_->draft_src_idx,
        .max_tree_nodes = seppia::kernels::k_max_tree_nodes,
    };
    models::stage_batch_step_inputs(plan, stage);
    if (plan.use_device_trees || plan.use_device_drafts) {
        step_io_.wait_in_consumed();
        fill_device_draft_step_in(*step_io_.in_host(), plan, req);
        stage_step_in(stream);
        models::emit_batch_step_patch(plan, stage);
    }
    if (embed_on_host_) {
        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), stream);
        nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
            c, {host_batch_tokens_pinned_, static_cast<std::size_t>(plan.exec_rows)},
            nn::Tensor<__nv_bfloat16>{dev_embed_stage_, plan.exec_rows, model_.hidden});
    }

    const bool defer_swa = any_draft;
    const bool record_dflash_taps = req.record_taps && num_taps_ > 0 && dev_taps_ != nullptr;
    const seppia::kernels::TreeSpec* const trees_dev = plan.use_batch_tree ? dev_batch_slot_trees_ : nullptr;
    const uint8_t flags = make_batch_step_flags(edit_plan_.is_active(), defer_swa,
                                                record_dflash_taps, plan.use_batch_tree);
    const nn::StepKey key = make_step_key(
        plan.exec_rows, plan.capture_slots, head_path, nn::StepKind::batch_verify, flags,
        head_top_k > 1 ? uint64_t{1} : uint64_t{0});
    if (!req.allow_graph && graphs_enabled_) {
        perf::state().note("batch_graph_bypass", "muse_glimmer: disabled by batch request");
    }

    const LmHeadEmitArgs head_args{
        .path = head_path,
        .top_k = std::max(1, head_top_k),
        .slots_dev = sampler_.slot_inputs_dev(),
        .capture_slots = plan.capture_slots,
        .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
        .logits_dev = dev_batch_logits_,
        .solo_ids_out = head_top_k > 1 ? dev_topk_ids_ : dev_argmax_,
        .solo_vals_out = head_top_k > 1 ? dev_topk_vals_ : nullptr,
    };
    const auto emit_batch = [&](nn::Ctx& c) {
        forward_step(c, flags, plan.exec_rows, 0, nullptr, dev_batch_tokens_,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, sampler_.slot_inputs_dev(),
                     plan.capture_slots, false, defer_swa, slots_.dev_block_tables,
                     slots_.max_pages_per_slot, false, false, head_args, dev_y_final_, 0,
                     record_dflash_taps ? dev_taps_ : nullptr, trees_dev);
    };
    const cuda::GraphOutcome replay =
        run_or_replay_step(key, req.allow_graph, false, emit_batch);

    nn::BatchOut res = models::finalize_batch_step(
        plan, sampler_, head_path, dev_argmax_, dev_topk_ids_, dev_topk_vals_, k_graph_top_k,
        dev_batch_logits_, model_.vocab_size, sk.has_modifiers, dev_batch_slot_trees_, stream);
    res.was_graph_capture = (replay.status == cuda::GraphReplay::captured);

    if (kv_.num_layers > 0) {
        models::commit_gqa_batch(make_gqa_commit_target(), sampler_.slot_inputs_dev(),
                               sampler_.slot_accepted_tokens_dev(),
                               sampler_.slot_tree_commits_dev(), plan.capture_slots,
                               plan.use_batch_tree, slots_.dev_block_tables,
                               slots_.max_pages_per_slot, stream);
    }
    models::attach_batch_taps(res, req.record_taps, record_dflash_taps ? dev_taps_ : nullptr,
                              record_dflash_taps ? num_taps_ : 0, dev_y_final_, model_.hidden);
    if (defer_swa) {
        pending_swa_.arm_batch(
            0, plan.capture_slots, req.active_slots,
            plan.use_batch_tree && !res.slot_tree_commits.empty(), plan.exec_rows,
            req.slots.first(static_cast<std::size_t>(req.active_slots)), res.slot_accepted_tokens,
            res.slot_tree_commits);
    }
    advance_batch_slot_positions(slots_, cur_pos_, req, res);
    return res;
}

}  // namespace seppia::models::muse_glimmer
