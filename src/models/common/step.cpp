#include "models/common/step.h"

#include "core/check.h"
#include "models/common/model.h"

#include <algorithm>
#include <array>

namespace seppia::models::detail {

void wait_step_io_event(cuda::Event& ev, bool& in_flight) noexcept {
    if (!in_flight) return;
    if (ev) cuda::sync_stage(ev);
    in_flight = false;
}

void drain_step_io_event(cuda::Event& ev, bool& in_flight) noexcept {
    if (!in_flight) return;
    if (ev) cuda::drain_teardown(ev);
    in_flight = false;
}

void memcpy_step_io_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                          Stream stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
}

void record_step_graph_outcome(const StepGraphTelemetry& telemetry, const cuda::GraphOutcome& replay,
                               bool used_graph) {
    const bool is_spec = (telemetry.metric != StepMetric::decode);
    const bool is_mega = (telemetry.metric == StepMetric::mega_graph);
    const bool is_batch_tree = (telemetry.metric == StepMetric::batch_tree);
    auto& metric = is_spec ? perf::state().spec_graph() : perf::state().decode_graph();
    if (used_graph) {
        const bool is_fallback = (replay.status == cuda::GraphReplay::fallback);
        const char* const fb_reason = replay.error ? replay.error : telemetry.fallback_reason;
        const bool already_noted_sealed =
            replay.error != nullptr && std::string_view(replay.error) == "graph_cache_sealed";
        if (is_fallback && !already_noted_sealed) {
            perf::state().note(telemetry.fallback_note_tag, fb_reason);
        }
        cuda::record_graph_outcome(metric, replay, fb_reason);
        if (is_mega) {
            perf::state().record_mega_graph(!is_fallback, is_fallback ? fb_reason : nullptr,
                                            is_fallback);
        }
        if (is_batch_tree) {
            perf::state().record_batch_tree(!is_fallback, is_fallback ? fb_reason : nullptr,
                                            is_fallback);
        }
        return;
    }
    if (!telemetry.graphs_enabled) metric.hit(false, "disabled by config", false);
    const char* const off_reason = telemetry.graphs_enabled ? "eager" : "disabled by config";
    if (is_mega) perf::state().record_mega_graph(false, off_reason, false);
    if (is_batch_tree) perf::state().record_batch_tree(false, off_reason, false);
}

}  // namespace seppia::models::detail

namespace seppia::models {
namespace {

nn::FastHeadMode to_fast_head_mode(nn::HeadSamplePath path) noexcept {
    switch (path) {
        case nn::HeadSamplePath::pruned_argmax: return nn::FastHeadMode::pruned_argmax;
        case nn::HeadSamplePath::pruned_topk: return nn::FastHeadMode::pruned_topk;
        case nn::HeadSamplePath::s8tc_q6k_topk: return nn::FastHeadMode::s8tc_q6k_topk;
        case nn::HeadSamplePath::exl3_gemv_topk: return nn::FastHeadMode::exl3_gemv_topk;
        case nn::HeadSamplePath::gemv_topk: return nn::FastHeadMode::gemv_topk;
        case nn::HeadSamplePath::dense_logits: return nn::FastHeadMode::pruned_argmax;
    }
    return nn::FastHeadMode::pruned_argmax;
}

}  // namespace

cuda::GraphOutcome run_graphed_step(StepLaunch& launch, const nn::StepKey& key,
                                    FunctionRef<void(nn::Ctx&)> emit_step) {
    SEPPIA_CHECK(launch.graphs != nullptr, "models::run_graphed_step: null GraphCache");

    if (launch.l2_persist != nullptr && launch.l2_persist->window_bytes() > 0) {
        launch.l2_persist->set_suspended(launch.suspend_l2_window, launch.stream,
                                         launch.l2_aux_stream);
    }

    moe::SpillWindow spill_window(launch.spill_moe, launch.stream,
                                  launch.pending_spill_settle_rows);
    if (launch.step_io.is_active()) {
        launch.step_io.stage_in(launch.stream);
    }

    auto emit_body = [&] {
        if (launch.step_io.is_active()) {
            launch.step_io.emit_mapped_in(launch.stream);
        }
        nn::Ctx ctx = nn::Ctx::over(launch.scratch_ptr, launch.scratch_bytes, launch.stream, {},
                                    launch.q8_ws);
        emit_step(ctx);
        if (launch.step_io.is_active()) {
            launch.step_io.emit_mapped_out(launch.stream);
        }
    };

    const detail::StepGraphTelemetry telemetry{
        .allow_graph = launch.allow_graph,
        .graphs_enabled = launch.graphs_enabled,
        .metric = launch.metric,
        .fallback_note_tag = launch.fallback_note_tag,
        .fallback_reason = launch.fallback_reason,
    };
    const cuda::GraphOutcome replay =
        detail::dispatch_step_graph(*launch.graphs, key, launch.stream, telemetry, emit_body);

    if (launch.step_io.is_active()) {
        launch.step_io.stage_out(launch.stream);
    }
    spill_window.commit(launch.next_spill_settle_rows);
    return replay;
}

void emit_lm_head(nn::Ctx& c, const nn::LmHead& head, nn::Tensor<__nv_bfloat16> final_h,
                  const LmHeadEmitArgs& args) {
    const int rows = final_h.rows;
    const int hidden = final_h.cols;
    const int vocab = head.vocab_size();
    const nn::Tensor<const __nv_bfloat16> x_const{final_h.data, rows, hidden};

    if (args.prefill_last) {
        auto sc = c.scope();
        auto last_h = c.alloc<__nv_bfloat16>(1, hidden);
        if (!c.is_measuring()) {
            kernels::norm::select_last_row_bf16(final_h.data, args.active_rows_dev, rows, hidden,
                                                last_h.data, c.stream);
        }
        head.forward(c, {last_h.data, 1, hidden}, {args.logits_dev, 1, vocab});
        return;
    }

    if (args.path == nn::HeadSamplePath::dense_logits) {
        head.forward(c, x_const, {args.logits_dev, rows, vocab});
        if (!c.is_measuring() && args.sampler != nullptr && args.batch_req != nullptr) {
            args.sampler->emit_apply_and_sample(args.logits_dev, vocab, *args.batch_req, c.stream,
                                                args.apply_logit_modifiers,
                                                args.batch_slot_trees_dev);
        }
        return;
    }

    auto sc = c.scope();
    const int top_k = std::max(1, args.top_k);
    const bool uses_pruned = args.path == nn::HeadSamplePath::pruned_argmax ||
                             args.path == nn::HeadSamplePath::pruned_topk;
    if (!c.is_measuring() && uses_pruned && rows > 1 && args.slots_dev != nullptr &&
        args.capture_slots > 0) {
        kernels::norm::zero_inactive_rows_bf16(final_h.data, args.slots_dev, args.capture_slots,
                                               rows, hidden, c.stream);
    }

    const kernels::head::pruned::Handle pruned_handle =
        args.pruned != nullptr ? args.pruned->handle() : kernels::head::pruned::Handle{};
    const bool is_batch = args.sampler != nullptr && args.batch_req != nullptr;

    std::int32_t* ids_dst = args.solo_ids_out;
    float* vals_dst = args.solo_vals_out;
    nn::Tensor<std::int32_t> batch_ids{};
    nn::Tensor<float> batch_vals{};
    if (is_batch) {
        batch_ids = c.alloc<std::int32_t>(rows, top_k);
        ids_dst = batch_ids.data;
        if (top_k > 1) {
            batch_vals = c.alloc<float>(rows, top_k);
            vals_dst = batch_vals.data;
        } else {
            vals_dst = nullptr;
        }
    }

    head.topk(c, x_const,
              nn::HeadTopkArgs{
                  .mode = to_fast_head_mode(args.path),
                  .top_k = top_k,
                  .ids_out = ids_dst,
                  .vals_out = vals_dst,
                  .pruned = args.pruned != nullptr ? &pruned_handle : nullptr,
                  .active_k_dev = args.active_k_dev,
                  .round_bf16_out = args.round_bf16_out,
              });

    if (!c.is_measuring() && is_batch) {
        if (top_k == 1) {
            args.sampler->emit_sample_argmax(ids_dst, *args.batch_req, c.stream,
                                             args.batch_slot_trees_dev);
        } else {
            args.sampler->emit_sample_topk(ids_dst, vals_dst, top_k, *args.batch_req, c.stream,
                                           args.batch_slot_trees_dev);
        }
    }
}

void attach_batch_taps(nn::BatchOut& res, bool record_taps, const void* dev_taps, int num_taps,
                       const void* dev_final_h, int hidden) noexcept {
    if (!record_taps) return;
    if (num_taps > 0 && dev_taps != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const std::uint16_t*>(dev_taps);
        res.tap_row_stride_elems = num_taps * hidden;
    } else if (dev_final_h != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const std::uint16_t*>(dev_final_h);
        res.tap_row_stride_elems = hidden;
    }
}

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream) {
    if (tgt.num_full_layers <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "models::commit_gqa_solo: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (compact_tree && tc_dev != nullptr) {
        kernels::attn::GqaCompactKv ck{};
        ck.format = tgt.format;
        ck.pos0 = pos0;
        ck.pos_dev = pos_dev;
        ck.layers = n;
        ck.block_table = bt_dev;
        ck.max_pages = max_pages;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, ck.k_sink);
        if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, ck.v_sink);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ck.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ck.v_win);
        kernels::attn::gqa_compact_kv(ck, tc_dev, stream);
    }
    if ((seal_step || compact_tree) && kv::is_sealed(tgt.format) && keep_rows > 0) {
        kernels::attn::GqaSealStep ss{};
        ss.format = tgt.format;
        ss.pos = pos_dev;
        ss.m = keep_rows;
        ss.layers = n;
        ss.block_table = bt_dev;
        ss.max_pages = max_pages;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win);
        kernels::attn::gqa_seal_step(ss, stream);
    }
}

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream) {
    if (tgt.num_full_layers <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "models::commit_gqa_batch: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (use_batch_tree && !kv::is_sealed(tgt.format) && commits_dev != nullptr) {
        kernels::attn::GqaCompactKvSlots ck{};
        ck.format = tgt.format;
        ck.layers = n;
        ck.slots_dev = slots_dev;
        ck.slot_commits_dev = commits_dev;
        ck.bucket_slots = bucket_slots;
        ck.block_tables = bt_dev;
        ck.max_pages_per_slot = max_pages;
        ck.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ck.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ck.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        kernels::attn::gqa_compact_kv_slots(ck, stream);
    }
    if (kv::is_sealed(tgt.format) && accepted_dev != nullptr) {
        kernels::attn::GqaSealStepSlots ss{};
        ss.format = tgt.format;
        ss.layers = n;
        ss.slots_dev = slots_dev;
        ss.slot_accepted_dev = accepted_dev;
        ss.bucket_slots = bucket_slots;
        ss.block_tables = bt_dev;
        ss.max_pages_per_slot = max_pages;
        ss.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ss.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ss.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ss.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win_base);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win_base);
        kernels::attn::gqa_seal_step_slots(ss, stream);

        if (tgt.seal_kv_stash != nullptr) {
            kernels::attn::GqaSealCommitSlots sc{};
            sc.layers = n;
            sc.slots_dev = slots_dev;
            sc.slot_accepted_dev = accepted_dev;
            sc.slot_commits_dev = use_batch_tree ? commits_dev : nullptr;
            sc.bucket_slots = bucket_slots;
            sc.sink_slot_stride_bytes = tgt.sink_slot_stride_bytes;
            sc.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
            sc.shape = tgt.shape;
            std::copy_n(tgt.seal_kv_stash, n, sc.seal_kv_stash);
            if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, sc.k_sink_base);
            if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, sc.v_sink_base);
            if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, sc.k_win_base);
            if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, sc.v_win_base);
            kernels::attn::gqa_seal_commit_slots(sc, stream);
        }
    }
}

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage) {
    auto s = static_cast<cudaStream_t>(stage.stream);
    const bool upload_trees = fill_batch_step_host_inputs(
        plan, stage.host_tokens_pinned, stage.host_trees_pinned, stage.max_tree_nodes);
    if (stage.host_tokens_pinned != nullptr && stage.dev_tokens != nullptr && plan.exec_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(stage.dev_tokens, stage.host_tokens_pinned,
                                   static_cast<std::size_t>(plan.exec_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
    }
    if (upload_trees && stage.host_trees_pinned != nullptr && stage.dev_trees != nullptr &&
        plan.capture_slots > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            stage.dev_trees, stage.host_trees_pinned,
            static_cast<std::size_t>(plan.capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, s));
    }
}

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage) {
    SEPPIA_CHECK(stage.sampler != nullptr, "models::emit_batch_step_patch: missing sampler");
    auto s = static_cast<cudaStream_t>(stage.stream);
    if (plan.use_device_trees && stage.dev_tokens != nullptr && stage.dev_trees != nullptr &&
        stage.dev_src_trees_ptr != nullptr && stage.dev_src_slot_idx != nullptr) {
        kernels::control::patch_batch_tree_specs(
            stage.dev_tokens, stage.dev_trees, stage.sampler->slot_inputs_dev(), plan.capture_slots,
            stage.dev_src_trees_ptr, stage.dev_src_slot_idx, plan.exec_rows, s);
    } else if (plan.use_device_drafts && stage.dev_tokens != nullptr &&
               stage.dev_src_tokens_ptr != nullptr && stage.dev_src_stride != nullptr &&
               stage.dev_src_slot_idx != nullptr) {
        kernels::control::patch_batch_draft_tokens(
            stage.dev_tokens, stage.sampler->draft_token_ids_dev_mut(),
            stage.sampler->slot_inputs_dev(), plan.capture_slots, stage.dev_src_tokens_ptr,
            stage.dev_src_stride, stage.dev_src_slot_idx, plan.exec_rows, s);
    }
}

nn::BatchOut finalize_batch_step(const BatchStepPlan& plan, nn::SlotSampler& sampler,
                                 nn::HeadSamplePath head_path, const int32_t* argmax_dev,
                                 const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                                 float* logits_dev, int64_t logits_stride_elems, bool has_modifiers,
                                 const kernels::TreeSpec* slot_trees_dev, Stream stream) {
    const kernels::TreeSpec* const trees = plan.use_batch_tree ? slot_trees_dev : nullptr;
    switch (head_path) {
        case nn::HeadSamplePath::pruned_argmax:
            sampler.emit_sample_argmax(argmax_dev, plan.effective_req, stream, trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case nn::HeadSamplePath::pruned_topk:
        case nn::HeadSamplePath::s8tc_q6k_topk:
        case nn::HeadSamplePath::exl3_gemv_topk:
        case nn::HeadSamplePath::gemv_topk:
            sampler.emit_sample_topk(topk_ids_dev, topk_vals_dev, top_k, plan.effective_req, stream,
                                     trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case nn::HeadSamplePath::dense_logits:
            sampler.emit_apply_and_sample(logits_dev, logits_stride_elems, plan.effective_req,
                                          stream, has_modifiers, trees);
            return sampler.download_and_commit(plan.effective_req, stream, logits_dev,
                                               logits_stride_elems);
    }
    SEPPIA_CHECK(false, "models::finalize_batch_step: unhandled HeadSamplePath");
    return {};
}

int ModelVerify::max_ctx_tokens() const noexcept { return model_.max_ctx_tokens(); }

bool ModelVerify::prefill_forced(std::span<const int32_t> tokens, int start_pos, bool record_taps,
                                 CancelToken cancel, spec::Drafter* drafter,
                                 const float** last_logits_dev_out) {
    const std::vector<int32_t> slot0_pages_copy =
        slot0_pages_ != nullptr ? *slot0_pages_ : std::vector<int32_t>{};
    const PrefillOut pr = model_.prefill(
        PrefillRequest{
            .tokens = tokens,
            .start_pos = start_pos,
            .record_taps = record_taps,
            .cancel = cancel,
            .slot_id = 0,
            .page_ids = slot0_pages_copy,
            .total_seq_tokens = start_pos + static_cast<int>(tokens.size()),
            .wants_logits = last_logits_dev_out != nullptr,
        },
        drafter);
    if (last_logits_dev_out != nullptr) *last_logits_dev_out = pr.last_logits_dev;
    return !pr.cancelled;
}

const float* ModelVerify::decode_logits(int32_t token, int pos) {
    const std::array<int32_t, 1> tok{token};
    return model_.step_logits(tok, pos);
}

}  // namespace seppia::models
