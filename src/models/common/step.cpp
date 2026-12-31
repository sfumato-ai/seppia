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

int ModelVerify::max_ctx_tokens() const noexcept { return model_.max_ctx_tokens(); }

bool ModelVerify::prefill_forced(std::span<const int32_t> tokens, int start_pos, bool record_taps,
                                 CancelToken cancel, spec::Drafter& drafter,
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
        &drafter);
    if (last_logits_dev_out != nullptr) *last_logits_dev_out = pr.last_logits_dev;
    return !pr.cancelled;
}

const float* ModelVerify::decode_logits(int32_t token, int pos) {
    const std::array<int32_t, 1> tok{token};
    return model_.step_logits(tok, pos);
}

}  // namespace seppia::models
