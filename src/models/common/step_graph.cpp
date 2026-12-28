#include "models/common/step_graph.h"

namespace seppia::spill {

Window::Window(models::SpillMoe* spill, Stream stream, int* pending_settle_rows)
    : spill_(spill),
      stream_(stream),
      pending_settle_rows_(pending_settle_rows),
      uncaught_on_enter_(std::uncaught_exceptions()) {
    if (spill_ == nullptr) return;
    if (pending_settle_rows_ != nullptr && *pending_settle_rows_ > 0) {
        spill_->settle_accepted(*pending_settle_rows_);
        *pending_settle_rows_ = 0;
    }
    spill_->begin_window(stream_);
}

Window::~Window() noexcept {
    if (spill_ == nullptr || committed_) return;
    if (std::uncaught_exceptions() > uncaught_on_enter_) {
        try {
            spill_->recover(stream_);
        } catch (...) {
            spill_->abort();
        }
        return;
    }
    try {
        spill_->after_graph_launch(stream_);
    } catch (...) {
        spill_->abort();
    }
}

void Window::commit(int next_pending_settle_rows) {
    if (spill_ == nullptr || committed_) return;
    spill_->after_graph_launch(stream_);
    committed_ = true;
    if (pending_settle_rows_ != nullptr && next_pending_settle_rows > 0) {
        *pending_settle_rows_ = next_pending_settle_rows;
    }
}

}  // namespace seppia::spill

namespace seppia::models::detail {

void record_step_io_event(cuda::Event& ev, Stream stream) {
    if (!ev) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    if (cap_status == cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaEventRecordWithFlags(ev.get(), stream, cudaEventRecordExternal));
    } else {
        ev.record(stream);
    }
}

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
        kernels::norm::zero_inactive_rows_bf16(final_h.data, args.slots_dev, args.capture_slots, rows,
                                            hidden, c.stream);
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

}  // namespace seppia::models
