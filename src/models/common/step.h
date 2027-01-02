#pragma once

#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph_cache.h"
#include "cuda/l2_window.h"
#include "cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/kv_resident.h"
#include "models/common/step_plan.h"
#include "moe/spill.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/head.h"
#include "nn/pruned_head.h"
#include "nn/sampler.h"
#include "seppia/function_ref.h"
#include "seppia/kv.h"
#include "spec/verify.h"
#include "weights/tile_layout.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

class Model;

namespace detail {

void wait_step_io_event(cuda::Event& ev, bool& in_flight) noexcept;
void drain_step_io_event(cuda::Event& ev, bool& in_flight) noexcept;
void memcpy_step_io_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                          Stream stream);

}  // namespace detail

struct StepIoRef {
    void* in_dev = nullptr;
    const void* out_dev = nullptr;
    void* in_host = nullptr;
    void* out_host = nullptr;
    const void* in_mapped_dev = nullptr;
    void* out_mapped_dev = nullptr;
    std::size_t in_bytes = 0;
    std::size_t out_bytes = 0;
    cuda::Event* ev_in_consumed = nullptr;
    cuda::Event* ev_out_done = nullptr;
    bool is_mapped = false;
    bool* in_flight = nullptr;
    bool* out_in_flight = nullptr;

    constexpr bool is_active() const noexcept {
        return in_dev != nullptr || out_dev != nullptr;
    }

    void wait_in_consumed() const noexcept {
        if (ev_in_consumed != nullptr && in_flight != nullptr) {
            detail::wait_step_io_event(*ev_in_consumed, *in_flight);
        }
    }

    void stage_in(Stream stream) const {
        if (!is_mapped && in_dev != nullptr && in_host != nullptr && in_bytes > 0) {
            detail::memcpy_step_io_async(in_dev, in_host, in_bytes, cudaMemcpyHostToDevice, stream);
            if (ev_in_consumed != nullptr) ev_in_consumed->record(stream);
            if (in_flight != nullptr) *in_flight = true;
        }
    }

    void emit_mapped_in(Stream stream) const {
        if (is_mapped && in_dev != nullptr && in_mapped_dev != nullptr && in_bytes > 0) {
            detail::memcpy_step_io_async(in_dev, in_mapped_dev, in_bytes, cudaMemcpyDefault,
                                         stream);
            if (ev_in_consumed != nullptr && *ev_in_consumed) {
                ev_in_consumed->record_external(stream);
            }
            if (in_flight != nullptr) *in_flight = true;
        }
    }

    void emit_mapped_out(Stream stream) const {
        if (is_mapped && out_dev != nullptr && out_mapped_dev != nullptr && out_bytes > 0) {
            detail::memcpy_step_io_async(out_mapped_dev, out_dev, out_bytes, cudaMemcpyDefault,
                                         stream);
            if (ev_out_done != nullptr && *ev_out_done) {
                ev_out_done->record_external(stream);
            }
            if (out_in_flight != nullptr) *out_in_flight = true;
        }
    }

    void stage_out(Stream stream) const {
        if (!is_mapped && out_dev != nullptr && out_host != nullptr && out_bytes > 0) {
            detail::memcpy_step_io_async(out_host, out_dev, out_bytes, cudaMemcpyDeviceToHost,
                                         stream);
            if (ev_out_done != nullptr) ev_out_done->record(stream);
            if (out_in_flight != nullptr) *out_in_flight = true;
            return;
        }
        if (is_mapped) {
            if (in_flight != nullptr) *in_flight = true;
            if (out_dev != nullptr && out_in_flight != nullptr) *out_in_flight = true;
        }
    }
};

template <class In, class Out>
struct StepIo {
    static_assert(std::is_trivially_copyable_v<In>);
    static_assert(std::is_trivially_copyable_v<Out>);

    struct HostBlock {
        In in{};
        Out out{};
    };
    static_assert(std::is_trivially_copyable_v<HostBlock>);

    cuda::MappedHost mapped;
    std::vector<std::byte> pageable;
    HostBlock* host_block = nullptr;
    HostBlock* mapped_dev_block = nullptr;
    cuda::Event ev_in_consumed;
    cuda::Event ev_out_done;
    bool is_mapped = false;
    bool in_flight = false;
    bool out_in_flight = false;

    StepIo() = default;
    ~StepIo() noexcept {
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
    }
    StepIo(const StepIo&) = delete;
    StepIo& operator=(const StepIo&) = delete;
    StepIo(StepIo&& other) noexcept
        : mapped(std::move(other.mapped)),
          pageable(std::move(other.pageable)),
          host_block(std::exchange(other.host_block, nullptr)),
          mapped_dev_block(std::exchange(other.mapped_dev_block, nullptr)),
          ev_in_consumed(std::move(other.ev_in_consumed)),
          ev_out_done(std::move(other.ev_out_done)),
          is_mapped(std::exchange(other.is_mapped, false)),
          in_flight(std::exchange(other.in_flight, false)),
          out_in_flight(std::exchange(other.out_in_flight, false)) {}
    StepIo& operator=(StepIo&& other) noexcept {
        if (this == &other) return *this;
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
        mapped = std::move(other.mapped);
        pageable = std::move(other.pageable);
        host_block = std::exchange(other.host_block, nullptr);
        mapped_dev_block = std::exchange(other.mapped_dev_block, nullptr);
        ev_in_consumed = std::move(other.ev_in_consumed);
        ev_out_done = std::move(other.ev_out_done);
        is_mapped = std::exchange(other.is_mapped, false);
        in_flight = std::exchange(other.in_flight, false);
        out_in_flight = std::exchange(other.out_in_flight, false);
        return *this;
    }

    void allocate(bool force_fallback = false,
                  const char* fallback_note = "StepIn/StepOut fell back to pageable host memory") {
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
        mapped.reset();
        pageable.clear();
        host_block = nullptr;
        mapped_dev_block = nullptr;
        is_mapped = false;
        if (!ev_in_consumed) ev_in_consumed = cuda::Event::create();
        if (!ev_out_done) ev_out_done = cuda::Event::create();
        if (!force_fallback) {
            if (auto m = cuda::try_map(sizeof(HostBlock))) {
                mapped = std::move(*m);
                host_block = static_cast<HostBlock*>(mapped.data());
                mapped_dev_block = static_cast<HostBlock*>(mapped.device_ptr());
                *host_block = {};
                is_mapped = (host_block != nullptr && mapped_dev_block != nullptr);
                if (is_mapped) return;
                mapped.reset();
                host_block = nullptr;
                mapped_dev_block = nullptr;
            }
        }
        perf::state().note("mapped_io_fallback", fallback_note);
        pageable.assign(sizeof(HostBlock), std::byte{0});
        host_block = reinterpret_cast<HostBlock*>(pageable.data());
    }

    StepIoRef ref(In* in_dev, const Out* out_dev = nullptr) noexcept {
        return StepIoRef{
            .in_dev = in_dev,
            .out_dev = out_dev,
            .in_host = in_host(),
            .out_host = out_host(),
            .in_mapped_dev = in_mapped_dev(),
            .out_mapped_dev = out_mapped_dev(),
            .in_bytes = in_dev != nullptr ? sizeof(In) : 0u,
            .out_bytes = out_dev != nullptr ? sizeof(Out) : 0u,
            .ev_in_consumed = &ev_in_consumed,
            .ev_out_done = &ev_out_done,
            .is_mapped = is_mapped,
            .in_flight = &in_flight,
            .out_in_flight = &out_in_flight,
        };
    }

    void wait_in_consumed() noexcept { detail::wait_step_io_event(ev_in_consumed, in_flight); }

    void stage_in(In* in_dev, Stream stream) { ref(in_dev, nullptr).stage_in(stream); }
    void emit_mapped_in(In* in_dev, Stream stream) { ref(in_dev, nullptr).emit_mapped_in(stream); }
    void emit_mapped_out(const Out* out_dev, Stream stream) {
        ref(nullptr, out_dev).emit_mapped_out(stream);
    }
    void stage_out(const Out* out_dev, Stream stream) { ref(nullptr, out_dev).stage_out(stream); }

    In* in_host() noexcept { return host_block ? &host_block->in : nullptr; }
    Out* out_host() noexcept { return host_block ? &host_block->out : nullptr; }
    const In* in_host() const noexcept { return host_block ? &host_block->in : nullptr; }
    const Out* out_host() const noexcept { return host_block ? &host_block->out : nullptr; }
    const In* in_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->in : nullptr;
    }
    Out* out_mapped_dev() noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
    const Out* out_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
};

enum class StepMetric : std::uint8_t { decode, spec, mega_graph, batch_tree };

struct StepLaunch {
    cuda::GraphCache<nn::StepKey>* graphs = nullptr;
    Stream stream = nullptr;
    void* scratch_ptr = nullptr;
    std::size_t scratch_bytes = 0;
    weights::Q8WorkspaceView q8_ws{};

    StepIoRef step_io{};
    moe::Spill* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int next_spill_settle_rows = 0;

    cuda::L2Persist* l2_persist = nullptr;
    Stream l2_aux_stream = nullptr;
    bool suspend_l2_window = false;

    bool allow_graph = true;
    bool graphs_enabled = true;
    StepMetric metric = StepMetric::decode;
    const char* fallback_note_tag = "decode_graph_fallback";
    const char* fallback_reason = "capture_fallback";
};

cuda::GraphOutcome run_graphed_step(StepLaunch& launch, const nn::StepKey& key,
                                    FunctionRef<void(nn::Ctx&)> emit_step);

struct StepRunConfig {
    Stream stream = nullptr;
    bool allow_graph = true;
    bool graphs_enabled = true;
    bool is_spec_metric = false;
    bool is_mega_graph = false;
    bool is_batch_tree = false;
    void* q8_workspace = nullptr;
    std::size_t q8_workspace_bytes = 0;
    KvResident* kv_resident = nullptr;
    moe::Spill* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int next_spill_settle_rows = 0;
    const char* fallback_note_tag = "decode_graph_fallback";
    const char* fallback_reason = "capture_fallback";
};

namespace detail {

struct StepGraphTelemetry {
    bool allow_graph = true;
    bool graphs_enabled = true;
    StepMetric metric = StepMetric::decode;
    const char* fallback_note_tag = "decode_graph_fallback";
    const char* fallback_reason = "capture_fallback";
};

void record_step_graph_outcome(const StepGraphTelemetry& telemetry, const cuda::GraphOutcome& replay,
                               bool used_graph);

template <class Cache, class Key, class EmitFn>
cuda::GraphOutcome dispatch_step_graph(Cache& cache, const Key& key, Stream stream,
                                       const StepGraphTelemetry& telemetry, EmitFn&& emit_body) {
    cuda::GraphOutcome replay{};
    const bool used_graph = telemetry.allow_graph && telemetry.graphs_enabled;
    if (used_graph) {
        replay = capture_or_replay(cache, key, stream, emit_body);
        if (replay.status == cuda::GraphReplay::fallback) {
            emit_body();
        }
    } else {
        emit_body();
    }
    record_step_graph_outcome(telemetry, replay, used_graph);
    return replay;
}

inline StepGraphTelemetry make_step_telemetry(const StepRunConfig& cfg) noexcept {
    StepMetric metric = StepMetric::decode;
    if (cfg.is_mega_graph) {
        metric = StepMetric::mega_graph;
    } else if (cfg.is_batch_tree) {
        metric = StepMetric::batch_tree;
    } else if (cfg.is_spec_metric) {
        metric = StepMetric::spec;
    }
    return StepGraphTelemetry{
        .allow_graph = cfg.allow_graph,
        .graphs_enabled = cfg.graphs_enabled,
        .metric = metric,
        .fallback_note_tag = cfg.fallback_note_tag,
        .fallback_reason = cfg.fallback_reason,
    };
}

}  // namespace detail

template <class Cache, class Key, class EmitFn>
cuda::GraphOutcome run_step_graph(Cache& cache, const Key& key, const StepRunConfig& cfg,
                                  EmitFn&& emit_body) {
    if (cfg.kv_resident != nullptr && cfg.kv_resident->is_active()) {
        cfg.kv_resident->wait_d2h_on_compute(cfg.stream);
    }
    moe::SpillWindow spill_window(cfg.spill_moe, cfg.stream, cfg.pending_spill_settle_rows);
    const cuda::GraphOutcome replay = detail::dispatch_step_graph(
        cache, key, cfg.stream, detail::make_step_telemetry(cfg), std::forward<EmitFn>(emit_body));
    spill_window.commit(cfg.next_spill_settle_rows);
    return replay;
}

template <class In, class Out, class Cache, class Key, class EmitFn>
cuda::GraphOutcome run_step_graph(Cache& cache, const Key& key, const StepRunConfig& cfg,
                                  StepIo<In, Out>& step_io, In* in_dev, const Out* out_dev,
                                  EmitFn&& emit_body) {
    if (cfg.kv_resident != nullptr && cfg.kv_resident->is_active()) {
        cfg.kv_resident->wait_d2h_on_compute(cfg.stream);
    }
    moe::SpillWindow spill_window(cfg.spill_moe, cfg.stream, cfg.pending_spill_settle_rows);
    step_io.stage_in(in_dev, cfg.stream);
    const cuda::GraphOutcome replay = detail::dispatch_step_graph(
        cache, key, cfg.stream, detail::make_step_telemetry(cfg), std::forward<EmitFn>(emit_body));
    step_io.stage_out(out_dev, cfg.stream);
    spill_window.commit(cfg.next_spill_settle_rows);
    return replay;
}

struct LmHeadEmitArgs {
    nn::HeadSamplePath path = nn::HeadSamplePath::dense_logits;
    bool prefill_last = false;
    int top_k = 1;
    const std::int32_t* active_rows_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    int capture_slots = 0;
    const nn::PrunedHead* pruned = nullptr;
    const std::int32_t* active_k_dev = nullptr;
    bool round_bf16_out = false;
    float* logits_dev = nullptr;
    std::int32_t* solo_ids_out = nullptr;
    float* solo_vals_out = nullptr;
    nn::SlotSampler* sampler = nullptr;
    const nn::BatchRequest* batch_req = nullptr;
    const kernels::TreeSpec* batch_slot_trees_dev = nullptr;
    bool apply_logit_modifiers = true;
};

void emit_lm_head(nn::Ctx& c, const nn::LmHead& head, nn::Tensor<__nv_bfloat16> final_h,
                  const LmHeadEmitArgs& args);

void attach_batch_taps(nn::BatchOut& res, bool record_taps, const void* dev_taps, int num_taps,
                       const void* dev_final_h, int hidden) noexcept;

struct GqaCommitTarget {
    kv::Format format = kv::Format::int8;
    int num_full_layers = 0;
    kernels::attn::GqaShape shape{};
    void* const* kv_k = nullptr;
    void* const* kv_v = nullptr;
    void* const* kv_aux = nullptr;
    void* const* kv_k_sink = nullptr;
    void* const* kv_v_sink = nullptr;
    void* const* kv_k_win = nullptr;
    void* const* kv_v_win = nullptr;
    void* const* seal_kv_stash = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t sink_slot_stride_bytes = 0;
    int64_t win_slot_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<GqaCommitTarget>);

struct BatchStepStage {
    nn::SlotSampler* sampler = nullptr;
    Stream stream = nullptr;
    int32_t* host_tokens_pinned = nullptr;
    int32_t* dev_tokens = nullptr;
    kernels::TreeSpec* host_trees_pinned = nullptr;
    kernels::TreeSpec* dev_trees = nullptr;
    const int32_t* const* dev_src_tokens_ptr = nullptr;
    const int32_t* dev_src_stride = nullptr;
    const kernels::TreeSpec* const* dev_src_trees_ptr = nullptr;
    const int8_t* dev_src_slot_idx = nullptr;
    int max_tree_nodes = kernels::k_max_tree_nodes;
};
static_assert(std::is_trivially_copyable_v<BatchStepStage>);

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream);

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream);

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage);

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage);

nn::BatchOut finalize_batch_step(const BatchStepPlan& plan, nn::SlotSampler& sampler,
                                 nn::HeadSamplePath head_path, const int32_t* argmax_dev,
                                 const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                                 float* logits_dev, int64_t logits_stride_elems, bool has_modifiers,
                                 const kernels::TreeSpec* slot_trees_dev, Stream stream);

class ModelVerify : public spec::VerifyModel {
  public:
    explicit ModelVerify(Model& model, const std::vector<int32_t>* slot0_pages = nullptr) noexcept
        : model_(model), slot0_pages_(slot0_pages) {}

    int max_ctx_tokens() const noexcept override;
    bool prefill_forced(std::span<const int32_t> tokens, int start_pos, bool record_taps,
                        CancelToken cancel, spec::Drafter* drafter,
                        const float** last_logits_dev_out = nullptr) override;
    const float* decode_logits(int32_t token, int pos) override;

  private:
    Model& model_;
    const std::vector<int32_t>* slot0_pages_ = nullptr;
};

}  // namespace seppia::models
