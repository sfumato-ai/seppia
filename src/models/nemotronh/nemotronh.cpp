#include "models/nemotronh/nemotronh.h"

#include "core/cuda_check.h"
#include "core/log.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/nemotronh/internal.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::nemotronh {

Runtime::Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg), edit_plan_(std::move(edit_plan)), stream_(cuda::OwnedStream::create()),
      ctx_tokens_(cfg.max_ctx_tokens), chunk_(chunk_size(cfg.profile.prefill_chunk_tokens)) {
    if (edit_plan_.is_active() || !cfg.loras.empty() || (cfg.memory_plan.has_spilled_experts &&
        cfg.memory_plan.resolved_spill_mode != SpillMode::gpu) ||
        cfg.profile.is_embed_host ||
        ctx_tokens_ <= 0 || ctx_tokens_ > k_max_ctx ||
        !supports_kv(kv_format())) {
        throw std::invalid_argument("nemotronh: incompatible model plan");
    }
    cfg_.policy = weights::resolve(weights::DenseFormat::exl3, false, {}, cfg_.model);
    std::ranges::fill(cfg_.policy.w13_expert, weights::ExpertFormat::exl3);
    std::ranges::fill(cfg_.policy.w2_expert, weights::ExpertFormat::exl3);
    load_weights();
    inputs_ = cuda::DeviceBuffer(k_verify_rows * sizeof(int64_t) +
                                 std::max(k_verify_rows, chunk_) * sizeof(int32_t));
    if (cfg_.enable_spec) {
        if (cfg_.profile.drafter != draft::Kind::suffix) {
            if (head_.tile_words != 64) throw std::invalid_argument("nemotronh: expected 8-bit draft head");
            taps_ = cuda::DeviceBuffer(tap_bytes(chunk_));
        }
        pre_round_ = cuda::DeviceBuffer(k_recurrent_bytes);
        projections_ = cuda::DeviceBuffer(k_replay_bytes);
        verified_ = cuda::DeviceBuffer(k_verify_rows * k_logits_bytes);
        accept_ = cuda::DeviceBuffer(sizeof(kernels::head::AcceptResult));
        std::string pin_error;
        auto outcome = cuda::try_pin(256, os::host_pin_headroom_bytes(), &pin_error);
        if (!outcome) {
            throw std::runtime_error("nemotronh: cannot pin DFlash2 result staging: " +
                                     pin_error);
        }
        result_ = std::move(*outcome);
    }
    staged_ = cuda::Event::create();
    pages_staged_ = cuda::Event::create();
    nn::Ctx pre = nn::Ctx::measure();
    forward(pre, chunk_, true);
    nn::Ctx dec = nn::Ctx::measure();
    forward(dec, 1, true);
    if (cfg_.enable_spec) forward(dec, k_verify_rows, true, true);
    const std::size_t scratch_bytes = std::max(pre.peak_bytes, dec.peak_bytes);
    if (scratch_bytes > stage_bytes_ + scratch_bound(chunk_)) {
        throw std::runtime_error("nemotronh: measured workspace exceeds the planned size");
    }
    scratch_.resize(scratch_bytes);
    active_ = cuda::DeviceBuffer(k_slot_bytes);
    auto* data = static_cast<std::byte*>(active_.data());
    for (auto& state : states_) {
        state.history = reinterpret_cast<Bf*>(data);
        data += k_mamba_history_elems * sizeof(Bf);
        state.temporal = reinterpret_cast<float*>(data);
        data += k_mamba_temporal_elems * sizeof(float);
    }
    sampler_.init(k_vocab, 1, 1, stream());
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs, false, true);
}

Runtime::~Runtime() {
    cuda::drain_teardown(stream());
    graphs_.clear(stream());
    if (!spill_.spilled_layers) return;
    kernels::moe::cache::Stats total{};
    for (const auto& l : layers_) {
        if (!l.experts.is_backed()) continue;
        kernels::moe::cache::Stats count{};
        if (cudaMemcpyAsync(&count, l.experts.stats, sizeof(count), cudaMemcpyDeviceToHost,
                            stream()) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream());
        total.hits += count.hits;
        total.misses += count.misses;
    }
    try {
        log::info("nemotronh: expert_cache_hits=" + std::to_string(total.hits) +
                  " expert_cache_misses=" + std::to_string(total.misses));
    } catch (...) {
    }
}

std::span<const int> Runtime::verify_widths() const noexcept {
    static constexpr int widths[]{1};
    return widths;
}

draft::SharedWeights Runtime::shared_drafter_weights() const noexcept {
    return {
        .embed = {.data = embed_, .rows = k_vocab, .cols = k_hidden},
        .unembed = {.data = head_.trellis, .scales = head_.suh, .zeros = head_.svh,
                    .rows = k_vocab, .cols = k_hidden, .group_elems = 128,
                    .format = weights::DenseFormat::exl3, .exl3_bits = 8,
                    .exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mul1)},
        .valid_vocab_size = k_vocab,
    };
}

void Runtime::bind_drafter(draft::Drafter* drafter) {
    if (drafter && (!cfg_.enable_spec || drafter->kind() != cfg_.profile.drafter ||
                    drafter->max_tokens() < 1 || drafter->max_tokens() >= k_verify_rows ||
                    drafter->has_taps() != static_cast<bool>(taps_))) {
        throw std::invalid_argument("nemotronh: incompatible linear drafter");
    }
    if (drafter && drafter->has_taps()) {
        const auto ring = drafter->checkpoint_read_spans();
        if (!std::ranges::equal(drafter->requested_tap_layers(), k_tap_layers) ||
            ring.size() != 1 || !ring.front().ptr || ring.front().rows != 1 ||
            !ring.front().row_bytes) {
            throw std::invalid_argument("nemotronh: incompatible DFlash2 runtime");
        }
        ring_bytes_ = ring.front().row_bytes;
        drafter->set_tree_config({});
        drafter->save_checkpoint(stream());
    }
    if (!drafter) pending_restore_.clear();
    drafter_ = drafter;
}

const float* Runtime::step(int rows, bool want_logits, bool graph) {
    if (rows != pending_rows_ || rows <= 0) {
        throw std::invalid_argument("nemotronh: input row count mismatch");
    }
    restore_draft();
    const auto body = [&] {
        auto ctx = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream());
        forward(ctx, rows, want_logits);
    };
    const bool can_capture = graph && cfg_.use_cuda_graphs && rows == 1 && want_logits;
    if (can_capture && warmed_) {
        const auto status = model::capture_or_replay(graphs_, rows, stream(), body);
        if (status.status == model::GraphReplay::fallback) {
            const char* const reason =
                status.error ? status.error : "nemotronh: decode graph capture failed";
            perf::state().note("decode_graph_fallback", reason);
            model::record_graph_result(perf::state().decode_graph, status, reason);
            body();
        } else {
            model::record_graph_result(perf::state().decode_graph, status);
        }
    } else {
        body();
        if (rows == 1 && want_logits) {
            warmed_ = true;
            if (!cfg_.use_cuda_graphs) perf::state().decode_graph.record_off("disabled by config");
        }
    }
    position_ += rows;
    pending_rows_ = 0;
    return want_logits ? logits() : nullptr;
}

const float* Runtime::run_step(int m) {
    if (!has_width(m)) throw std::invalid_argument("nemotronh: expected one logits row");
    return step(1, true, true);
}

const float* Runtime::run_step_eager(int m) {
    if (!has_width(m)) throw std::invalid_argument("nemotronh: expected one logits row");
    return step(1, true, false);
}

const float* Runtime::decode_logits(int32_t token, int position) {
    set_inputs({&token, 1}, position);
    return run_step(1);
}

PrefillResult Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    if (req.slot_id != 0 || (drafter && drafter != drafter_) || (req.record_taps && !drafter) ||
        !req.images.empty() || req.start_pos < 0 || req.start_pos != position_ ||
        req.tokens.size() > static_cast<std::size_t>(ctx_tokens_ - position_)) {
        throw std::invalid_argument("nemotronh: invalid prefill or discontinuous state");
    }
    restore_draft();
    if (!req.page_ids.empty()) set_slot_pages(0, req.page_ids);
    PrefillResult result{};
    const int total = static_cast<int>(req.tokens.size());
    while (result.processed_tokens < total) {
        if (req.cancel.is_requested()) {
            result.cancelled = true;
            break;
        }
        const int n = std::min(chunk_, total - result.processed_tokens);
        stage_inputs(req.tokens.subspan(result.processed_tokens, n), position_, chunk_);
        const bool last = result.processed_tokens + n == total;
        const auto* output = step(n, last && (req.wants_logits || checkpoints_), false);
        if (drafter) {
            drafter->note_prompt(req.tokens.subspan(result.processed_tokens, n),
                                 taps(), position_ - n, stream());
        }
        if (req.wants_logits) result.last_logits_dev = output;
        result.processed_tokens += n;
    }
    return result;
}

void Runtime::check_staging() const {
    if (stage_failed_.load(std::memory_order_acquire)) {
        throw std::runtime_error("nemotronh: invalid expert window request");
    }
}

void Runtime::run_greedy_step1() {
    throw std::logic_error("nemotronh: no internal speculative greedy step");
}

void Runtime::copy_logits_to_host(const float* src, std::span<float> dst) const {
    if (dst.size() != k_vocab || src == nullptr) {
        throw std::invalid_argument("nemotronh: expected one full logits row");
    }
    CUDA_CHECK(cudaMemcpyAsync(dst.data(), src, k_logits_bytes, cudaMemcpyDeviceToHost, stream()));
    cuda::sync_download(stream());
    check_staging();
}

void register_family() {  // dead-wiring-ok: generated runtime registration
    register_factory(ArchFamily::nemotronh,
                     [](const RuntimeConfig& cfg, edit::Plan edit_plan)
                         -> std::unique_ptr<ModelRuntime> {
                         return std::make_unique<Runtime>(cfg, std::move(edit_plan));
                     });
}

}  // namespace seppia::models::nemotronh
