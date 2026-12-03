#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/perf.h"
#include "kernels/control/control.h"
#include "model/cuda/data.h"
#include "model/cuda/runtime.h"
#include "model/cuda/vision.h"
#include "model/cuda/workspace.h"
#include "draft/cuda/dspark.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::model {
namespace {

namespace ctrl = kernels::control;

}  // namespace

Runtime::Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan,
                 std::unique_ptr<Weights> preloaded_weights)
    : cfg_(cfg), edit_(std::move(edit_plan)) {
    if (cfg_.cap_ctx_tokens < 16) {
        throw std::invalid_argument("Runtime: cap_ctx_tokens must be at least 16");
    }
    if (cfg_.max_ctx_tokens < 16 || cfg_.max_ctx_tokens > cfg_.cap_ctx_tokens) {
        throw std::invalid_argument("Runtime: max_ctx_tokens out of [16, cap_ctx_tokens]");
    }

    stream_ = cuda::OwnedStream::create();
    capture_stream_ = cuda::OwnedStream::create();

    if (preloaded_weights != nullptr) {
        weights_ = std::move(preloaded_weights);
    } else {
        weights_ = load_weights(cfg_.model_path, cfg_.policy, stream_.get());
    }
    resolved_policy_ = weights_->resolved_policy;
    model_hash_ = weights_->model_hash;

    if (cfg_.profile.has_vision) {
        if (cfg_.vision_path.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*cfg_.vision_path, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        } else if (has_vision_weights(cfg_.model_path)) {
            vision_ = std::make_unique<VisionEncoder>(cfg_.model_path, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        }
    }

    state_ = make_state(cfg_.cap_ctx_tokens, cfg_.profile.precision.kv, stream_.get());
    ws_ = Workspace::create(cfg_.facts, cfg_.profile, *weights_, *state_, cfg_.enable_spec,
                            stream_.get());
    decoder_ = std::make_unique<Decoder>(*weights_, edit_, *state_, *ws_, cfg_.facts,
                                         cfg_.profile.precision.paths, stream_.get());

    auto mapped = cuda::try_map(sizeof(MappedControlBlock));
    if (!mapped) throw std::runtime_error("Runtime: failed to map host control block");
    chain_host_ = std::move(*mapped);
    std::memset(chain_host_.data(), 0, sizeof(MappedControlBlock));

    chain_done_[0] = cuda::Event::create();
    chain_done_[1] = cuda::Event::create();

    width_enabled_ = {true, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec};
    step_has_history_ = {false, true, true, true};
    if (cfg_.enable_spec) {
        verify_widths_.assign(k_verify_widths.begin(), k_verify_widths.end());
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(cfg_.use_cuda_graphs, "disabled by config", false);
    ps.l2_hints.hit(paths.l2_hints == gpu::L2HintMode::evict_first,
                    cfg_.facts.has_l2_evict_first ? "disabled by profile" : "requires sm_89+",
                    false);
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                            "heuristic cuBLASLt", false);
    ps.sliding_l2_split.hit(paths.sliding_prefill == gpu::SlidingPrefillPath::split_1024_l2,
                            "whole chunk", false);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a, "bf16 dequant MMA", false);

    cuda::sync_setup(stream_.get());
}

Runtime::~Runtime() {
    cuda::drain_teardown(stream_.get());
    verify_switch_graph_.reset();
    greedy_step1_graph_.reset();
    for (cuda::Graph& g : step_graphs_) g.reset();
    if (ws_ != nullptr) ws_->greedy_accept_graph.reset();
    pruned_unembed_.reset();
    decoder_.reset();
    ws_.reset();
    state_.reset();
    vision_.reset();
    weights_.reset();
}

bool Runtime::has_width(int m) const noexcept {
    const int slot = width_slot(m);
    return slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)];
}

std::span<const int> Runtime::verify_widths() const noexcept { return verify_widths_; }

draft::SharedWeights Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = weights_->embed_norm;
        sw.unembed = weights_->unembed;
    }
    return sw;
}

void Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    if (state_ != nullptr && state_->max_ctx_tokens > 0) {
        finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    }
}

void Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cfg_.cap_ctx_tokens,
                 "Runtime::finalize_ctx_and_graphs: fitted_ctx_tokens out of range");
    cfg_.max_ctx_tokens = fitted_ctx_tokens;
    if (pruned_unembed_.ready && fitted_ctx_tokens > state_->max_ctx_tokens) {
        pruned_unembed_.reset();
    }
    state_->map_ctx(fitted_ctx_tokens, stream_.get());
    ws_->reset_counters(stream_.get());
    model::reset_state(*state_, stream_.get());

    if (cfg_.use_pruned_unembed && !pruned_unembed_.ready &&
        weights_->unembed.data != nullptr && weights_->unembed.row_map == nullptr &&
        weights_->unembed.cols == kernels::head::pruned::k_hidden &&
        (weights_->unembed.format == weights::DenseFormat::int8 ||
         weights_->unembed.format == weights::DenseFormat::fp8 ||
         weights_->unembed.format == weights::DenseFormat::bf16)) {
        const int rows = std::min(weights_->unembed.rows, k_vocab_unpadded);
        const std::size_t idx_bytes =
            kernels::head::pruned::index_bytes(rows, k_hidden).total_bytes;
        const std::size_t ws_bytes =
            kernels::head::pruned::workspace_bytes(kernels::head::pruned::k_max_rows, rows);
        constexpr std::size_t k_pruned_headroom_bytes = std::size_t{128} << 20;
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (idx_bytes > 0 && ws_bytes > 0 &&
            free_bytes >= idx_bytes + ws_bytes + k_pruned_headroom_bytes) {
            pruned_unembed_.index_buf = cuda::DeviceBuffer(idx_bytes);
            pruned_unembed_.ws_buf = cuda::DeviceBuffer(ws_bytes);
            pruned_unembed_.index = kernels::head::pruned::bind_index(
                pruned_unembed_.index_buf.data(), idx_bytes, rows, k_hidden);
            pruned_unembed_.ws = kernels::head::pruned::Workspace{
                pruned_unembed_.ws_buf.data(), ws_bytes};
            pruned_unembed_.unpadded_weights = weights_->unembed;
            pruned_unembed_.unpadded_weights.rows = rows;
            kernels::head::pruned::build(pruned_unembed_.unpadded_weights,
                                         pruned_unembed_.index, stream_.get());
            pruned_unembed_.ready = true;
        }
    }

    verify_switch_graph_.reset();
    has_verify_switch_ = false;
    greedy_step1_graph_.reset();
    ws_->greedy_accept_graph.reset();
    ws_->has_greedy_accept_graph = false;
    if (decoder_ != nullptr) decoder_->tree_spec().reset_graphs();
    for (cuda::Graph& g : step_graphs_) g.reset();

    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());

    if (!cfg_.use_cuda_graphs) {
        perf::state().decode_graph.hit(false, "disabled by config", false);
        if (cfg_.enable_spec) perf::state().spec_graph.hit(false, "disabled by config", false);
        cuda::sync_setup(stream_.get());
        return;
    }

    const std::array<int32_t, 8> zero_toks{};
    for (int slot = 0; slot < 4; ++slot) {
        const auto su = static_cast<std::size_t>(slot);
        if (!width_enabled_[su]) continue;
        const int m = k_decode_widths[su];
        const bool hist = step_has_history_[su];
        const Buffers& buf = ws_->buffers(m);

        ctrl::set_step_inputs(zero_toks.data(), m, 0, ws_->token_dev, ws_->pos_dev, stream_.get());
        for (int warm = 0; warm < 2; ++warm) {
            decoder_->decode(buf, ws_->pos_dev, hist, record_taps, stream_.get());
        }
        if (pruned_unembed_.ready) {
            kernels::head::pruned::argmax(buf.xf, m, pruned_unembed_.unpadded_weights,
                                          pruned_unembed_.index, ws_->sampled_dev,
                                          pruned_unembed_.ws, stream_.get());
        }
        cuda::sync_setup(stream_.get());

        step_graphs_[su].capture(stream_.get(), [&] {
            decoder_->decode(buf, ws_->pos_dev, hist, record_taps, stream_.get());
        });
        step_graphs_[su].instantiate(stream_.get());

        if (slot == 0 && pruned_unembed_.ready) {
            greedy_step1_graph_.capture(stream_.get(), [&] {
                decoder_->decode(buf, ws_->pos_dev, hist, record_taps, stream_.get(), nullptr,
                                 nullptr, false);
                kernels::head::pruned::argmax(buf.xf, 1, pruned_unembed_.unpadded_weights,
                                              pruned_unembed_.index, ws_->sampled_dev,
                                              pruned_unembed_.ws, stream_.get());
            });
            greedy_step1_graph_.instantiate(stream_.get());
        }

        model::reset_state(*state_, stream_.get());
        ws_->reset_counters(stream_.get());
        cuda::sync_setup(stream_.get());
    }
    perf::state().decode_graph.hit(true);

    if (cfg_.enable_spec) {
#if CUDART_VERSION >= 12080
        const bool coop_blocks =
            (cfg_.profile.precision.paths.gates_router == gpu::GatesRouterPath::coop_grid);
        const bool has_cond = cfg_.facts.has_graph_conditionals;
        const bool has_draft = (drafter_ != nullptr);
        if (has_cond && !coop_blocks && has_draft) {
            const draft::Proposal fixed_prop = drafter_->proposal_buffers();
            if (fixed_prop.tokens_dev != nullptr && fixed_prop.max_tokens >= 1) {
                SEPPIA_CHECK(!verify_widths_.empty(), "graphs: empty verify_widths");
                const ctrl::Widths widths = pack_verify_widths(verify_widths_);
                const int max_d =
                    std::min(fixed_prop.max_tokens, ctrl::k_max_draft_tokens);
                auto* mapped_dev = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
                verify_switch_graph_ = cuda::Graph::capture_switch(
                    capture_stream_.get(), stream_.get(), widths.n,
                    [&](Stream s, cuda::Graph::ConditionalHandle h) {
                        ctrl::verify_select(fixed_prop.confidences_dev, fixed_prop.tokens_dev,
                                            fixed_prop.count_dev, max_d, k_default_spec_threshold,
                                            widths, ws_->token_dev, &mapped_dev->selected_width,
                                            static_cast<ctrl::ConditionalHandle>(h), s);
                    },
                    [&](Stream s, int branch_idx) {
                        const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                        ctrl::verify_save(state_->control_ptrs(), ws_->backup, ws_->pos_dev, 0, m,
                                          s);
                        decoder_->decode(ws_->buffers(m), ws_->pos_dev, true, record_taps, s,
                                         nullptr, nullptr, false);
                    });
                has_verify_switch_ = true;
                perf::state().spec_graph.hit(true);

                if ((drafter_->kind() == draft::Kind::dspark ||
                     drafter_->kind() == draft::Kind::hybrid) &&
                    has_width(2) && has_width(4) && has_width(8) &&
                    decoder_->tree_spec().record_host.data() != nullptr) {
                    auto* dspark = static_cast<draft::DeviceDrafter*>(drafter_);
                    const auto* tprop = dspark->tree_proposal_dev();
                    if (tprop != nullptr) {
                        for (int wm : {4, 8}) {
                            ctrl::set_step_inputs(zero_toks.data(), wm, 0, ws_->token_dev,
                                                  ws_->pos_dev, stream_.get());
                            decoder_->decode(ws_->buffers(wm), ws_->pos_dev, true, record_taps,
                                             stream_.get(), tprop->mask, tprop->pos_delta);
                        }
                        model::reset_state(*state_, stream_.get());
                        ws_->reset_counters(stream_.get());
                        cuda::sync_setup(stream_.get());

                        auto& ts = decoder_->tree_spec();
                        ts.verify_graph = cuda::Graph::capture_switch(
                            capture_stream_.get(), stream_.get(), 5,
                            [&](Stream s, cuda::Graph::ConditionalHandle h) {
                                kernels::draft::tree_verify_select(
                                    tprop, ws_->token_dev, &mapped_dev->selected_width,
                                    ts.branch_dev(), static_cast<uint64_t>(h), s);
                            },
                            [&](Stream s, int br) {
                                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                                const bool tree = (br >= 3);
                                ctrl::verify_save(state_->control_ptrs(), ws_->backup, ws_->pos_dev,
                                                  0, bm, s);
                                decoder_->decode(ws_->buffers(bm), ws_->pos_dev, true, record_taps,
                                                 s, tree ? tprop->mask : nullptr,
                                                 tree ? tprop->pos_delta : nullptr, false);
                            });
                        ts.verify_ready = true;
                        ts.bound_prop = tprop;
                    }
                }
            } else {
                perf::state().spec_graph.hit(false, "drafter has no fixed proposal buffer", false);
            }
        } else {
            const char* reason = !has_cond    ? "requires CUDA 12.8 graph conditionals"
                                 : coop_blocks ? "coop_grid incompatible with SWITCH"
                                               : "drafter not bound";
            perf::state().spec_graph.hit(false, reason, false);
        }
#else
        perf::state().spec_graph.hit(false, "built without CUDA 12.8 headers", false);
#endif
    }

    model::reset_state(*state_, stream_.get());
    ws_->reset_counters(stream_.get());
    cuda::sync_setup(stream_.get());
}

void Runtime::reset_state() {
    model::reset_state(*state_, stream_.get());
    ws_->reset_counters(stream_.get());
}

void Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(has_width(m), "Runtime::set_inputs: width not enabled");
    ctrl::set_step_inputs(tokens.data(), m, position, ws_->token_dev, ws_->pos_dev, stream_.get());
}

const float* Runtime::run_step(int m) {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    if (!cfg_.use_cuda_graphs) return run_step_eager(m);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Runtime::run_step: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    SEPPIA_CHECK(step_graphs_[su].is_ready(), "Runtime::run_step: decode graph not captured");
    step_graphs_[su].launch(stream_.get());
    return ws_->buffers(m).logits;
}

const float* Runtime::run_step_eager(int m) {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Runtime::run_step_eager: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    decoder_->decode(ws_->buffers(m), ws_->pos_dev, step_has_history_[su], record_taps,
                     stream_.get());
    return ws_->buffers(m).logits;
}

void Runtime::run_greedy_step1() {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    if (cfg_.use_cuda_graphs && greedy_step1_graph_.is_ready()) {
        greedy_step1_graph_.launch(stream_.get());
        return;
    }
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    const Buffers& buf1 = ws_->buffers(1);
    decoder_->decode(buf1, ws_->pos_dev, false, record_taps, stream_.get(), nullptr, nullptr,
                     false);
    kernels::head::pruned::argmax(buf1.xf, 1, pruned_unembed_.unpadded_weights,
                                  pruned_unembed_.index, ws_->sampled_dev, pruned_unembed_.ws,
                                  stream_.get());
}

const float* Runtime::decode_logits(int32_t token, int position) {
    const int32_t tok[1] = {token};
    set_inputs(tok, position);
    return run_step(1);
}

PrefillResult Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    return run_prefill(*weights_, edit_, *state_, *ws_, cfg_.facts, cfg_.profile, vision_.get(),
                       req, drafter != nullptr ? drafter : drafter_, stream_.get());
}

std::size_t Runtime::checkpoint_bytes() const noexcept {
    return state_ != nullptr ? state_->checkpoint_bytes() : 0;
}

std::size_t Runtime::full_rows_bytes(int tokens) const noexcept {
    if (state_ == nullptr || tokens < 0 || tokens > state_->max_ctx_tokens) return 0;
    return kv::total_bytes(state_->kv_format, tokens);
}

void Runtime::save_device_checkpoint() {
    const CheckpointSlice& ckpt = ws_->borrow_checkpoint();
    state_->save_checkpoint(ckpt.ptr, stream_.get());
}

void Runtime::restore_device_checkpoint() {
    const CheckpointSlice& ckpt = ws_->borrow_checkpoint();
    state_->restore_checkpoint(ckpt.ptr, stream_.get());
}

std::vector<ConstDeviceSpan> Runtime::park_read_spans(int tokens) const {
    return state_->park_read_spans(ws_->borrow_checkpoint().ptr, tokens);
}

std::vector<DeviceSpan> Runtime::park_write_spans(int tokens) {
    return state_->park_write_spans(ws_->borrow_checkpoint().ptr, tokens);
}

const float* Runtime::checkpoint_logits_dev() const noexcept {
    return ws_ != nullptr ? ws_->checkpoint_logits_dev : nullptr;
}

void Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr, "Runtime::copy_logits_to_host: null logits_dev");
    SEPPIA_CHECK(out_host.size() <= static_cast<std::size_t>(k_logits_stride),
                 "Runtime::copy_logits_to_host: out_host exceeds vocab stride");
    if (out_host.empty()) return;
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::model
