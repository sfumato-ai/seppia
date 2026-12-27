#include "models/qwen35/qwen35.h"
#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/common/vision/layout.h"
#include "models/common/vram_reclaim.h"
#include "kernels/dense/dense.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen35Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    std::vector<const kernels::moe::cache::Stats*> stat_ptrs;
    stat_ptrs.reserve(w.layers.size());
    for (const LayerWeights& lw : w.layers) {
        if (lw.moe.cache.is_backed()) stat_ptrs.push_back(lw.moe.cache.stats);
    }
    model::report_moe_cache_stats("qwen35", stat_ptrs, stream);
}

struct EncodedImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

}  // namespace

void register_family() { register_factory(ArchFamily::qwen35, &make_runtime); }

Qwen35Runtime::Qwen35Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen35_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument("qwen35: --ablate is not supported on Qwen3.5 models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen35: attention-branch steering is not supported on Qwen3.5 models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument("qwen35: --ablate is not supported on Qwen3.5 models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "qwen35: only pre-scaled GGUF control vectors are supported");
            }
        }
    }
    state_->kv_fmt = require_kv_format(cfg_.profile.precision.kv);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->draft_bg_stream = cuda::OwnedStream::create(false);
    state_->draft_fork_event = cuda::Event::create();
    state_->draft_join_event = cuda::Event::create();
    state_->ev_in_consumed = cuda::Event::create();
    state_->ev_flush_gdn_h2d_done = cuda::Event::create();
    state_->ev_prefill_tok_done[0] = cuda::Event::create();
    state_->ev_prefill_tok_done[1] = cuda::Event::create();
    state_->q8_workspace = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
    kernels::dense::init_q8_workspace(state_->q8_workspace.data(), state_->q8_workspace.bytes(),
                                      stream_.get());
    state_->num_full = full_layer_count(model_);
    state_->num_gdn = gdn_layer_count(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    weights_->moe_cache.bind_dispatch_change(
        [this](bool direct, bool trim_inactive) { bind_expert_dispatch(direct, trim_inactive); });
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->vmm_reservoir);
    }

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        if (cfg_.vision_path) {
            vision_ = std::make_unique<vision::VitMergerEncoder>(
                *cfg_.vision_path, cfg_.facts, cfg_.profile.precision.paths,
                cfg_.profile.precision.vision, stream_.get(),
                cfg_.vision_mode == gpu::VisionMode::resident,
                vision::VitMergerConfig::standard_27l(), cfg_.vision_layout);
        } else if (cfg_.is_vision_explicit) {
            throw std::invalid_argument(
                "qwen35: explicit vision mode requested without vision weights");
        }
    }

    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, has_s8tc_moe, true);
}

Qwen35Runtime::~Qwen35Runtime() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    clear_all_graphs();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (state_ && state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    if (state_) state_->l2_persist_partition.reset();
    if (state_ && state_->step_in_in_flight && state_->ev_in_consumed) {
        cuda::drain_teardown(state_->ev_in_consumed);
        state_->step_in_in_flight = false;
    }
    if (state_ && state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
        cuda::drain_teardown(state_->ev_flush_gdn_h2d_done);
        state_->flush_gdn_h2d_in_flight = false;
    }
    if (state_) {
        for (std::size_t i = 0; i < state_->ev_prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i] && state_->ev_prefill_tok_done[i]) {
                cuda::drain_teardown(state_->ev_prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
    }
    if (state_ && state_->draft_bg_stream) cuda::drain_teardown(state_->draft_bg_stream.get());
    if (state_ && state_->aux_stream) cuda::drain_teardown(state_->aux_stream.get());
    if (stream_) cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

bool Qwen35Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Qwen35Runtime::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    return model::summarize_spill_stats(weights_->moe_cache, weights_->spill_moe.get(),
                                        cfg_.memory_plan);
}

draft::SharedWeights Qwen35Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.image_placeholder_token_id = model_.ple_image_token_id;
        sw.embed_on_host = weights_->embed_on_host;
    }
    if (state_ != nullptr) {
        sw.q8_workspace_dev = state_->q8_workspace.data();
        sw.q8_workspace_bytes = state_->q8_workspace.bytes();
    }
    return sw;
}

std::unique_ptr<draft::Drafter> Qwen35Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen35Runtime::bind_drafter(draft::Drafter* drafter) {
    flush_pending_gdn_if_needed(stream_.get());
    drafter_ = drafter;
    clear_all_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_final_h_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_final_h_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen35::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen35::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
        ensure_taps_capacity(std::max(k_max_step_rows, state_->batch_logits_rows), num_taps_);
    }
}

int Qwen35Runtime::prefill_chunk_cap() const noexcept {
    if (state_ != nullptr && state_->prefill_chunk_cap > 0) {
        return state_->prefill_chunk_cap;
    }
    const int planned = cfg_.memory_plan.pool.prefill_chunk_tokens > 0
                            ? cfg_.memory_plan.pool.prefill_chunk_tokens
                            : cfg_.profile.prefill_chunk_tokens;
    const int requested = planned > 0 ? planned : 2048;
    return std::max(1, std::min(requested, std::max(1, max_ctx_tokens())));
}

bool Qwen35Runtime::can_overlap_draft_ctx_proj(int rows) const noexcept {
    if (drafter_ == nullptr || num_taps_ <= 0 || !state_ || !state_->draft_bg_stream) return false;
    const int last_tap = drafter_->last_tap_layer();
    return last_tap >= 0 && last_tap + 1 < model_.num_layers &&
           drafter_->supports_bg_context_proj(rows);
}

uint8_t Qwen35Runtime::current_step_flags(bool paged, bool has_mods, bool has_mask,
                                          bool draft_ctx_proj) const noexcept {
    uint8_t f = 0;
    if (paged) f |= k_step_flag_paged;
    if (edit_plan_.is_active()) f |= k_step_flag_cvec_steer;
    if (has_mods) f |= k_step_flag_has_modifiers;
    if (has_mask) f |= k_step_flag_has_bitmask;
    if (draft_ctx_proj) f |= k_step_flag_draft_ctx_proj;
    return f;
}

void Qwen35Runtime::clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }

void Qwen35Runtime::set_l2_window_suspended(bool suspend) noexcept {
    if (!state_ || state_->l2_persist_window_bytes == 0 ||
        state_->l2_window_suspended == suspend) {
        return;
    }
    if (suspend) {
        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    } else {
        (void)cuda::apply_l2_access_window(stream_.get(), state_->l2_persist_spec);
        if (state_->aux_stream) {
            (void)cuda::apply_l2_access_window(state_->aux_stream.get(), state_->l2_persist_spec);
        }
    }
    state_->l2_window_suspended = suspend;
}

void Qwen35Runtime::ensure_pool_initialized() {
    if (state_->batch_pool_initialized) return;
    const int pt = kernels::attn::k_kv_page_tokens;
    const int pages = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), pt);
    PoolConfig pool{};
    pool.max_slots = 1;
    pool.reserved_kv_pages = pages;
    pool.initial_kv_pages = pages;
    init_batch_pool(pool);
}

void Qwen35Runtime::ensure_taps_capacity(int rows, int slots) {
    if (rows <= 0 || slots <= 0) return;
    if (rows <= state_->taps_capacity_rows && slots <= state_->taps_capacity_slots &&
        state_->dev_taps != nullptr) {
        return;
    }
    const int new_rows = std::max(rows, state_->taps_capacity_rows);
    const int new_slots = std::max(slots, state_->taps_capacity_slots);
    const std::size_t bytes =
        static_cast<std::size_t>(new_rows) * static_cast<std::size_t>(new_slots) *
        static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    clear_all_graphs();
    state_->taps_arena.resize(math::align_up(bytes, model::k_align_bytes), stream_.get());
    state_->dev_taps = reinterpret_cast<uint16_t*>(state_->taps_arena.data());
    state_->taps_capacity_rows = new_rows;
    state_->taps_capacity_slots = new_slots;
}

void Qwen35Runtime::wait_step_in_consumed() {
    if (!state_->step_in_in_flight) return;
    cuda::sync_stage(state_->ev_in_consumed);
    state_->step_in_in_flight = false;
}

void Qwen35Runtime::stage_step_in(const StepInDev& in, Stream stream) {
    *state_->step_io.in_host() = in;
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_step_in, state_->step_io.in_host(), sizeof(StepInDev),
                               cudaMemcpyHostToDevice, stream));
    state_->ev_in_consumed.record(stream);
    state_->step_in_in_flight = true;
}

void Qwen35Runtime::stage_embed_if_host(std::span<const int32_t> tokens, Stream stream) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const std::size_t row_b = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const int32_t tid = std::clamp(tokens[i], 0, model_.vocab_size - 1);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + i * static_cast<std::size_t>(model_.hidden),
            base + static_cast<std::size_t>(tid) * row_b, row_b, cudaMemcpyHostToDevice, stream));
    }
}

model::GraphCaptureResult Qwen35Runtime::run_step_graph(const StepGraphKey& key, bool allow_graph,
                                                        const BatchStepSlots* bs,
                                                        const BatchRequest* sample_req) {
    if (state_->l2_persist_window_bytes > 0) {
        const int active_slots = (bs != nullptr && bs->bucket_slots > 1) ? bs->bucket_slots : 1;
        const std::size_t per_slot_gdn_bytes =
            (static_cast<std::size_t>(state_->gdn_rec_slot_stride_elems) +
             static_cast<std::size_t>(state_->num_gdn) *
                 static_cast<std::size_t>(state_->gdn_conv_slot_stride_elems)) *
            sizeof(float);
        const bool suspend_l2 = active_slots > 1 &&
                                static_cast<std::size_t>(active_slots) * per_slot_gdn_bytes * 10u >
                                    cfg_.facts.l2_bytes * 9u;
        set_l2_window_suspended(suspend_l2);
    }
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->begin_window(stream);
    }
    auto emit = [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        forward_step(c, key, bs);
    };

    const bool is_spec_metric =
        (key.mode == StepKind::solo_verify_only || key.mode == StepKind::solo_drafter_mega ||
         (key.mode == StepKind::batch_verify && sample_req != nullptr &&
          sample_req->is_spec_verify()));
    auto& metric = is_spec_metric ? perf::state().spec_graph : perf::state().decode_graph;

    const bool use_graph = graphs_enabled_ && allow_graph;
    if (!use_graph) {
        if (!graphs_enabled_) metric.hit(false, "disabled by config", false);
        const char* const off_reason = graphs_enabled_ ? "eager" : "disabled by config";
        if (key.mode == StepKind::solo_drafter_mega) {
            perf::state().record_mega_graph(false, off_reason, false);
        }
        if (key.mode == StepKind::batch_verify && key.batch_tree()) {
            perf::state().record_batch_tree(false, off_reason, false);
        }
        emit();
        if (weights_->spill_moe != nullptr) {
            weights_->spill_moe->after_graph_launch(stream);
            state_->pending_spill_settle_rows = static_cast<int>(key.bucket_rows);
        }
        return model::GraphCaptureResult{model::GraphReplay::fallback, nullptr};
    }
    const model::GraphCaptureResult res = model::capture_or_replay(step_graphs_, key, stream, emit);
    const bool fb = (res.status == model::GraphReplay::fallback);
    const char* const fb_reason = res.error ? res.error : "qwen35: step graph capture failed";
    if (fb) {
        perf::state().note("decode_graph_fallback", fb_reason);
        emit();
    }
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->after_graph_launch(stream);
        state_->pending_spill_settle_rows = static_cast<int>(key.bucket_rows);
    }
    model::record_graph_result(metric, res, fb_reason);
    if (key.mode == StepKind::solo_drafter_mega) {
        perf::state().record_mega_graph(!fb, fb ? fb_reason : nullptr, fb);
    }
    if (key.mode == StepKind::batch_verify && key.batch_tree()) {
        perf::state().record_batch_tree(!fb, fb ? fb_reason : nullptr, fb);
    }
    return res;
}

void Qwen35Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_pool_initialized();
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen35::set_inputs: position exceeds max_ctx_tokens");
    last_input_pos_ = position;
    for (int i = 0; i < m; ++i) last_input_tokens_[static_cast<std::size_t>(i)] = tokens[i];
}

const float* Qwen35Runtime::run_step(int m) {
    ensure_pool_initialized();
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::run_step: invalid width");
    ensure_unpaged_kv_pages(last_input_pos_ + m);
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    flush_pending_gdn_if_needed(stream);
    wait_step_in_consumed();

    StepInDev in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = last_input_tokens_[static_cast<std::size_t>(i)];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + state_->rope_pos_delta[0];
    in.cur_gdn_bank = state_->pending_gdn.cur_bank & 1;
    in.active_rows = m;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    stage_step_in(in, stream);
    stage_embed_if_host(
        std::span<const int32_t>(last_input_tokens_.data(), static_cast<std::size_t>(m)), stream);

    const StepGraphKey key{static_cast<uint8_t>(m), StepHeadKind::dense_logits,
                           StepKind::linear_decode, current_step_flags(true), 1};
    (void)run_step_graph(key, true, nullptr, nullptr);
    return state_->dev_batch_logits;
}

const float* Qwen35Runtime::run_step_eager(int m) {
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } restore{graphs_enabled_, prev};
    return run_step(m);
}

void Qwen35Runtime::run_greedy_step1() {
    ensure_pool_initialized();
    ensure_unpaged_kv_pages(last_input_pos_ + 1);
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    flush_pending_gdn_if_needed(stream);
    wait_step_in_consumed();

    StepInDev in{};
    in.tokens[0] = last_input_tokens_[0];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + state_->rope_pos_delta[0];
    in.cur_gdn_bank = state_->pending_gdn.cur_bank & 1;
    in.active_rows = 1;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    stage_step_in(in, stream);
    stage_embed_if_host(std::span<const int32_t>(last_input_tokens_.data(), 1), stream);

    const bool fast_greedy =
        state_->pruned_unembed.ready ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const StepGraphKey key{
        1, fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits,
        StepKind::linear_decode, current_step_flags(true), 1};
    (void)run_step_graph(key, true, nullptr, nullptr);
}

const float* Qwen35Runtime::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    return run_step(1);
}

PrefillResult Qwen35Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes());
    flush_pending_gdn_if_needed(stream);

    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen35::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen35::prefill: slot_id out of range");

    const bool paged = !req.page_ids.empty();
    if (paged) {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      kernels::attn::k_kv_page_tokens,
                     "qwen35::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                     "qwen35::prefill: prompt exceeds max_ctx_tokens");
        ensure_unpaged_kv_pages(req.start_pos + total);
    }
    if (req.start_pos == 0) reset_slot(slot_id);

    const int32_t* bt = state_->dev_block_tables +
                        static_cast<std::size_t>(slot_id) * state_->max_pages_per_slot;
    const bool has_images = !req.images.empty();
    SEPPIA_CHECK(!has_images || vision_ != nullptr,
                 "qwen35::prefill: images provided but vision encoder is not loaded");
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id
                                                             : k_image_placeholder_token_id;

    std::vector<int32_t> mrope_thw;
    VramLoan vis_loan;
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        const std::vector<PromptImage> active_imgs =
            filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_len);
        const std::size_t vis_need =
            !active_imgs.empty() ? vision_encode_scratch_bytes(active_imgs) : std::size_t{0};
        ReclaimTargets targets{};
        targets.stream = stream;
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.required_floor = cfg_.inference_required_floor();
        targets.reservoir = &state_->vmm_reservoir;
        targets.moe_bank = &weights_->moe_cache;
        targets.spill_moe = weights_->spill_moe.get();
        targets.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
        targets.clear_caches = [this] {
            clear_all_graphs();
            if (drafter_) drafter_->clear_caches();
        };
        targets.release_scratch = [this, stream] {
            state_->prefill_scratch.resize(0, stream);
            state_->prefill_scratch_cap_bytes = 0;
            state_->prefill_scratch_hwm = 0;
            state_->prefill_measured_kv_len = 0;
        };
        vis_loan = reclaim_vram(targets, vis_need);
        VisionScratchGuard vis_guard(
            vision_.get(), stream,
            should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                          vis_loan.did_reclaim()));
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3u);
        const bool incremental_imgs =
            req.start_pos > 0 &&
            std::all_of(req.images.begin(), req.images.end(),
                        [&](const PromptImage& im) noexcept { return im.token_pos >= req.start_pos; });
        int c_pos = incremental_imgs ? req.start_pos : 0;
        int p = incremental_imgs
                    ? static_cast<int>(static_cast<int64_t>(req.start_pos) +
                                       state_->rope_pos_delta[static_cast<std::size_t>(slot_id)])
                    : 0;
        std::size_t img_idx = 0;
        for (; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vision_kernels::k_tile_px);
                const int nx = math::ceil_div(im.width_px, vision_kernels::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3u;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    if (req.cancel.is_requested()) return PrefillResult{nullptr, 0, true};
                    encoded_imgs.push_back(EncodedImage{
                        .begin = c_pos,
                        .end = c_pos + n_im,
                        .emb = vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3u;
                mrope_thw[off + 0] = mrope_thw[off + 1] = mrope_thw[off + 2] = p++;
                ++c_pos;
            }
        }
        state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] =
            static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] = 0;
    }

    std::vector<int32_t> sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, sanitized, img_pad_id);
    }

    draft::Drafter* const active_drafter = drafter;
    const int chunk_cap = prefill_chunk_cap();
    SpillMoe::PrefillGuard spill_guard;
    struct SpillPrefillBind {
        State* st = nullptr;
        ~SpillPrefillBind() noexcept {
            if (st != nullptr) st->active_spill_prefill = nullptr;
        }
    } spill_bind{};
    int eff_chunk_cap = chunk_cap;
    if (weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        const int est_chunk = std::min(total, std::max(64, chunk_cap));
        const int est_kv_len = req.start_pos + total;
        const std::size_t est_scratch = measure_prefill_scratch_bytes(est_chunk, est_kv_len);
        const std::size_t cur_scratch = state_->prefill_scratch.capacity_bytes();
        const std::size_t need_extra =
            est_scratch > cur_scratch ? (est_scratch - cur_scratch) : std::size_t{0};
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        spill_guard = weights_->spill_moe->begin_prefill(total, need_extra, stream, est_chunk,
                                                         stream_bytes_per_tok);
        if (spill_guard.is_staged()) {
            state_->active_spill_prefill = &spill_guard;
            spill_bind.st = state_.get();
            if (const auto free_avail = cuda::try_available_vram_above_floor(
                    -1, cfg_.inference_vram_floor_bytes())) {
                const std::size_t avail = *free_avail + state_->prefill_scratch.capacity_bytes();
                constexpr std::size_t k_headroom = std::size_t{64} << 20;
                const std::size_t budget = avail > k_headroom ? (avail - k_headroom) : 0;
                while (eff_chunk_cap > 128 &&
                       measure_prefill_scratch_bytes(std::min(total, eff_chunk_cap), est_kv_len) >
                           budget) {
                    eff_chunk_cap = std::max(128, eff_chunk_cap / 2);
                }
            }
        } else {
            eff_chunk_cap = std::min(
                chunk_cap, std::min(k_spill_tile_nt, 128 / std::max(1, model_.top_k)));
        }
    }
    int done = 0;
    log::progress("prefill", "done=0 total=" + std::to_string(total));

    while (done < total) {
        if (req.cancel.is_requested()) return PrefillResult{nullptr, done, true};
        const int n = std::min(eff_chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            sanitized.empty()
                ? req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n))
                : std::span<const int32_t>(sanitized.data() + done, static_cast<std::size_t>(n));

        const int32_t* mrope_dev = nullptr;
        if (has_images) {
            const std::size_t mb = static_cast<std::size_t>(n) * 3u * sizeof(int32_t);
            if (state_->mrope_arena.capacity_bytes() < mb) {
                state_->mrope_arena.resize(math::align_up(mb, model::k_align_bytes), stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(state_->mrope_arena.data(),
                                       mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u, mb,
                                       cudaMemcpyHostToDevice, stream));
            mrope_dev = reinterpret_cast<const int32_t*>(state_->mrope_arena.data());
        }

        const uint16_t* vis_emb_dev = nullptr;
        std::vector<int32_t> vis_rows;
        cuda::Arena vis_stage;
        if (!encoded_imgs.empty()) {
            const int hidden = model_.hidden;
            const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            for (const EncodedImage& ei : encoded_imgs) {
                const int lo = std::max(pos0, ei.begin);
                const int hi = std::min(pos0 + n, ei.end);
                for (int t = lo; t < hi; ++t) vis_rows.push_back(t - pos0);
            }
            if (!vis_rows.empty()) {
                vis_stage.resize(
                    math::align_up(vis_rows.size() * row_b, model::k_align_bytes));
                auto* dst = reinterpret_cast<uint16_t*>(vis_stage.data());
                std::size_t out_idx = 0;
                for (const EncodedImage& ei : encoded_imgs) {
                    const int lo = std::max(pos0, ei.begin);
                    const int hi = std::min(pos0 + n, ei.end);
                    if (lo >= hi) continue;
                    const std::size_t copy_rows = static_cast<std::size_t>(hi - lo);
                    const auto* src = reinterpret_cast<const uint16_t*>(ei.emb.data()) +
                                      static_cast<std::size_t>(lo - ei.begin) * hidden;
                    CUDA_CHECK(cudaMemcpyAsync(dst + out_idx * hidden, src, copy_rows * row_b,
                                               cudaMemcpyDeviceToDevice, stream));
                    out_idx += copy_rows;
                }
                vis_emb_dev = dst;
            }
        }

        const PrefillSlotSlice slice{
            .slot_id = slot_id,
            .offset = 0,
            .tokens = n,
            .start_pos = pos0,
            .block_table = bt,
        };
        const bool is_last = (done + n == total);
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_guard.is_staged();
        if (spill_decode_chunk) weights_->spill_moe->begin_window(stream);
        run_prefill_chunk(chunk_toks, std::span<const PrefillSlotSlice>(&slice, 1), vis_emb_dev,
                          vis_rows, mrope_dev, is_last && req.wants_logits, req.record_taps,
                          active_drafter);
        if (spill_decode_chunk) {
            weights_->spill_moe->after_graph_launch(stream);
            weights_->spill_moe->settle_accepted(n);
        }
        if (vis_emb_dev != nullptr) cuda::sync_setup(stream);
        done += n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
    }

    if (has_images) {
        cuda::sync_setup(stream);
        encoded_imgs.clear();
    }
    const float* last_logits =
        req.wants_logits ? (state_->dev_batch_logits +
                            static_cast<std::size_t>(slot_id) * model_.vocab_size)
                         : nullptr;
    return PrefillResult{last_logits, done, false};
}

void Qwen35Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen35::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

void Qwen35Runtime::clear_caches() {
    clear_all_graphs();
    if (state_) {
        state_->prefill_scratch_hwm = 0;
        state_->prefill_measured_kv_len = 0;
    }
    if (vision_) vision_->release_scratch();
    if (drafter_) drafter_->clear_caches();
}

}  // namespace seppia::models::qwen35
