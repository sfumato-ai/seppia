#include "models/qwen4/qwen4.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/admission.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "models/common/spec/policy.h"
#include "models/common/weight_layout.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    std::vector<const kernels::moe::cache::Stats*> stat_ptrs;
    stat_ptrs.reserve(w.layers.size());
    for (const LayerWeights& lw : w.layers) {
        if (lw.moe.cache.is_backed()) stat_ptrs.push_back(lw.moe.cache.stats);
    }
    model::report_moe_cache_stats("qwen4", stat_ptrs, stream);
}

}  // namespace

void register_family() { register_factory(ArchFamily::qwen4, &make_runtime); }

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen4: attention-branch steering is not supported on Qwen4 models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "qwen4: only pre-scaled GGUF control vectors are supported "
                    "(use --control-vector or --steer <file.gguf>)");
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
    state_->prefill_draft_event = cuda::Event::create();
    state_->prefill_tok_done[0] = cuda::Event::create();
    state_->prefill_tok_done[1] = cuda::Event::create();
    state_->block_table_h2d_done[0] = cuda::Event::create();
    state_->block_table_h2d_done[1] = cuda::Event::create();
    state_->q8_workspace = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
    kernels::dense::init_q8_workspace(state_->q8_workspace.data(), state_->q8_workspace.bytes(),
                                      stream_.get());
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), idx_ratio);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    weights_->moe_cache.bind_dispatch_change(
        [this](bool direct, bool trim_inactive) { bind_expert_dispatch(direct, trim_inactive); });
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->kv_reservoir);
    }
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (cfg_.vision_mode != gpu::VisionMode::off && !cfg_.vision_path && cfg_.is_vision_explicit) {
        throw std::invalid_argument(
            "qwen4: vision requested without a vision projector checkpoint");
    }
    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        vision_ = std::make_unique<vision::VitMergerEncoder>(
            *cfg_.vision_path, cfg_.facts, cfg_.profile.precision.paths, cfg_.profile.precision.vision,
            stream_.get(), cfg_.vision_mode == gpu::VisionMode::resident,
            vision::VitMergerConfig::standard_27l(), cfg_.vision_layout);
    }

    const kernels::moe::Shape moe_shape = nn::moe_shape(model_);
    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(),
        [&](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256 ||
                   kernels::moe::exl3_supports_v2(lw.moe.experts, 1, moe_shape);
        });
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, has_s8tc_moe, true);
    auto& ps = perf::state();
    if (weights_->exl3_lru_disabled) {
        ps.note("exl3_no_lru", "EXL3 experts bypass GPU LRU cache and run resident/mapped");
    }
    if (weights_->exl3_mtp_disabled) {
        ps.note("exl3_no_mtp", "EXL3 MTP .trellis weights are not loaded; MTP drafter inactive");
    }
}

void Qwen4Runtime::drain_ple_staging() noexcept {
    if (!state_ || !state_->has_ple) return;
    state_->ple_prefetch.cancel_noexcept();
    state_->ple_ring.drain_all([&](int s, const PleStagingSlotState&) noexcept {
        const auto idx = static_cast<std::size_t>(s);
        if (state_->tree_spec_d2h_ev[idx]) cuda::drain_teardown(state_->tree_spec_d2h_ev[idx]);
        if (state_->ple_ready_event[idx]) cuda::drain_teardown(state_->ple_ready_event[idx]);
        if (state_->ple_host_done[idx]) cuda::drain_teardown(state_->ple_host_done[idx]);
        if (state_->ple_consumed_event[idx]) cuda::drain_teardown(state_->ple_consumed_event[idx]);
        state_->tree_spec_shadow_src[idx] = nullptr;
    });
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    if (state_) {
        drain_ple_staging();
        state_->ple_prefetch.shutdown();
    }
    clear_all_graphs();
    if (state_) state_->kv_resident.release();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (state_ && state_->aux_stream) {
        cuda::clear_l2_access_window(state_->aux_stream.get());
    }
    if (state_) state_->l2_persist_partition.reset();
    if (state_) {
        if (state_->step_in_in_flight && state_->ev_in_consumed) {
            cuda::drain_teardown(state_->ev_in_consumed);
            state_->step_in_in_flight = false;
        }
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::drain_teardown(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        for (std::size_t i = 0; i < state_->prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i]) {
                cuda::drain_teardown(state_->prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
        for (std::size_t i = 0; i < state_->block_table_h2d_done.size(); ++i) {
            if (state_->block_table_h2d_in_flight[i]) {
                cuda::drain_teardown(state_->block_table_h2d_done[i]);
                state_->block_table_h2d_in_flight[i] = false;
            }
        }
    }
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
    }
    if (state_ && state_->draft_bg_stream) {
        cuda::drain_teardown(state_->draft_bg_stream.get());
    }
    if (state_ && state_->aux_stream) {
        cuda::drain_teardown(state_->aux_stream.get());
    }
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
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

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Qwen4Runtime::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    return model::summarize_spill_stats(weights_->moe_cache, weights_->spill_moe.get(),
                                        cfg_.memory_plan);
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    flush_pending_gdn_if_needed(stream_.get());
    drafter_ = drafter;
    clear_all_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens, int initial_ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const int padded_ctx = checked::narrow<int>(
        checked::round_up(ctx_tokens, kernels::attn::k_kv_page_tokens));
    const KvLayerBytes max_b = single_layer_kv_bytes(fmt, padded_ctx, model_);
    const bool use_kv_res =
        cfg_.memory_plan.uses_kv_resident() && !sealed && state_->num_full > 0;
    const int res_pages = use_kv_res ? cfg_.memory_plan.resident_pages : 0;
    const KvLayerBytes kv_alloc_b =
        use_kv_res
            ? single_layer_kv_bytes(fmt, res_pages * kernels::attn::k_kv_page_tokens, model_)
            : max_b;
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;

    state_->kv_resident.release();
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].release();
        state_->kv_v_heaps[fi].release();
        state_->kv_aux_heaps[fi].release();
        state_->qsa_pool_heaps[fi].release();

        state_->kv_k_heaps[fi].reserve(kv_alloc_b.k);
        state_->kv_k[f] = state_->kv_k_heaps[fi].base();
        state_->kv_v_heaps[fi].reserve(kv_alloc_b.v);
        state_->kv_v[f] = state_->kv_v_heaps[fi].base();
        if (kv_alloc_b.aux > 0) {
            state_->kv_aux_heaps[fi].reserve(kv_alloc_b.aux);
            state_->kv_aux[f] = state_->kv_aux_heaps[fi].base();
        } else {
            state_->kv_aux[f] = nullptr;
        }
        state_->qsa_pool_heaps[fi].reserve(max_b.pool);
        state_->qsa_k_pool[f] = reinterpret_cast<uint8_t*>(state_->qsa_pool_heaps[fi].base());
        if (use_kv_res) {
            state_->kv_k_heaps[fi].grow(kv_alloc_b.k, kv_alloc_b.k);
            CUDA_CHECK(cudaMemsetAsync(state_->kv_k[f], 0, kv_alloc_b.k, stream_.get()));
            state_->kv_v_heaps[fi].grow(kv_alloc_b.v, kv_alloc_b.v);
            CUDA_CHECK(cudaMemsetAsync(state_->kv_v[f], 0, kv_alloc_b.v, stream_.get()));
            if (kv_alloc_b.aux > 0) {
                state_->kv_aux_heaps[fi].grow(kv_alloc_b.aux, kv_alloc_b.aux);
                CUDA_CHECK(cudaMemsetAsync(state_->kv_aux[f], 0, kv_alloc_b.aux, stream_.get()));
            }
        }
    }

    const int slots = std::max(1, state_->max_slots + state_->checkpoint_slots);
    const KvLayerBytes page_b =
        single_layer_kv_bytes(fmt, kernels::attn::k_kv_page_tokens, model_);
    state_->kv_k_page_stride = static_cast<int64_t>(page_b.k);
    state_->kv_v_page_stride = static_cast<int64_t>(page_b.v);
    state_->kv_aux_page_stride = static_cast<int64_t>(page_b.aux);
    state_->sink_slot_stride = static_cast<int64_t>(math::align_up(sb, k_align_bytes));
    state_->win_slot_stride = static_cast<int64_t>(math::align_up(wb, k_align_bytes));
    state_->qsa_tail_slot_stride = static_cast<int64_t>(qsa_tail_slot_stride_elems(model_));
    state_->gdn_conv_slot_stride =
        static_cast<int64_t>(math::align_up(gdn_conv_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_layer_stride =
        static_cast<int64_t>(math::align_up(gdn_rec_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_slot_stride =
        static_cast<int64_t>(state_->num_gdn) * state_->gdn_rec_layer_stride;
    state_->ple_conv_slot_stride =
        static_cast<int64_t>(ple_conv_slot_stride_elems(model_, state_->has_ple));

    if (sealed) {
        const std::size_t sink_layer_b =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(state_->sink_slot_stride);
        const std::size_t win_layer_b =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(state_->win_slot_stride);
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ks_off[fi] = model::bump_offset(b, sink_layer_b, k_align_bytes);
            vs_off[fi] = model::bump_offset(b, sink_layer_b, k_align_bytes);
            kw_off[fi] = model::bump_offset(b, win_layer_b, k_align_bytes);
            vw_off[fi] = model::bump_offset(b, win_layer_b, k_align_bytes);
        }
        state_->kv_fixed_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->kv_k_sink[f] = state_->kv_fixed_arena.at(ks_off[fi]);
            state_->kv_v_sink[f] = state_->kv_fixed_arena.at(vs_off[fi]);
            state_->kv_k_win[f] = state_->kv_fixed_arena.at(kw_off[fi]);
            state_->kv_v_win[f] = state_->kv_fixed_arena.at(vw_off[fi]);
        }
    } else {
        for (int f = 0; f < state_->num_full; ++f) {
            state_->kv_k_sink[f] = nullptr;
            state_->kv_v_sink[f] = nullptr;
            state_->kv_k_win[f] = nullptr;
            state_->kv_v_win[f] = nullptr;
        }
    }

    {
        const std::size_t tail_layer_b = static_cast<std::size_t>(slots) *
                                         static_cast<std::size_t>(state_->qsa_tail_slot_stride) *
                                         sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            t_off[static_cast<std::size_t>(f)] = model::bump_offset(b, tail_layer_b, k_align_bytes);
        }
        state_->qsa_tail_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        for (int f = 0; f < state_->num_full; ++f) {
            state_->qsa_k_tail[f] = reinterpret_cast<float*>(
                state_->qsa_tail_arena.at(t_off[static_cast<std::size_t>(f)]));
        }
    }

    const bool has_vmm = cuda::vmm_supported();
    if (cfg_.kv_grow && !has_vmm) {
        perf::state().note("vmm_fallback", "qwen4: VMM unavailable; disabled --kv-grow");
    }
    const int want_init = initial_ctx_tokens > 0 ? std::clamp(initial_ctx_tokens, 16, ctx_tokens)
                                                 : k_kv_grow_init_tokens;
    state_->kv_grow_active = cfg_.kv_grow && has_vmm && ctx_tokens > want_init;
    state_->init_mapped_ctx = state_->kv_grow_active ? want_init : ctx_tokens;
    if (use_kv_res) {
        const int budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
        const int top_blocks = std::max(1, budget / std::max(1, ratio));
        const int pt = kernels::attn::k_kv_page_tokens;
        const int max_pages = padded_ctx / pt;
        const int init_pages = math::ceil_div(state_->init_mapped_ctx, pt);
        const int prefill_cap =
            std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        const int stage_pages =
            std::max(math::ceil_div(prefill_cap, pt) + 2, math::ceil_div(budget, pt) + 2);
        std::vector<model::KvResidentPlaneSpec> planes(
            static_cast<std::size_t>(state_->num_full),
            model::KvResidentPlaneSpec{page_b.k, page_b.v, page_b.aux});
        state_->kv_resident.init(
            model::KvResidentConfig{
                .num_layers = state_->num_full,
                .max_pages = max_pages,
                .resident_pages = res_pages,
                .initial_pages = init_pages,
                .max_active_slots = std::max(1, state_->max_slots),
                .sparse_block_tokens = ratio,
                .max_selected_blocks_per_row = top_blocks,
                .max_step_rows = gpu::kv_resident_max_step_rows(
                    state_->fitted_spec_verify_rows, k_max_decode_m, state_->max_slots),
                .prefill_stage_pages = stage_pages,
                .planes = planes,
                .headroom_bytes = vram::k_min_host_headroom_bytes,
            },
            stream_.get());
    }
    state_->mapped_ctx = 0;
    set_kv_mapped_tokens(state_->init_mapped_ctx);

    {
        const std::size_t conv_b = static_cast<std::size_t>(slots) *
                                   static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                   sizeof(float);
        const std::size_t rec_total_b = static_cast<std::size_t>(slots) *
                                        static_cast<std::size_t>(state_->gdn_rec_slot_stride) *
                                        sizeof(float);
        Bump b = Bump::measure();
        std::array<std::vector<std::size_t>, 2> c_off{};
        for (int bank = 0; bank < 2; ++bank) {
            c_off[static_cast<std::size_t>(bank)].resize(static_cast<std::size_t>(state_->num_gdn));
            for (int g = 0; g < state_->num_gdn; ++g) {
                c_off[static_cast<std::size_t>(bank)][static_cast<std::size_t>(g)] =
                    model::bump_offset(b, conv_b, k_align_bytes);
            }
        }
        const std::size_t rec_base_off =
            rec_total_b > 0 ? model::bump_offset(b, rec_total_b, k_align_bytes) : 0;
        state_->gdn_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        for (int bank = 0; bank < 2; ++bank) {
            state_->gdn_conv[static_cast<std::size_t>(bank)].resize(
                static_cast<std::size_t>(state_->num_gdn));
        }
        state_->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec_base =
            rec_total_b > 0 ? reinterpret_cast<float*>(state_->gdn_arena.at(rec_base_off))
                            : nullptr;
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_conv[0][gi] = reinterpret_cast<float*>(state_->gdn_arena.at(c_off[0][gi]));
            state_->gdn_conv[1][gi] = reinterpret_cast<float*>(state_->gdn_arena.at(c_off[1][gi]));
            state_->gdn_rec[gi] = state_->gdn_rec_base +
                                  gi * static_cast<std::size_t>(state_->gdn_rec_layer_stride);
        }

        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
        state_->l2_persist_partition.reset();
        state_->l2_persist_spec = {};
        state_->l2_persist_window_bytes = 0;
        state_->l2_window_suspended = false;
        const std::size_t per_slot_rec_bytes =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        const std::size_t per_slot_gdn_bytes =
            per_slot_rec_bytes + static_cast<std::size_t>(state_->num_gdn) *
                                     static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                     sizeof(float);
        if (cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state &&
            state_->gdn_rec_base != nullptr && per_slot_rec_bytes > 0 &&
            cfg_.facts.persisting_l2_max_bytes > 0 &&
            per_slot_gdn_bytes * 10u <= cfg_.facts.l2_bytes * 9u) {
            const std::size_t max_win = cfg_.facts.access_policy_max_window_bytes > 0
                                            ? cfg_.facts.access_policy_max_window_bytes
                                            : per_slot_rec_bytes;
            const std::size_t win_bytes = std::min(per_slot_rec_bytes, max_win);
            const std::size_t part_bytes = std::min(win_bytes, cfg_.facts.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                state_->l2_persist_partition = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = state_->gdn_rec_base,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(stream_.get(), spec)) {
                    if (state_->aux_stream) {
                        (void)cuda::apply_l2_access_window(state_->aux_stream.get(), spec);
                    }
                    state_->l2_persist_spec = spec;
                    state_->l2_persist_window_bytes = win_bytes;
                    state_->l2_window_suspended = false;
                    perf::state().l2_persist.hit(true);
                } else {
                    state_->l2_persist_partition.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (per_slot_gdn_bytes * 10u > cfg_.facts.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = static_cast<std::size_t>(slots) *
                                  static_cast<std::size_t>(state_->ple_conv_slot_stride) *
                                  sizeof(float);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes), stream_.get());
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const int max_bucket_rows = static_cast<int>(pick_step_row_bucket(
        default_gdn_stash_rows(effective_vram_bytes()), effective_vram_bytes()));
    const int stash_rows =
        std::max({max_bucket_rows, state_->max_slots, state_->fitted_spec_verify_rows});
    allocate_gdn_stash(stash_rows);

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_step_rows);
        const kernels::moe::Shape mshape = nn::moe_shape(model_);
        kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_step_rows, 0, mshape);
        mwb.scratch_bytes =
            std::max(mwb.scratch_bytes,
                     kernels::moe::nvfp4_bf16tc_scratch_bytes(k_max_step_rows, mshape));
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, kernels::dense::k_max_batch_decode_m,
            mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_step_in = model::bump_offset(b, sizeof(StepInDev), k_align_bytes);
        const std::size_t o_step_out = model::bump_offset(b, sizeof(StepOutDev), k_align_bytes);
        const std::size_t o_tree_spec =
            model::bump_offset(b, sizeof(kernels::TreeSpec), k_align_bytes);
        const std::size_t o_emb = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4, k_align_bytes);
        const std::size_t o_arg =
            model::bump_offset(b, static_cast<std::size_t>(k_max_step_rows) * sizeof(int32_t),
                               k_align_bytes);
        const std::size_t o_tk_ids = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_vals = model::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(float),
            k_align_bytes);
        const std::size_t o_acc =
            model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const bool spec_enabled = (drafter_ != nullptr);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(
                      b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                      k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size),
                                     k_align_bytes)
                : 0;
        const std::size_t o_ptok =
            model::bump_offset(b, k_max_step_rows * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t o_pen =
            model::bump_offset(b, penalty_dev_bytes(model_.vocab_size), k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0 ? static_cast<std::size_t>(k_max_step_rows) *
                                static_cast<std::size_t>(num_taps_) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                          : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? model::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? model::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? model::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? model::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gdn_ct_bytes =
            state_->num_gdn > 0 ? static_cast<std::size_t>(slots) *
                                      static_cast<std::size_t>(gdn_vh) * sizeof(int32_t)
                                : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? model::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        state_->fixed_io_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        state_->step_in_dev = reinterpret_cast<StepInDev*>(state_->fixed_io_arena.at(o_step_in));
        state_->step_out_dev = reinterpret_cast<StepOutDev*>(state_->fixed_io_arena.at(o_step_out));
        state_->dev_tree_spec =
            reinterpret_cast<kernels::TreeSpec*>(state_->fixed_io_arena.at(o_tree_spec));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_topk_ids = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tk_ids));
        state_->dev_topk_vals = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_tk_vals));
        state_->dev_accept =
            reinterpret_cast<kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->verify_probs =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vp)) : nullptr;
        state_->verify_resid =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vr)) : nullptr;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
        bind_penalty_dev(state_->fixed_io_arena.at(o_pen), model_.vocab_size, state_->penalty_buf);
        state_->dev_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->fixed_io_arena.at(o_taps)) : nullptr;
        state_->moe_scratch = mwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_mws) : nullptr;
        state_->moe_scratch_bytes = mwb.scratch_bytes;
        state_->moe_counters =
            mwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_mct))
                                  : nullptr;
        state_->moe_counter_bytes = mwb.counter_bytes;
        state_->router_scratch = rwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_rws) : nullptr;
        state_->router_scratch_bytes = rwb.scratch_bytes;
        state_->router_counters =
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_rct))
                                  : nullptr;
        state_->router_counter_bytes = rwb.counter_bytes;
        state_->gdn_norm_counters =
            gdn_ct_bytes > 0 ? reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_gct))
                             : nullptr;
        state_->gdn_norm_counter_bytes = gdn_ct_bytes;

        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev, 0, sizeof(StepInDev), stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->step_out_dev, 0, sizeof(StepOutDev), stream_.get()));
        if (state_->head_counters && state_->head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes,
                                       stream_.get()));
        }
        if (state_->moe_counters && state_->moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes,
                                       stream_.get()));
        }
        if (state_->router_counters && state_->router_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                       stream_.get()));
        }
        if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0,
                                       state_->gdn_norm_counter_bytes, stream_.get()));
        }
        state_->step_io.allocate(false);
        state_->step_in_in_flight = false;
    }

    {
        const std::size_t bm_words = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words);
        auto layout_io = [&](Bump& b) {
            state_->host_tree_meta_pinned = b.alloc<draft::TreeDraftMeta>(1, k_align_bytes);
            state_->host_tree_spec_ring[0] = b.alloc<kernels::TreeSpec>(1, k_align_bytes);
            state_->host_tree_spec_ring[1] = b.alloc<kernels::TreeSpec>(1, k_align_bytes);
            state_->host_out_token_pinned = b.alloc<int32_t>(1, k_align_bytes);
            state_->host_accept_pinned = b.alloc<kernels::head::AcceptResult>(1, k_align_bytes);
            state_->host_draft_count_pinned = b.alloc<int32_t>(1, k_align_bytes);
            state_->host_draft_tokens_pinned =
                b.alloc<int32_t>(static_cast<std::size_t>(k_max_step_rows), k_align_bytes);
            state_->host_ple_prev_ring = b.alloc<int32_t>(512, k_align_bytes);
            state_->host_bitmask_pinned = b.alloc<uint32_t>(bm_words, k_align_bytes);
            return b.alloc<std::byte>(penalty_host_bytes(), k_align_bytes);
        };
        Bump measure = Bump::measure();
        (void)layout_io(measure);
        const std::size_t io_bytes = measure.used_bytes(k_align_bytes);
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        Bump bind = Bump::over(state_->io_pinned.data(), io_bytes);
        std::byte* pen_ptr = layout_io(bind);
        state_->ple_prev_ring_slot = 0;
        bind_penalty_host(pen_ptr, state_->penalty_buf);
    }

    if (state_->has_ple) {
        drain_ple_staging();
        state_->ple_prefetch.drain();
        if (state_->ple_copy_stream) cuda::sync_setup(state_->ple_copy_stream.get());
        CUDA_CHECK(cudaGetDevice(&state_->ple_device_id));
        state_->ple_ring.reset();
        state_->tree_spec_shadow_src = {nullptr, nullptr};
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        state_->ple_max_stage_tokens = 0;
        for (int s = 0; s < 2; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            state_->ple_host_ring[idx].reset();
            state_->ple_dev_raw[idx].reset();
            state_->ple_inv_host[idx].reset();
            state_->ple_inv_dev[idx].reset();
        }
        if (needs_ple_staging_ring(state_->has_ple, weights_->ple_uva.active(),
                                   cfg_.profile.prefill_chunk_tokens)) {
            state_->ple_copy_stream = cuda::OwnedStream::create(false);
            for (int s = 0; s < 2; ++s) {
                const auto idx = static_cast<std::size_t>(s);
                state_->ple_ready_event[idx] = cuda::Event::create();
                state_->ple_consumed_event[idx] = cuda::Event::create();
                state_->ple_host_done[idx] = cuda::Event::create();
                state_->tree_spec_ready_ev[idx] = cuda::Event::create();
                state_->tree_spec_d2h_ev[idx] = cuda::Event::create();
            }
            const int n_heads = weights_->ple_table.params().n_heads;
            const std::size_t per_tok_bytes =
                static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
            const std::size_t stage_bytes = choose_ple_ring_bytes(PleRingBudget{
                .chunk_tokens = cfg_.profile.prefill_chunk_tokens,
                .min_step_rows = k_max_step_rows,
                .per_tok_bytes = per_tok_bytes,
                .vram_bytes = effective_vram_bytes(),
                .ram_avail_bytes = cuda::available_ram_above_floor(0),
                .ram_headroom_bytes = os::host_pin_headroom_bytes(),
                .host_pin_limit_bytes = vram::sat_sub(
                    os::host_pin_limit_bytes(), cuda::PinnedHost::total_pinned_bytes()),
            });
            state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
            const std::size_t inv_bytes = math::align_up(
                static_cast<std::size_t>(k_max_step_rows) *
                    static_cast<std::size_t>(k_max_ple_heads) * sizeof(uint16_t),
                k_align_bytes);
            for (int s = 0; s < 2; ++s) {
                const auto idx = static_cast<std::size_t>(s);
                auto pinned = cuda::try_pin(stage_bytes);
                if (!pinned) {
                    perf::state().note("unpinned_host",
                                       "qwen4: PLE staging ring fell back to pageable");
                }
                state_->ple_host_ring[idx] =
                    pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
                state_->ple_dev_raw[idx] = cuda::DeviceBuffer(stage_bytes);
                auto inv_pinned = cuda::try_pin(inv_bytes);
                state_->ple_inv_host[idx] =
                    inv_pinned ? std::move(*inv_pinned) : cuda::PinnedHost::unpinned(inv_bytes);
                state_->ple_inv_dev[idx] = cuda::DeviceBuffer(inv_bytes);
            }
        }
    }
}

std::size_t Qwen4Runtime::measure_decode_scratch_bytes(int max_batch_rows) const {
    std::size_t decode_bytes = 4096;
    const int cap_rows = std::clamp(
        std::max(max_batch_rows,
                 static_cast<int>(pick_step_row_bucket(
                     default_gdn_stash_rows(effective_vram_bytes()), effective_vram_bytes()))),
        1, k_max_step_rows);
    const uint8_t base_probe_flags = static_cast<uint8_t>(
        (edit_plan_.is_active() ? k_step_flag_cvec_steer : uint8_t{0}) | k_step_flag_sparse_qsa |
        (state_->kv_resident.is_active() ? k_step_flag_kv_resident : uint8_t{0}));

    auto probe = [&](StepGraphKey key) {
        key.lora = weights_->loras.count > 0 ? k_mixed_loras : k_no_lora;
        nn::Ctx m = nn::Ctx::measure();
        forward_step(m, key, nullptr);
        decode_bytes = std::max(decode_bytes, m.total_bytes());
    };

    for (int m = 1; m <= std::min(cap_rows, k_max_decode_m); ++m) {
        const auto br = static_cast<uint8_t>(m);
        for (StepHeadKind hk :
             {StepHeadKind::dense_logits, StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(StepGraphKey{br, hk, StepKind::linear_decode, flags});
                probe(StepGraphKey{br, hk, StepKind::solo_verify_only, flags});
            }
        }
    }

    if (k_evict_tree_m <= cap_rows) {
        for (StepHeadKind hk : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(StepGraphKey{static_cast<uint8_t>(k_evict_tree_m), hk,
                                   StepKind::solo_drafter_mega, flags});
            }
        }
    }

    for (uint8_t br : k_step_row_buckets) {
        if (static_cast<int>(br) > cap_rows) continue;
        const uint8_t probe_slots = static_cast<uint8_t>(
            std::min<int>(std::max(1, state_->max_slots), static_cast<int>(br)));
        for (StepHeadKind hk :
             {StepHeadKind::dense_logits, StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                if (static_cast<int>(br) > k_max_decode_m && hk != StepHeadKind::dense_logits) {
                    probe(StepGraphKey{br, hk, StepKind::solo_verify_only, flags});
                }
                if (br == k_max_decode_m && hk != StepHeadKind::dense_logits) {
                    probe(StepGraphKey{br, hk, StepKind::solo_drafter_mega, flags});
                }
                if (paged_bit != 0u && static_cast<int>(br) <= std::max(1, max_batch_rows)) {
                    probe(StepGraphKey{br, hk, StepKind::batch_verify, flags, probe_slots});
                    if (hk == StepHeadKind::dense_logits) {
                        const uint8_t mod_bm_flags = static_cast<uint8_t>(
                            flags | k_step_flag_has_modifiers | k_step_flag_has_bitmask);
                        probe(StepGraphKey{br, hk, StepKind::batch_verify, mod_bm_flags,
                                           probe_slots});
                        if (static_cast<int>(br) <= 16) {
                            probe(StepGraphKey{br, StepHeadKind::prefill_last,
                                               StepKind::batch_verify, flags, 1});
                        }
                    }
                }
            }
        }
    }
    return decode_bytes;
}

std::size_t Qwen4Runtime::measure_step_scratch_bytes(const StepGraphKey& key) const {  // dead-wiring-ok: test-hook
    nn::Ctx m = nn::Ctx::measure();
    forward_step(m, key, nullptr);
    return m.total_bytes();
}

std::size_t Qwen4Runtime::measure_prefill_scratch_bytes(int m_chunk, int hc_mode_tokens) const {
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
    HcPrefillCache hc_cache = init_hc_prefill_cache(mp, m_chunk, hc_mode_tokens);
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm = hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{}
                                    : mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
    if (num_taps_ > 0) (void)mp.alloc<uint16_t>(m_chunk, num_taps_ * model_.hidden);
    (void)mp.alloc<int32_t>(m_chunk, 3);
    if (state_->has_ple && weights_->ple_uva.active()) {
        (void)mp.alloc<int32_t>(m_chunk, 1);
    }
    {
        auto sc = mp.scope();
        if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(m_chunk, 1);
        (void)mp.alloc<__nv_bfloat16>(m_chunk, model_.hidden);
    }
    std::vector<nn::LowRankRows> lora_rows;
    for (std::size_t i = 0; i < weights_->loras.count; ++i) lora_rows.push_back({i, 0, m_chunk});
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr, true,
                  false, nullptr, nullptr, nullptr, 0, nullptr, {}, nullptr, hc_cache_ptr,
                  next_layer_hc(il, model_.num_layers), lora_rows);
    }
    {
        bool dummy_q8 = false;
        (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0, -1,
                         dummy_q8, hc_cache_ptr);
    }
    const int head_rows = std::min(std::max(1, state_->max_slots), k_lm_head_strip_rows);
    for (int rows : {1, head_rows}) {
        auto head_sc = mp.scope();
        auto last_hc = mp.alloc<__nv_bfloat16>(rows, hc_dim);
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        if (rows > 1) (void)mp.alloc<float>(rows, model_.vocab_size);
        make_lm_head().forward(mp, final_h, {nullptr, rows, model_.vocab_size});
    }
    return mp.total_bytes();
}

namespace {

template <class MeasureFn>
std::size_t measure_prefill_peak_for_cap(int cap_m, MeasureFn&& measure_fn) {
    std::size_t peak = 0;
    for (int m : nn::prefill_measure_grid(cap_m)) {
        peak = std::max(peak, measure_fn(m));
    }
    return peak;
}

}  // namespace

int Qwen4Runtime::decode_scratch_rows() const {
    const int rows = std::max({1, state_->max_slots, state_->fitted_spec_verify_rows});
    return std::max(rows, static_cast<int>(pick_step_row_bucket(rows, effective_vram_bytes())));
}

void Qwen4Runtime::allocate_scratch() {
    state_->decode_scratch.resize(measure_decode_scratch_bytes(decode_scratch_rows()),
                                  stream_.get());

    int cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    if (state_->max_ctx > 0) cap = std::min(cap, state_->max_ctx);
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    const std::size_t peak_prefill = measure_prefill_peak_for_cap(
        cap, [&](int m) { return measure_prefill_scratch_bytes(m); });
    state_->prefill_chunk_cap = cap;
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}), stream_.get());
}

void Qwen4Runtime::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens <= state_->mapped_ctx) return;
    const int target =
        std::min(state_->max_ctx, math::align_up(needed_tokens, k_kv_grow_step_tokens));
    set_kv_mapped_tokens(target);
}

namespace {

model::ElasticVmmResult run_qwen4_elastic_kv(State& state, Weights& weights,
                                             const ModelConfig& model, const RuntimeConfig& cfg,
                                             Stream stream, draft::Drafter* drafter,
                                             int target_tokens, int min_target_tokens,
                                             bool is_grow, bool release_to_driver,
                                             std::function<void()> before_remap) {
    const int pt = kernels::attn::k_kv_page_tokens;
    const bool is_initial = is_grow && state.mapped_ctx == 0;
    const KvLayerBytes page_b = single_layer_kv_bytes(state.kv_fmt, pt, model);
    const int target_pages = math::ceil_div(target_tokens, pt);
    const int min_target_pages =
        min_target_tokens > 0 ? math::ceil_div(min_target_tokens, pt) : 0;
    const bool kv_res = state.kv_resident.is_active();
    std::vector<model::KvVmmPlane> planes;
    planes.reserve(static_cast<std::size_t>(state.num_full) * (kv_res ? 1u : 4u));
    for (int f = 0; f < state.num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!kv_res) {
            planes.push_back({&state.kv_k_heaps[fi], state.kv_k[f], page_b.k});
            planes.push_back({&state.kv_v_heaps[fi], state.kv_v[f], page_b.v});
            if (page_b.aux > 0) {
                planes.push_back({&state.kv_aux_heaps[fi], state.kv_aux[f], page_b.aux});
            }
        }
        planes.push_back({&state.qsa_pool_heaps[fi], state.qsa_k_pool[f], page_b.pool});
    }
    const std::array<Stream, 2> aux_streams{
        state.aux_stream ? state.aux_stream.get() : nullptr,
        state.draft_bg_stream ? state.draft_bg_stream.get() : nullptr,
    };
    const bool is_wddm = cfg.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{vram::steady_floor_bytes(is_wddm, cfg.facts.vram_bytes)};
    const bool any_fallback = std::ranges::any_of(
        planes, [](const model::KvVmmPlane& p) { return p.heap && p.heap->is_fallback(); });
    const int prev_pages = math::ceil_div(state.mapped_ctx, pt);
    const model::ElasticVmmContext ctx{
        .kv_planes = planes,
        .reservoir = &state.kv_reservoir,
        .moe_bank = kv_res ? nullptr : &weights.moe_cache,
        .spill_moe = kv_res ? nullptr : weights.spill_moe.get(),
        .drafter = drafter,
        .stream = stream,
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = cfg.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .init_mapped_pages = std::max(1, math::ceil_div(state.init_mapped_ctx, pt)),
        .max_pages = std::max(1, math::ceil_div(state.max_ctx, pt)),
        .current_mapped_pages = prev_pages,
        .min_target_pages = min_target_pages,
        .is_initial_map = is_initial,
        .is_wddm = is_wddm,
        .release_to_driver = release_to_driver,
        .log_prefix = "qwen4",
        .before_remap = any_fallback ? before_remap : std::function<void()>{},
        .reclaim_graphs = any_fallback ? std::function<void()>{} : std::move(before_remap),
    };
    const model::ElasticVmmResult res =
        is_grow ? model::elastic_vmm_grow(ctx, target_pages)
                : model::elastic_vmm_shrink(ctx, target_pages);
    if (kv_res && is_grow && res.mapped_pages > prev_pages) {
        try {
            state.kv_resident.ensure_pages(res.mapped_pages, stream);
        } catch (const admission::Exhausted&) {
            model::ElasticVmmContext rb = ctx;
            rb.current_mapped_pages = res.mapped_pages;
            rb.init_mapped_pages = std::max(1, prev_pages);
            rb.before_remap = {};
            rb.reclaim_graphs = {};
            (void)model::elastic_vmm_shrink(rb, std::max(1, prev_pages));
            return model::ElasticVmmResult{.mapped_pages = prev_pages,
                                           .graphs_invalidated = res.graphs_invalidated,
                                           .oom_clamped = true};
        }
    }
    return res;
}

}  // namespace

void Qwen4Runtime::set_kv_mapped_tokens(int target_tokens) {
    if (state_->num_full <= 0) {
        state_->mapped_ctx = std::clamp(target_tokens, 0, state_->max_ctx);
        return;
    }
    const int clamped = std::clamp(target_tokens, state_->init_mapped_ctx, state_->max_ctx);
    if (clamped == state_->mapped_ctx) return;
    if (clamped > state_->mapped_ctx) {
        grow_kv_mapped(clamped);
    } else {
        shrink_kv_mapped(clamped);
    }
}

void Qwen4Runtime::grow_kv_mapped(int target_tokens, int min_target_tokens) {
    sync_pending_draft_prompt();
    const model::ElasticVmmResult res = run_qwen4_elastic_kv(
        *state_, *weights_, model_, cfg_, stream_.get(), drafter_, target_tokens,
        min_target_tokens, true, false, [this] { clear_all_graphs(); });
    state_->mapped_kv_pages = res.mapped_pages;
    state_->mapped_ctx =
        std::min(state_->max_ctx, res.mapped_pages * kernels::attn::k_kv_page_tokens);
}

void Qwen4Runtime::shrink_kv_mapped(int target_tokens, bool release_to_driver) {
    sync_pending_draft_prompt();
    const model::ElasticVmmResult res = run_qwen4_elastic_kv(
        *state_, *weights_, model_, cfg_, stream_.get(), drafter_, target_tokens, 0, false,
        release_to_driver, [this] { clear_all_graphs(); });
    state_->mapped_kv_pages = res.mapped_pages;
    state_->mapped_ctx =
        std::min(state_->max_ctx, res.mapped_pages * kernels::attn::k_kv_page_tokens);
}

void Qwen4Runtime::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    if (!state_ || new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= state_->max_ctx) return;
    const int pt = kernels::attn::k_kv_page_tokens;
    state_->max_ctx = new_max_ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(state_->max_ctx, ratio);
    state_->max_kv_pages = std::min(state_->max_kv_pages, math::ceil_div(state_->max_ctx, pt));
    state_->mapped_kv_pages = std::min(state_->mapped_kv_pages, state_->max_kv_pages);
    state_->mapped_ctx = std::min(state_->mapped_ctx, state_->max_ctx);
    state_->init_mapped_ctx = std::min(state_->init_mapped_ctx, state_->max_ctx);
}

void Qwen4Runtime::clear_caches() {
    clear_all_graphs();
    if (vision_) vision_->release_scratch();
    if (drafter_) drafter_->clear_caches();
}

bool Qwen4Runtime::can_use_pruned_unembed() const noexcept {
    return cfg_.use_pruned_unembed && weights_ != nullptr &&
           model::PrunedHead::supports(weights_->lm_head);
}

std::size_t Qwen4Runtime::pruned_unembed_reserve_bytes() const noexcept {
    if (!can_use_pruned_unembed()) return 0;
    return state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
}

void Qwen4Runtime::init_pruned_unembed() {
    if (!can_use_pruned_unembed()) return;
    constexpr std::size_t k_pruned_headroom_bytes = std::size_t{256} << 20;
    state_->pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts, stream_.get(),
                                k_pruned_headroom_bytes,
                                "qwen4: insufficient free VRAM for pruned unembed index",
                                cfg_.vram_floor_bytes);
}

void Qwen4Runtime::reset_state() {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream_.get());
    }
    if (state_->has_ple) {
        drain_ple_staging();
        state_->ple_prefetch.drain();
    }
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0, state_->gdn_arena.capacity_bytes(),
                                   stream_.get()));
    }
    if (state_->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->ple_state_arena.data(), 0,
                                   state_->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->qsa_tail_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->qsa_tail_arena.data(), 0,
                                   state_->qsa_tail_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->step_in_dev != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->prev_tree_commit.count, 0, sizeof(int32_t),
                                   stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->step_in_dev->prev_slot_accepted, 0,
                                   sizeof(state_->step_in_dev->prev_slot_accepted), stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(&state_->step_in_dev->cur_gdn_bank, 0, sizeof(int32_t),
                                   stream_.get()));
    }
    if (state_->kv_resident.is_active()) {
        state_->kv_resident.reset_maps(stream_.get());
    }
    for (int f = 0; f < state_->num_full; ++f) {
        const std::size_t mapped_b =
            state_->qsa_pool_heaps[static_cast<std::size_t>(f)].mapped_bytes();
        if (mapped_b > 0 && state_->qsa_k_pool[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->qsa_k_pool[f], 0, mapped_b, stream_.get()));
        }
    }
    if (state_->head_counters && state_->head_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, stream_.get()));
    }
    if (state_->moe_counters && state_->moe_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes, stream_.get()));
    }
    if (state_->router_counters && state_->router_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                   stream_.get()));
    }
    if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0, state_->gdn_norm_counter_bytes,
                                   stream_.get()));
    }
    if (state_->host_slot_ple_prev.empty()) state_->host_slot_ple_prev.resize(1);
    state_->host_slot_ple_prev[0].fill(-1);
    if (!state_->host_slot_pages.empty()) state_->host_slot_pages[0].clear();
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = 0;
    state_->cur_pos = 0;
    state_->rope_pos_delta.fill(0);
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::models::qwen4
