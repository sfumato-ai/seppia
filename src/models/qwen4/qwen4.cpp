#include "models/qwen4/qwen4.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "mem/admission.h"
#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "spec/gate.h"
#include "weights/layout.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = weights::k_align_bytes;

std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg, weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    std::vector<const seppia::kernels::moe::cache::Stats*> stat_ptrs;
    stat_ptrs.reserve(w.layers.size());
    for (const LayerWeights& lw : w.layers) {
        if (lw.moe.cache.is_backed()) stat_ptrs.push_back(lw.moe.cache.stats);
    }
    models::report_moe_cache_stats("qwen4", stat_ptrs, stream);
}

template <class MeasureFn>
std::size_t measure_prefill_peak_for_cap(int cap_m, MeasureFn&& measure_fn) {
    std::size_t peak = 0;
    for (int m : nn::prefill_measure_grid(cap_m)) {
        peak = std::max(peak, measure_fn(m));
    }
    return peak;
}

}  // namespace

void register_family() { register_factory(ArchFamily::qwen4, &make_runtime); }

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != weights::edit::Kind::steer) {
            throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
        }
        for (const weights::edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen4: attention-branch steering is not supported on Qwen4 models");
            }
        }
        for (const weights::edit::Visit& v : edit_plan_.mlp) {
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
    state_->kv.format = require_kv_format(cfg_.profile.precision.kv);
    state_->kv.page_tokens = seppia::kernels::attn::k_kv_page_tokens;
    state_->kv.num_layers = num_full_layers(model_);
    state_->slots.max_slots = 1;
    state_->slots.host_slot_pos.assign(1, 0);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->draft_bg_stream = cuda::OwnedStream::create(false);
    state_->draft_fork_event = cuda::Event::create();
    state_->draft_join_event = cuda::Event::create();
    state_->ev_flush_gdn_h2d_done = cuda::Event::create();
    state_->prefill_draft_event = cuda::Event::create();
    state_->prefill_tok_done[0] = cuda::Event::create();
    state_->prefill_tok_done[1] = cuda::Event::create();
    state_->q8_workspace = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(state_->q8_workspace.data(), state_->q8_workspace.bytes(),
                                      stream_.get());
    state_->num_gdn = num_gdn_layers(model_);
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), idx_ratio);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    weights_->moe_cache.bind_dispatch_owner(this);
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&state_->kv.reservoir);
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
            *cfg_.vision_path, cfg_.facts, cfg_.profile.precision.paths,
            cfg_.profile.precision.vision, stream_.get(),
            cfg_.vision_mode == gpu::VisionMode::resident, vision::Config::standard_27l(),
            cfg_.vision_layout);
    }

    const seppia::kernels::moe::Shape moe_shape = nn::moe_shape(model_);
    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(),
        [&](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256 ||
                   seppia::kernels::moe::exl3_supports_v2(lw.moe.experts, 1, moe_shape);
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

void Model::drain_ple_staging() noexcept {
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

Model::~Model() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    if (state_) {
        drain_ple_staging();
        state_->ple_prefetch.close();
    }
    clear_all_graphs();
    if (state_) state_->kv.resident.release();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (state_ && state_->aux_stream) {
        cuda::clear_l2_access_window(state_->aux_stream.get());
    }
    if (state_) {
        state_->l2_persist.reset();
        state_->slots.drain_uploads();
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
    if (stream_) cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

draft::SharedWeights Model::shared_drafter_weights() const noexcept {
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

bool Model::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Model::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    return models::summarize_spill_stats(weights_->moe_cache, weights_->spill_moe.get(),
                                         cfg_.memory_plan);
}

std::unique_ptr<draft::Drafter> Model::make_native_drafter(draft::Kind kind,
                                                           const draft::Settings& settings,
                                                           int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Model::bind_drafter(draft::Drafter* drafter) {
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

models::ElasticKvArgs Model::make_elastic_kv_args(std::array<Stream, 2>& aux_streams) noexcept {
    aux_streams = {
        state_->aux_stream ? state_->aux_stream.get() : nullptr,
        state_->draft_bg_stream ? state_->draft_bg_stream.get() : nullptr,
    };
    const bool is_wddm = cfg_.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg_.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{
                  vram::steady_floor_bytes(is_wddm, cfg_.facts.vram_bytes)};
    return models::ElasticKvArgs{
        .moe_cache = weights_ ? &weights_->moe_cache : nullptr,
        .spill_moe = weights_ ? weights_->spill_moe.get() : nullptr,
        .model = this,
        .drafter = drafter_,
        .stream = stream_.get(),
        .aux_sync_streams = aux_streams,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .is_wddm = is_wddm,
        .log_prefix = "qwen4",
    };
}

void Model::allocate_state(int ctx_tokens, int initial_ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    models::PagedKv& kv = state_->kv;
    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    kv.page_tokens = pt;
    kv.max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = kv.format;
    const bool sealed = kv::is_sealed(fmt);
    const int padded_ctx = checked::narrow<int>(checked::round_up(ctx_tokens, pt));
    const int max_pages = padded_ctx / pt;
    const KvLayerBytes max_b = single_layer_kv_bytes(fmt, padded_ctx, model_);
    const KvLayerBytes page_b = single_layer_kv_bytes(fmt, pt, model_);
    const bool use_kv_res = cfg_.memory_plan.uses_kv_resident() && !sealed && kv.num_layers > 0;
    const int res_pages = use_kv_res ? cfg_.memory_plan.resident_pages : 0;
    const KvLayerBytes kv_alloc_b =
        use_kv_res ? single_layer_kv_bytes(fmt, res_pages * pt, model_) : max_b;
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;

    kv.max_pages = max_pages;
    kv.k_page_bytes = page_b.k;
    kv.v_page_bytes = page_b.v;
    kv.aux_page_bytes = page_b.aux;
    kv.index_page_bytes = page_b.pool;

    const auto n_full_u = static_cast<std::size_t>(std::max(0, kv.num_layers));
    kv.resident.release();
    kv.k_heaps.clear();
    kv.v_heaps.clear();
    kv.aux_heaps.clear();
    kv.index_heaps.clear();
    kv.k_heaps.resize(n_full_u);
    kv.v_heaps.resize(n_full_u);
    kv.aux_heaps.resize(n_full_u);
    kv.index_heaps.resize(n_full_u);
    kv.k_ptrs.assign(n_full_u, nullptr);
    kv.v_ptrs.assign(n_full_u, nullptr);
    kv.aux_ptrs.assign(n_full_u, nullptr);
    kv.index_ptrs.assign(n_full_u, nullptr);

    for (std::size_t fi = 0; fi < n_full_u; ++fi) {
        kv.k_heaps[fi].reserve(kv_alloc_b.k);
        kv.k_ptrs[fi] = kv.k_heaps[fi].base();
        kv.v_heaps[fi].reserve(kv_alloc_b.v);
        kv.v_ptrs[fi] = kv.v_heaps[fi].base();
        if (kv_alloc_b.aux > 0) {
            kv.aux_heaps[fi].reserve(kv_alloc_b.aux);
            kv.aux_ptrs[fi] = kv.aux_heaps[fi].base();
        }
        kv.index_heaps[fi].reserve(max_b.pool);
        kv.index_ptrs[fi] = kv.index_heaps[fi].base();
        if (use_kv_res) {
            kv.k_heaps[fi].grow(kv_alloc_b.k, kv_alloc_b.k);
            CUDA_CHECK(cudaMemsetAsync(kv.k_ptrs[fi], 0, kv_alloc_b.k, stream_.get()));
            kv.v_heaps[fi].grow(kv_alloc_b.v, kv_alloc_b.v);
            CUDA_CHECK(cudaMemsetAsync(kv.v_ptrs[fi], 0, kv_alloc_b.v, stream_.get()));
            if (kv_alloc_b.aux > 0) {
                kv.aux_heaps[fi].grow(kv_alloc_b.aux, kv_alloc_b.aux);
                CUDA_CHECK(cudaMemsetAsync(kv.aux_ptrs[fi], 0, kv_alloc_b.aux, stream_.get()));
            }
        }
    }

    const int total_slots = std::max(1, state_->slots.max_slots + state_->slots.checkpoint_slots);
    kv.sink_slot_stride_bytes = math::align_up(sb, k_align_bytes);
    kv.win_slot_stride_bytes = math::align_up(wb, k_align_bytes);
    state_->qsa_tail_slot_stride = static_cast<int64_t>(qsa_tail_slot_stride_elems(model_));
    state_->gdn_conv_slot_stride =
        static_cast<int64_t>(math::align_up(gdn_conv_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_layer_stride =
        static_cast<int64_t>(math::align_up(gdn_rec_layer_elems(model_), std::size_t{64}));
    state_->gdn_rec_slot_stride =
        static_cast<int64_t>(state_->num_gdn) * state_->gdn_rec_layer_stride;
    state_->ple_conv_slot_stride =
        static_cast<int64_t>(ple_conv_slot_stride_elems(model_, state_->has_ple));

    kv.k_sink_ptrs.assign(n_full_u, nullptr);
    kv.v_sink_ptrs.assign(n_full_u, nullptr);
    kv.k_win_ptrs.assign(n_full_u, nullptr);
    kv.v_win_ptrs.assign(n_full_u, nullptr);
    if (sealed && n_full_u > 0) {
        const std::size_t sink_layer_b =
            static_cast<std::size_t>(total_slots) * kv.sink_slot_stride_bytes;
        const std::size_t win_layer_b =
            static_cast<std::size_t>(total_slots) * kv.win_slot_stride_bytes;
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(n_full_u);
        std::vector<std::size_t> vs_off(n_full_u);
        std::vector<std::size_t> kw_off(n_full_u);
        std::vector<std::size_t> vw_off(n_full_u);
        for (std::size_t fi = 0; fi < n_full_u; ++fi) {
            ks_off[fi] = weights::bump_offset(b, sink_layer_b, k_align_bytes);
            vs_off[fi] = weights::bump_offset(b, sink_layer_b, k_align_bytes);
            kw_off[fi] = weights::bump_offset(b, win_layer_b, k_align_bytes);
            vw_off[fi] = weights::bump_offset(b, win_layer_b, k_align_bytes);
        }
        state_->kv_fixed_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        for (std::size_t fi = 0; fi < n_full_u; ++fi) {
            kv.k_sink_ptrs[fi] = state_->kv_fixed_arena.at(ks_off[fi]);
            kv.v_sink_ptrs[fi] = state_->kv_fixed_arena.at(vs_off[fi]);
            kv.k_win_ptrs[fi] = state_->kv_fixed_arena.at(kw_off[fi]);
            kv.v_win_ptrs[fi] = state_->kv_fixed_arena.at(vw_off[fi]);
        }
    }

    {
        const std::size_t tail_layer_b = static_cast<std::size_t>(total_slots) *
                                         static_cast<std::size_t>(state_->qsa_tail_slot_stride) *
                                         sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(n_full_u);
        for (std::size_t fi = 0; fi < n_full_u; ++fi) {
            t_off[fi] = weights::bump_offset(b, tail_layer_b, k_align_bytes);
        }
        state_->qsa_tail_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        for (std::size_t fi = 0; fi < n_full_u; ++fi) {
            state_->qsa_k_tail[fi] =
                reinterpret_cast<float*>(state_->qsa_tail_arena.at(t_off[fi]));
        }
    }

    const bool has_vmm = cuda::vmm_supported();
    if (cfg_.kv_grow && !has_vmm) {
        perf::state().note("vmm_fallback", "qwen4: VMM unavailable; disabled --kv-grow");
    }
    const int want_init = initial_ctx_tokens > 0 ? std::clamp(initial_ctx_tokens, 16, ctx_tokens)
                                                 : k_kv_grow_init_tokens;
    state_->kv_grow_active = cfg_.kv_grow && has_vmm && ctx_tokens > want_init;
    kv.init_mapped_ctx = state_->kv_grow_active ? want_init : ctx_tokens;
    kv.init_mapped_pages = std::max(1, math::ceil_div(kv.init_mapped_ctx, pt));
    if (use_kv_res) {
        const int budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
        const int top_blocks = std::max(1, budget / std::max(1, ratio));
        const int prefill_cap =
            std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        const int stage_pages =
            std::max(math::ceil_div(prefill_cap, pt) + 2, math::ceil_div(budget, pt) + 2);
        std::vector<models::KvResidentPlaneSpec> planes(
            n_full_u, models::KvResidentPlaneSpec{page_b.k, page_b.v, page_b.aux});
        kv.resident.init(
            models::KvResidentConfig{
                .num_layers = kv.num_layers,
                .max_pages = max_pages,
                .resident_pages = res_pages,
                .initial_pages = kv.init_mapped_pages,
                .max_active_slots = std::max(1, state_->slots.max_slots),
                .sparse_block_tokens = ratio,
                .max_selected_blocks_per_row = top_blocks,
                .max_step_rows = gpu::kv_resident_max_step_rows(
                    state_->fitted_spec_verify_rows, k_max_decode_m, state_->slots.max_slots),
                .prefill_stage_pages = stage_pages,
                .planes = planes,
                .headroom_bytes = vram::k_min_host_headroom_bytes,
            },
            stream_.get());
    }
    kv.mapped_ctx = 0;
    kv.mapped_pages = 0;
    {
        std::array<Stream, 2> aux{};
        (void)kv.grow_pages(kv.init_mapped_pages, 0, make_elastic_kv_args(aux));
    }

    {
        const std::size_t conv_b = static_cast<std::size_t>(total_slots) *
                                   static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                   sizeof(float);
        const std::size_t rec_total_b = static_cast<std::size_t>(total_slots) *
                                        static_cast<std::size_t>(state_->gdn_rec_slot_stride) *
                                        sizeof(float);
        Bump b = Bump::measure();
        std::array<std::vector<std::size_t>, 2> c_off{};
        for (int bank = 0; bank < 2; ++bank) {
            c_off[static_cast<std::size_t>(bank)].resize(static_cast<std::size_t>(state_->num_gdn));
            for (int g = 0; g < state_->num_gdn; ++g) {
                c_off[static_cast<std::size_t>(bank)][static_cast<std::size_t>(g)] =
                    weights::bump_offset(b, conv_b, k_align_bytes);
            }
        }
        const std::size_t rec_base_off =
            rec_total_b > 0 ? weights::bump_offset(b, rec_total_b, k_align_bytes) : 0;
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
            state_->gdn_rec[gi] =
                state_->gdn_rec_base + gi * static_cast<std::size_t>(state_->gdn_rec_layer_stride);
        }

        cuda::clear_l2_access_window(stream_.get());
        if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
        const std::size_t per_slot_rec_bytes =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        const std::size_t per_slot_gdn_bytes =
            per_slot_rec_bytes + static_cast<std::size_t>(state_->num_gdn) *
                                     static_cast<std::size_t>(state_->gdn_conv_slot_stride) *
                                     sizeof(float);
        state_->l2_persist.configure(
            l2::PersistBudget{
                .enabled =
                    cfg_.profile.precision.paths.l2_persist_state,
                .l2_bytes = cfg_.facts.l2_bytes,
                .persisting_l2_max_bytes = cfg_.facts.persisting_l2_max_bytes,
                .access_policy_max_window_bytes = cfg_.facts.access_policy_max_window_bytes,
            },
            state_->gdn_rec_base, per_slot_rec_bytes, per_slot_gdn_bytes, stream_.get(),
            state_->aux_stream ? state_->aux_stream.get() : nullptr);
    }

    if (state_->has_ple) {
        const std::size_t ple_b = static_cast<std::size_t>(total_slots) *
                                  static_cast<std::size_t>(state_->ple_conv_slot_stride) *
                                  sizeof(float);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes), stream_.get());
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const bool has_drafter = cfg_.enable_spec || drafter_ != nullptr;
    const int stash_rows = resolve_gdn_stash_rows(
        state_->slots.max_slots, state_->fitted_spec_verify_rows, has_drafter);
    allocate_gdn_stash(stash_rows);

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const seppia::kernels::head::WorkspaceBytes hwb = seppia::kernels::head::workspace_bytes(k_max_step_rows);
        const seppia::kernels::moe::Shape mshape = nn::moe_shape(model_);
        seppia::kernels::moe::WorkspaceBytes mwb = seppia::kernels::moe::workspace_bytes(
            nn::moe_launch_config(cfg_.facts, cfg_.profile.precision.paths), k_max_step_rows, 0, mshape);
        mwb.scratch_bytes =
            std::max(mwb.scratch_bytes,
                     seppia::kernels::moe::nvfp4_bf16tc_scratch_bytes(k_max_step_rows, mshape));
        const seppia::kernels::dense::WorkspaceBytes rwb = seppia::kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, seppia::kernels::dense::k_max_batch_decode_m,
            mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_step_in = weights::bump_offset(b, sizeof(StepInDev), k_align_bytes);
        const std::size_t o_step_out = weights::bump_offset(b, sizeof(StepOutDev), k_align_bytes);
        const std::size_t o_tree_spec =
            weights::bump_offset(b, sizeof(seppia::kernels::TreeSpec), k_align_bytes);
        const std::size_t o_emb = weights::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc = weights::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log = weights::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4, k_align_bytes);
        const std::size_t o_arg =
            weights::bump_offset(b, static_cast<std::size_t>(k_max_step_rows) * sizeof(int32_t),
                               k_align_bytes);
        const std::size_t o_tk_ids = weights::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_vals = weights::bump_offset(
            b, static_cast<std::size_t>(k_max_step_rows) * k_graph_top_k * sizeof(float),
            k_align_bytes);
        const std::size_t o_acc =
            weights::bump_offset(b, sizeof(seppia::kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = weights::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = weights::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const std::size_t o_ptok =
            weights::bump_offset(b, k_max_step_rows * sizeof(int32_t), k_align_bytes);
        const int bm_words = seppia::kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = seppia::kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = weights::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0 ? static_cast<std::size_t>(k_max_step_rows) *
                                static_cast<std::size_t>(num_taps_) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                          : 0;
        const std::size_t o_taps = taps_b > 0 ? weights::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? weights::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? weights::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? weights::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? weights::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gdn_ct_bytes =
            state_->num_gdn > 0 ? static_cast<std::size_t>(total_slots) *
                                      static_cast<std::size_t>(gdn_vh) * sizeof(int32_t)
                                : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? weights::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        state_->fixed_io_arena.resize(b.used_bytes(k_align_bytes), stream_.get());
        state_->step_in_dev = reinterpret_cast<StepInDev*>(state_->fixed_io_arena.at(o_step_in));
        state_->step_out_dev = reinterpret_cast<StepOutDev*>(state_->fixed_io_arena.at(o_step_out));
        state_->dev_tree_spec =
            reinterpret_cast<seppia::kernels::TreeSpec*>(state_->fixed_io_arena.at(o_tree_spec));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_topk_ids = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tk_ids));
        state_->dev_topk_vals = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_tk_vals));
        state_->dev_accept =
            reinterpret_cast<seppia::kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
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
        state_->step_io.allocate(false, "qwen4: StepIn/StepOut fell back to pageable host memory");
    }

    {
        const std::size_t bm_words = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words);
        auto layout_io = [&](Bump& b) {
            state_->host_tree_meta_pinned = b.alloc<draft::TreeDraftMeta>(1, k_align_bytes);
            state_->host_tree_spec_ring[0] = b.alloc<seppia::kernels::TreeSpec>(1, k_align_bytes);
            state_->host_tree_spec_ring[1] = b.alloc<seppia::kernels::TreeSpec>(1, k_align_bytes);
            state_->host_out_token_pinned = b.alloc<int32_t>(1, k_align_bytes);
            state_->host_accept_pinned = b.alloc<seppia::kernels::head::AcceptResult>(1, k_align_bytes);
            state_->host_draft_count_pinned = b.alloc<int32_t>(1, k_align_bytes);
            state_->host_draft_tokens_pinned =
                b.alloc<int32_t>(static_cast<std::size_t>(k_max_step_rows), k_align_bytes);
            state_->host_ple_prev_ring = b.alloc<int32_t>(512, k_align_bytes);
            state_->host_bitmask_pinned = b.alloc<uint32_t>(bm_words, k_align_bytes);
        };
        Bump measure = Bump::measure();
        layout_io(measure);
        const std::size_t io_bytes = measure.used_bytes(k_align_bytes);
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        Bump bind = Bump::over(state_->io_pinned.data(), io_bytes);
        layout_io(bind);
        state_->ple_prev_ring_slot = 0;
    }

    if (state_->has_ple) {
        drain_ple_staging();
        state_->ple_prefetch.drain();
        if (state_->ple_copy_stream) cuda::sync_setup(state_->ple_copy_stream.get());
        CUDA_CHECK(cudaGetDevice(&state_->ple_device_id));
        state_->ple_ring.reset();
        state_->tree_spec_shadow_src = {nullptr, nullptr};
        state_->ple_row_bytes = weights_->ple_table.host.row_bytes();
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
            const int n_heads = weights_->ple_table.params.n_heads;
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
    } else {
        CUDA_CHECK(cudaGetDevice(&state_->ple_device_id));
    }
}

std::size_t Model::measure_decode_scratch_bytes(int max_batch_rows) const {
    std::size_t decode_bytes = 4096;
    const bool has_drafter = cfg_.enable_spec || drafter_ != nullptr;
    const int cap_rows = std::clamp(
        std::max(max_batch_rows,
                 resolve_gdn_stash_rows(state_->slots.max_slots, state_->fitted_spec_verify_rows,
                                        has_drafter)),
        1, k_max_step_rows);
    const uint8_t base_probe_flags = static_cast<uint8_t>(
        (edit_plan_.is_active() ? k_step_flag_cvec_steer : uint8_t{0}) | k_step_flag_sparse_qsa |
        (state_->kv.resident.is_active() ? k_step_flag_kv_resident : uint8_t{0}));

    auto probe = [&](const models::StepKey& key) {
        nn::Ctx m = nn::Ctx::measure();
        forward_step(m, key, nullptr);
        decode_bytes = std::max(decode_bytes, m.total_bytes());
    };

    constexpr std::array<uint8_t, 3> k_heads = {
        static_cast<uint8_t>(models::StepHeadKind::dense_logits),
        static_cast<uint8_t>(models::StepHeadKind::pruned_argmax),
        static_cast<uint8_t>(models::StepHeadKind::pruned_topk),
    };

    for (int m = 1; m <= std::min(cap_rows, k_max_decode_m); ++m) {
        for (uint8_t hk : k_heads) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(make_step_key(m, hk, models::StepKind::linear_decode, flags));
                probe(make_step_key(m, hk, models::StepKind::solo_verify_only, flags));
            }
        }
    }

    if (k_evict_tree_m <= cap_rows) {
        for (uint8_t hk : {static_cast<uint8_t>(models::StepHeadKind::pruned_argmax),
                           static_cast<uint8_t>(models::StepHeadKind::pruned_topk)}) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                probe(make_step_key(k_evict_tree_m, hk, models::StepKind::solo_drafter_mega, flags));
            }
        }
    }

    for (uint8_t br : k_step_row_buckets) {
        if (static_cast<int>(br) > cap_rows) continue;
        const int probe_slots =
            std::min<int>(std::max(1, state_->slots.max_slots), static_cast<int>(br));
        for (uint8_t hk : k_heads) {
            for (uint8_t paged_bit : {uint8_t{0}, k_step_flag_paged}) {
                const uint8_t flags = static_cast<uint8_t>(paged_bit | base_probe_flags);
                const bool is_dense =
                    hk == static_cast<uint8_t>(models::StepHeadKind::dense_logits);
                if (static_cast<int>(br) > k_max_decode_m && !is_dense) {
                    probe(make_step_key(br, hk, models::StepKind::solo_verify_only, flags));
                }
                if (br == k_max_decode_m && !is_dense) {
                    probe(make_step_key(br, hk, models::StepKind::solo_drafter_mega, flags));
                }
                if (paged_bit != 0u && static_cast<int>(br) <= std::max(1, max_batch_rows)) {
                    probe(make_step_key(br, hk, models::StepKind::batch_verify, flags, probe_slots));
                    if (is_dense) {
                        const uint8_t mod_bm_flags = static_cast<uint8_t>(
                            flags | k_step_flag_has_modifiers | k_step_flag_has_bitmask);
                        probe(make_step_key(br, hk, models::StepKind::batch_verify, mod_bm_flags,
                                            probe_slots));
                        if (static_cast<int>(br) <= 16) {
                            probe(make_step_key(br, k_head_prefill_last,
                                                models::StepKind::batch_verify, flags, 1));
                        }
                    }
                }
            }
        }
    }
    return decode_bytes;
}

std::size_t Model::measure_step_scratch_bytes(const models::StepKey& key) const {  // dead-wiring-ok: test-hook
    nn::Ctx m = nn::Ctx::measure();
    forward_step(m, key, nullptr);
    return m.total_bytes();
}

std::size_t Model::measure_prefill_scratch_bytes(int m_chunk, int hc_mode_tokens) const {
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
    HcPrefillCache hc_cache = init_hc_prefill_cache(mp, m_chunk, hc_mode_tokens);
    HcPrefillCache* const hc_cache_ptr = hc_cache.enabled ? &hc_cache : nullptr;
    auto hc_norm =
        hc_cache.enabled ? nn::Tensor<__nv_bfloat16>{} : mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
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
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr, true,
                  false, nullptr, nullptr, nullptr, 0, nullptr, {}, nullptr, hc_cache_ptr,
                  next_layer_hc(il, model_.num_layers));
    }
    {
        bool dummy_q8 = false;
        (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0, -1,
                         dummy_q8, hc_cache_ptr);
    }
    const int head_rows = std::min(std::max(1, state_->slots.max_slots), k_lm_head_strip_rows);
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

void Model::allocate_scratch() {
    const int raw_batch_rows =
        std::max({1, state_->slots.max_slots, state_->fitted_spec_verify_rows});
    const int max_batch_rows =
        std::max(raw_batch_rows, static_cast<int>(pick_step_row_bucket(raw_batch_rows)));
    state_->decode_scratch.resize(measure_decode_scratch_bytes(max_batch_rows), stream_.get());

    int cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    if (state_->kv.max_ctx > 0) cap = std::min(cap, state_->kv.max_ctx);
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    const std::size_t peak_prefill = measure_prefill_peak_for_cap(
        cap, [&](int m) { return measure_prefill_scratch_bytes(m); });
    state_->prefill_chunk_cap = cap;
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}), stream_.get());
}

void Model::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens <= state_->kv.mapped_ctx) return;
    const int target =
        std::min(state_->kv.max_ctx, math::align_up(needed_tokens, k_kv_grow_step_tokens));
    const int target_pages = math::ceil_div(target, state_->kv.page_tokens);
    (void)grow_kv_pages(target_pages);
}

void Model::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    if (!state_ || new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= state_->kv.max_ctx) return;
    state_->kv.clamp_max_ctx(new_max_ctx_tokens);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(state_->kv.max_ctx, ratio);
}

void Model::clear_caches() {
    clear_all_graphs();
    if (vision_) vision_->release_scratch();
    if (drafter_) drafter_->clear_caches();
}

bool Model::sleep_to_ram(std::size_t ram_floor_bytes) {
    if (!weights_) return false;
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    clear_caches();
    cuda::sync_setup(stream_.get());
    return weights_->heap.park_to_host(stream_.get(), ram_floor_bytes);
}

bool Model::wake_from_ram() {
    return weights_ != nullptr && weights_->heap.restore_from_host(stream_.get());
}

bool Model::can_use_pruned_unembed() const noexcept {
    return weights_ != nullptr &&
           models::PrunedHead::can_use(cfg_.use_pruned_unembed, weights_->lm_head);
}

void Model::init_pruned_unembed() {
    if (weights_ == nullptr) return;
    (void)state_->pruned_unembed.try_init(
        cfg_.use_pruned_unembed, weights_->lm_head, model_.vocab_size, cfg_.facts, stream_.get(),
        cfg_.vram_floor_bytes, "qwen4: insufficient free VRAM for pruned unembed index");
}

void Model::reset_state() {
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
    if (state_->kv.resident.is_active()) {
        state_->kv.resident.reset_maps(stream_.get());
    }
    for (int f = 0; f < state_->kv.num_layers; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const std::size_t mapped_b = state_->kv.index_heaps[fi].mapped_bytes();
        if (mapped_b > 0 && state_->kv.index_ptrs[fi] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->kv.index_ptrs[fi], 0, mapped_b, stream_.get()));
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
    state_->slots.clear_slot(0);
    state_->cur_pos = 0;
    state_->rope_pos_delta.fill(0);
}

void Model::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    models::copy_logits_to_host(logits_dev, out_host, model_.vocab_size, stream_.get());
}

}  // namespace seppia::models::qwen4
