#include "models/nemochonk/nemochonk.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "models/common/registry.h"
#include "models/nemochonk/internal.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/vision.h"
#include "spec/dflash2/config.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg, weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}

}  // namespace

void register_family() { models::register_factory(ArchFamily::nemochonk, &make_runtime); }

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : default_nano_model_config()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    (void)kv::require_format(cfg_.profile.precision.kv, "nemochonk");
    state_->q8_workspace = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes(), stream_.get());

    models::validate_mlp_steer_only(edit_plan_, "nemochonk");

    weights_ = load_weights(cfg_, model_, stream_.get());
    model_ = weights_->arch.base;

    if (edit_plan_.is_active()) {
        const int n_blocks = static_cast<int>(weights_->layers.size());
        for (int b = 0; b < n_blocks; ++b) {
            if (weights_->layers[static_cast<std::size_t>(b)].ffn == FfnKind::none &&
                edit_plan_.mlp_at(b).is_active()) {
                throw std::invalid_argument(
                    "nemochonk: control vector targets FFN-less GDP block " + std::to_string(b));
            }
        }
    }

    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        vision_ = std::make_unique<VisionEncoder>(
            *cfg_.vision_path, weights_->arch.vision, model_.hidden, cfg_.facts, cfg_.profile.precision.paths,
            stream_.get(), cfg_.vision_mode == gpu::VisionMode::resident, cfg_.vision_layout);
    }

    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    kv_.format = cfg_.profile.precision.kv;
    kv_.page_tokens = pt;
    kv_.num_layers = weights_->arch.schedule.num_dsa;
    state_->num_dsa = weights_->arch.schedule.num_dsa;
    state_->num_gdp = weights_->arch.schedule.num_gdp;
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&kv_.reservoir);
    }

    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, has_s8tc_moe, true);

    kv_pool_ = &kv_;
    kv_resident_ = &kv_.resident;
    slot_sampler_ = &sampler_;
    weight_heap_ = &weights_->heap;
    moe_tier_.cache = &weights_->moe_cache;
    moe_tier_.spill = weights_->spill_moe.get();
    moe_tier_.plan = &cfg_.memory_plan;
    moe_tier_.graphs = &step_graphs_;
    moe_tier_.stream = stream_.get();
    moe_ = &moe_tier_;

    const ArchConfig& arch = weights_->arch;
    const KvLayerBytes page_b = single_layer_kv_bytes(kv_.format, pt, model_);
    std::size_t fixed_b = slot_gdp_bytes(arch);
    if (kv::is_sealed(kv_.format)) {
        fixed_b += static_cast<std::size_t>(arch.schedule.num_dsa) *
                   (2u * seppia::kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                    2u * seppia::kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim));
    }

    info_.config = &model_;
    info_.facts = cfg_.facts;
    info_.paths = cfg_.profile.precision.paths;
    info_.stream = stream_.get();
    info_.edit_plan = &edit_plan_;
    info_.resolved_policy = &weights_->resolved_policy;
    info_.model_hash = weights_->hash;
    info_.family_name = "nemochonk";
    info_.default_model_id =
        model_.hidden >= 5000 ? "nemochonk-flash-422b-a24b" : "nemochonk-nano-95b-a7b";
    info_.caps = family().caps;
    info_.vocab_size = model_.vocab_size;
    info_.logits_row_stride = model_.vocab_size;
    info_.kv_format = kv_.format;
    info_.kv_page_tokens = pt;
    info_.kv_bytes_per_page = static_cast<std::size_t>(arch.schedule.num_dsa) * page_b.sum();
    info_.kv_fixed_bytes = fixed_b;
    info_.has_vision = (vision_ != nullptr);
    info_.vision_grid =
        vision_grid_spec(vision_ != nullptr ? vision_->config() : weights_->arch.vision);
    info_.supports_sliced_vision = true;
    info_.has_native_mtp = weights_->has_embedded_mtp;
    info_.verify_widths = k_verify_widths;
    info_.shared_weights = spec::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = model_.vocab_size,
        .image_placeholder_token_id = weights_->arch.vision.image_token_id,
        .embed_on_host = weights_->embed_on_host,
        .q8_workspace_dev = state_ ? state_->q8_workspace.data() : nullptr,
        .q8_workspace_bytes = state_ ? state_->q8_workspace.bytes() : 0,
    };
    sync_model_info();
}

void Model::sync_model_info() noexcept {
    info_.max_ctx_tokens = kv_.max_ctx;
    info_.pruned_unembed_active = pruned_head_.ready;
    info_.has_drafter = (drafter_ != nullptr);
    info_.kv_resident_active = kv_.resident.is_active();
    info_.supports_paged_solo_spec = !info_.kv_resident_active;
    info_.batch_spec = build_batch_spec();
    if (state_) {
        register_working_arenas({&state_->decode_scratch, &state_->prefill_scratch,
                                 &state_->prefill_io_arena, &state_->prefill_taps_arena});
        const int base = std::max(1, cfg_.profile.prefill_chunk_tokens);
        const int ceil = state_->prefill_chunk_ceiling.load(std::memory_order_acquire);
        set_effective_prefill_chunk_tokens(ceil > 0 ? std::min(base, ceil) : base);
    } else {
        register_working_arenas({});
        set_effective_prefill_chunk_tokens(std::max(1, cfg_.profile.prefill_chunk_tokens));
    }
    set_kv_memory_stats(kv_.kv_memory_stats());
    moe_tier_.refresh_stats();
}

std::size_t Model::deferred_working_bytes() const noexcept {
    if (weights_ == nullptr || state_ == nullptr || weights_->spill_moe == nullptr ||
        state_->prefill_scratch.capacity_bytes() > 0) {
        return 0;
    }
    const int min_chunk = std::max(moe::k_spill_max_decode_rows, 64);
    const std::size_t taps_b =
        (num_taps_ > 0 && model_.hidden > 0)
            ? static_cast<std::size_t>(min_chunk) * static_cast<std::size_t>(num_taps_) *
                  static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
            : std::size_t{0};
    return mem::sat_add(state_->deferred_prefill_base_bytes, taps_b);
}

Model::~Model() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->abort();
    }
    if (state_ != nullptr) {
        state_->prefill_tok_ring.teardown();
        if (state_->prefetch_stream_.get() != nullptr) {
            cuda::drain_teardown(state_->prefetch_stream_.get());
        }
        if (state_->shared_stream_.get() != nullptr) {
            cuda::drain_teardown(state_->shared_stream_.get());
        }
        if (stream_.get() != nullptr) {
            cuda::clear_l2_access_window(stream_.get());
        }
        state_->l2_persist.reset();
    }
    if (stream_.get() != nullptr) {
        step_graphs_.clear(stream_.get());
        if (weights_ != nullptr) {
            moe::report_cache_stats("nemochonk", weights_->layers, stream_.get());
        }
        cuda::drain_teardown(stream_.get());
    }
    slots_.drain_uploads();
    kv_.resident.release();
}

}  // namespace seppia::models::nemochonk
