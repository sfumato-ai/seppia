#include "models/nemochonk/nemochonk.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "models/common/registry.h"
#include "models/nemochonk/internal.h"
#include "spec/dflash2/config.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/mtp.h"
#include "models/nemochonk/state.h"
#include "models/nemochonk/vision.h"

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

void report_moe_cache_stats(const Weights& w, Stream stream) noexcept {
    if (stream == nullptr) return;
    seppia::kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.is_backed()) continue;
        seppia::kernels::moe::cache::Stats st{};
        if (cudaMemcpyAsync(&st, lw.moe.cache.stats, sizeof(st), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream);
        sum.hits += st.hits;
        sum.misses += st.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "nemochonk: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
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
    (void)require_kv_format(cfg_.profile.precision.kv);
    state_->q8_workspace = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(state_->q8_workspace.data(),
                                              state_->q8_workspace.bytes(), stream_.get());

    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != weights::edit::Kind::steer) {
            throw std::invalid_argument(
                "nemochonk: --ablate is not supported on NemoChonk models");
        }
        for (const weights::edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "nemochonk: attention-branch steering is not supported on NemoChonk models");
            }
        }
        for (const weights::edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument(
                    "nemochonk: --ablate is not supported on NemoChonk models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "nemochonk: only pre-scaled GGUF control vectors are supported");
            }
        }
    }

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
    const int max_ctx = std::max(cfg_.max_ctx_tokens, pt);
    const int res_pages = math::ceil_div(max_ctx, pt);
    const int init_tokens =
        (cfg_.kv_grow && cuda::vmm_supported()) ? std::min(max_ctx, k_kv_grow_init_tokens) : max_ctx;
    const int init_pages = std::clamp(math::ceil_div(init_tokens, pt), 1, res_pages);
    allocate_state_core(max_ctx, 1, res_pages, init_pages, 0);
    weights_->moe_cache.bind_dispatch_owner(this);
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&kv_.reservoir);
    }

    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, has_s8tc_moe, true);
}

Model::~Model() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        weights_->spill_moe->abort();
    }
    if (state_ != nullptr) {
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
            report_moe_cache_stats(*weights_, stream_.get());
        }
        cuda::drain_teardown(stream_.get());
    }
    slots_.drain_uploads();
    kv_.resident.release();
}

std::size_t Model::kv_bytes_for(int ctx_tokens) const noexcept {
    const ArchConfig& arch = weights_->arch;
    const KvLayerBytes lb = single_layer_kv_bytes(kv_.format, ctx_tokens, model_);
    std::size_t total = static_cast<std::size_t>(arch.schedule.num_dsa) * lb.sum();
    if (kv::is_sealed(kv_.format)) {
        total += static_cast<std::size_t>(arch.schedule.num_dsa) *
                 (2u * seppia::kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                  2u * seppia::kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim));
    }
    total += slot_gdp_bytes(arch);
    return total;
}

draft::SharedWeights Model::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = model_.vocab_size,
        .image_placeholder_token_id = weights_->arch.vision.image_token_id,
        .embed_on_host = weights_->embed_on_host,
        .q8_workspace_dev = state_ ? state_->q8_workspace.data() : nullptr,
        .q8_workspace_bytes = state_ ? state_->q8_workspace.bytes() : 0,
    };
}

SpillStats Model::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    return models::summarize_spill_stats(weights_->moe_cache, weights_->spill_moe.get(),
                                        cfg_.memory_plan);
}

}  // namespace seppia::models::nemochonk
