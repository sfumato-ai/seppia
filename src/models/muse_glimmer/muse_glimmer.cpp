#include "models/muse_glimmer/muse_glimmer.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "seppia/gpu.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Runtime>(cfg, std::move(edit_plan));
}

kv::Format require_kv_format(kv::Format fmt) {
    if (!is_supported_kv_format(fmt)) {
        throw std::invalid_argument(
            "muse_glimmer: unsupported --kv format '" + std::string(kv::name_of(fmt)) +
            "'; supported formats: " + std::string(k_supported_kv_formats));
    }
    return fmt;
}

}  // namespace

void register_family() { models::register_factory(ArchFamily::muse_glimmer, &make_runtime); }

Runtime::Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : default_model_config()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    (void)require_kv_format(cfg_.profile.precision.kv);
    cfg_.profile.precision.paths.pdl = gpu::PdlMode::off;

    weights_ = load_weights_impl();
    model_ = weights_->arch.to_model_config();

    if (edit_plan_.is_active()) {
        const int n_layers = weights_->arch.num_layers;
        if (static_cast<int>(edit_plan_.attn.size()) > n_layers ||
            static_cast<int>(edit_plan_.mlp.size()) > n_layers) {
            throw std::invalid_argument(
                "muse_glimmer: edit plan exceeds model layer count (" + std::to_string(n_layers) +
                ")");
        }
    }

    const int pt = kernels::attn::k_kv_page_tokens;
    const int native_max = weights_->arch.max_pos_tokens > 0 ? weights_->arch.max_pos_tokens
                                                             : std::max(cfg_.max_ctx_tokens, pt);
    const int max_ctx = std::clamp(cfg_.max_ctx_tokens, pt, std::max(pt, native_max));
    const int res_pages = math::ceil_div(max_ctx, pt);
    const int init_tokens =
        (cfg_.kv_grow && cuda::vmm_supported()) ? std::min(max_ctx, k_kv_grow_init_tokens) : max_ctx;
    const int init_pages = std::clamp(math::ceil_div(init_tokens, pt), 1, res_pages);
    allocate_state_core(max_ctx, 1, res_pages, init_pages, 0);

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath;
        if (cfg_.vision_path.has_value() && !cfg_.vision_path->empty()) {
            if (has_vision_weights(*cfg_.vision_path)) {
                vpath = *cfg_.vision_path;
            } else {
                throw std::invalid_argument(
                    "muse_glimmer: explicit --vision-path has no valid vision weights");
            }
        } else {
            vpath = find_vision_weights(cfg_.model_path);
        }
        if (vpath.has_value()) {
            const bool allow_res = (cfg_.vision_mode == gpu::VisionMode::resident);
            vision_ = std::make_unique<VisionEncoder>(*vpath, VisionConfig{}, model_.hidden,
                                                      cfg_.facts, paths(), stream_.get(),
                                                      allow_res);
        } else if (cfg_.is_vision_explicit) {
            throw std::invalid_argument(
                "muse_glimmer: explicit vision requested (--vision) but no vision weights were "
                "found");
        }
    }

    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, false, false);
}

image::GridSpec Runtime::vision_grid() const noexcept {
    return vision_ ? vision_grid_spec(vision_->config()) : vision_grid_spec();
}

Runtime::~Runtime() noexcept {
    if (stream_.get() != nullptr) {
        step_graphs_.clear(stream_.get());
        cuda::drain_teardown(stream_.get());
    }
}

std::size_t Runtime::kv_bytes_for(int ctx_tokens) const noexcept {
    const ArchParams& a = weights_->arch;
    const std::size_t full_b =
        static_cast<std::size_t>(a.num_full_layers()) *
        kernels::attn::gqa_visit_bytes(state_->kv_fmt, ctx_tokens, a.kv_heads, a.head_dim);
    std::size_t total = full_b + swa_ring_slot_bytes(a);
    if (kv::is_sealed(state_->kv_fmt)) {
        total += static_cast<std::size_t>(a.num_full_layers()) *
                 (2u * kernels::attn::gqa_seal_sink_bytes(a.kv_heads, a.head_dim) +
                  2u * kernels::attn::gqa_seal_win_bytes(a.kv_heads, a.head_dim));
    }
    return total;
}

draft::SharedWeights Runtime::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = weights_->arch.vocab_size,
        .image_placeholder_token_id = k_image_token_id,
        .embed_on_host = weights_->embed_on_host,
    };
}

void Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    tap_slot_.assign(static_cast<std::size_t>(weights_->arch.num_layers), -1);
    num_taps_ = 0;
    if (drafter_ == nullptr) {
        state_->taps_arena = cuda::Arena{};
        state_->dev_taps = nullptr;
        state_->dev_taps_max_rows = 0;
        state_->dev_taps_num_taps = 0;
        state_->prefill_taps_arena = cuda::Arena{};
        state_->dev_prefill_taps = nullptr;
        state_->dev_prefill_taps_cap_rows = 0;
        invalidate_step_graphs();
        return;
    }
    if (weights_->embed_on_host && drafter_->kind() == draft::Kind::dflash2) {
        SEPPIA_CHECK(weights_->embed.format == weights::DenseFormat::bf16,
                     "muse_glimmer::bind_drafter: DFlash2 with pinned host-staged embed requires "
                     "BF16 or UVA-mapped embed_tokens");
    }
    const std::span<const int> requested = drafter_->requested_tap_layers();
    for (int i = 0; i < static_cast<int>(requested.size()); ++i) {
        const int lid = requested[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(lid >= 0 && lid < weights_->arch.num_layers,
                     "muse_glimmer::bind_drafter: tap layer index out of range");
        tap_slot_[static_cast<std::size_t>(lid)] = i;
    }
    num_taps_ = static_cast<int>(requested.size());
    ensure_taps_buffers();
    invalidate_step_graphs();
}

int Runtime::prefill_chunk_cap(bool for_init) const noexcept {
    const bool is_nvfp4 =
        weights_ != nullptr && !weights_->blocks.empty() &&
        weights_->blocks[0].mlp.fc2.w.format == weights::DenseFormat::nvfp4;
    const bool roomy_vram = cfg_.facts.vram_bytes >= (std::size_t{26} << 30);
    const int max_chunk =
        (roomy_vram || is_nvfp4) ? 2048 : ((!for_init && drafter_ == nullptr) ? 1024 : 512);
    return std::clamp(cfg_.profile.prefill_chunk_tokens, 64, max_chunk);
}

std::size_t Runtime::finalize_reserve_bytes() const noexcept {
    std::size_t total = std::size_t{256} << 20;
    if (cfg_.use_pruned_unembed && !state_->pruned_unembed.ready) {
        total += state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
    }
    try {
        const int chunk = prefill_chunk_cap(true);
        const std::size_t need = measure_prefill_scratch_bytes(chunk);
        const std::size_t have = state_->decode_scratch.capacity_bytes();
        if (need > have) total += (need - have);
    } catch (...) {
    }
    return total;
}

}  // namespace seppia::models::muse_glimmer
