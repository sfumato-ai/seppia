#include "models/muse_glimmer/muse_glimmer.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"
#include "seppia/gpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

std::unique_ptr<models::Model> make_model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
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

void register_family() { models::register_factory(ArchFamily::muse_glimmer, &make_model); }

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : default_model_config()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      graphs_enabled_(cfg.use_cuda_graphs) {
    (void)require_kv_format(cfg_.profile.precision.kv);
    cfg_.profile.precision.paths.pdl = false;
    CUDA_CHECK(cudaGetDevice(&device_index_));
    q8_workspace_ = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(q8_workspace_.data(), q8_workspace_.bytes(),
                                              stream_.get());

    load_weights();
    model_ = arch_.to_model_config();

    if (edit_plan_.is_active()) {
        const int n_layers = arch_.num_layers;
        if (static_cast<int>(edit_plan_.attn.size()) > n_layers ||
            static_cast<int>(edit_plan_.mlp.size()) > n_layers) {
            throw std::invalid_argument(
                "muse_glimmer: edit plan exceeds model layer count (" + std::to_string(n_layers) +
                ")");
        }
    }

    const int pt = seppia::kernels::attn::k_kv_page_tokens;
    const int native_max = arch_.max_pos_tokens > 0 ? arch_.max_pos_tokens
                                                    : std::max(cfg_.max_ctx_tokens, pt);
    const int max_ctx = std::clamp(cfg_.max_ctx_tokens, pt, std::max(pt, native_max));
    const int res_pages = math::ceil_div(max_ctx, pt);
    const int init_tokens =
        (cfg_.kv_grow && cuda::vmm_supported()) ? std::min(max_ctx, k_kv_grow_init_tokens) : max_ctx;
    const int init_pages = std::clamp(math::ceil_div(init_tokens, pt), 1, res_pages);
    allocate_state_core(max_ctx, 1, res_pages, init_pages, 0);

    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        const VisionConfig vcfg = parse_vision_config(*cfg_.vision_path, cfg_.model_path);
        vision_ = std::make_unique<VisionEncoder>(
            *cfg_.vision_path, vcfg, model_.hidden, cfg_.facts, paths(), stream_.get(),
            cfg_.vision_mode == gpu::VisionMode::resident, cfg_.vision_layout);
    }

    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, false, false);
}

vision::GridSpec Model::vision_grid() const noexcept {
    return vision_ ? vision_grid_spec(vision_->config()) : vision_grid_spec();
}

Model::~Model() noexcept {
    if (stream_.get() != nullptr) {
        step_graphs_.clear(stream_.get());
        slots_.drain_uploads();
        cuda::drain_teardown(stream_.get());
    }
}

std::size_t Model::kv_bytes_for(int ctx_tokens) const noexcept {
    const std::size_t full_b =
        static_cast<std::size_t>(arch_.num_full_layers()) *
        seppia::kernels::attn::gqa_visit_bytes(kv_.format, ctx_tokens, arch_.kv_heads,
                                               arch_.head_dim);
    std::size_t total = full_b + swa_ring_slot_bytes(arch_);
    if (kv::is_sealed(kv_.format)) {
        total += static_cast<std::size_t>(arch_.num_full_layers()) *
                 (2u * seppia::kernels::attn::gqa_seal_sink_bytes(arch_.kv_heads, arch_.head_dim) +
                  2u * seppia::kernels::attn::gqa_seal_win_bytes(arch_.kv_heads, arch_.head_dim));
    }
    return total;
}

draft::SharedWeights Model::shared_drafter_weights() const noexcept {
    const int32_t img_tok =
        (arch_.image_token_id >= 0 && arch_.image_token_id < arch_.vocab_size)
            ? arch_.image_token_id
            : 0;
    return draft::SharedWeights{
        .embed = embed_,
        .embed_norm_dev = nullptr,
        .unembed = lm_head_,
        .valid_vocab_size = arch_.vocab_size,
        .image_placeholder_token_id = img_tok,
        .embed_on_host = embed_on_host_,
        .q8_workspace_dev = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
    };
}

void Model::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    tap_slot_.assign(static_cast<std::size_t>(arch_.num_layers), -1);
    num_taps_ = 0;
    if (drafter_ == nullptr) {
        taps_arena_ = cuda::Arena{};
        dev_taps_ = nullptr;
        dev_taps_max_rows_ = 0;
        dev_taps_num_taps_ = 0;
        prefill_taps_arena_ = cuda::Arena{};
        dev_prefill_taps_ = nullptr;
        dev_prefill_taps_cap_rows_ = 0;
        invalidate_step_graphs();
        return;
    }
    if (embed_on_host_ && drafter_->kind() == draft::Kind::dflash2) {
        SEPPIA_CHECK(embed_.format == weights::QuantFormat::bf16,
                     "muse_glimmer::bind_drafter: DFlash2 with pinned host-staged embed requires "
                     "BF16 or UVA-mapped embed_tokens");
    }
    const std::span<const int> requested = drafter_->requested_tap_layers();
    for (int i = 0; i < static_cast<int>(requested.size()); ++i) {
        const int lid = requested[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(lid >= 0 && lid < arch_.num_layers,
                     "muse_glimmer::bind_drafter: tap layer index out of range");
        tap_slot_[static_cast<std::size_t>(lid)] = i;
    }
    num_taps_ = static_cast<int>(requested.size());
    ensure_taps_buffers();
    invalidate_step_graphs();
}

int Model::effective_prefill_chunk_tokens() const noexcept {
    return std::max(1, cfg_.profile.prefill_chunk_tokens);
}

}  // namespace seppia::models::muse_glimmer
