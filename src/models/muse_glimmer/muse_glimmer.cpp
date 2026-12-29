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

}  // namespace

void register_family() { models::register_factory(ArchFamily::muse_glimmer, &make_model); }

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : default_model_config()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      graphs_enabled_(cfg.use_cuda_graphs) {
    (void)kv::require_format(cfg_.profile.precision.kv, "muse_glimmer");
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
    set_effective_prefill_chunk_tokens(std::max(1, cfg_.profile.prefill_chunk_tokens));
    allocate_state_core(max_ctx, 1, res_pages, init_pages, 0);

    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        const VisionConfig vcfg = parse_vision_config(*cfg_.vision_path, cfg_.model_path);
        vision_ = std::make_unique<VisionEncoder>(
            *cfg_.vision_path, vcfg, model_.hidden, cfg_.facts, cfg_.profile.precision.paths,
            stream_.get(), cfg_.vision_mode == gpu::VisionMode::resident, cfg_.vision_layout);
    }

    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, graphs_enabled_, false, false);

    kv_pool_ = &kv_;
    kv_resident_ = &kv_.resident;
    slot_sampler_ = &sampler_;
    models::Model::weight_heap_ = &weight_heap_;

    const int32_t img_tok =
        (arch_.image_token_id >= 0 && arch_.image_token_id < arch_.vocab_size)
            ? arch_.image_token_id
            : 0;
    const std::size_t page_b =
        static_cast<std::size_t>(arch_.num_full_layers()) *
        seppia::kernels::attn::gqa_visit_bytes(kv_.format, pt, arch_.kv_heads, arch_.head_dim);
    std::size_t fixed_b = swa_ring_slot_bytes(arch_);
    if (kv::is_sealed(kv_.format)) {
        fixed_b += static_cast<std::size_t>(arch_.num_full_layers()) *
                   (2u * seppia::kernels::attn::gqa_seal_sink_bytes(arch_.kv_heads, arch_.head_dim) +
                    2u * seppia::kernels::attn::gqa_seal_win_bytes(arch_.kv_heads, arch_.head_dim));
    }

    info_.config = &model_;
    info_.facts = cfg_.facts;
    info_.paths = cfg_.profile.precision.paths;
    info_.stream = stream_.get();
    info_.edit_plan = &edit_plan_;
    info_.resolved_policy = &resolved_policy_;
    info_.model_hash = model_hash_;
    info_.family_name = k_family_name;
    info_.default_model_id = "muse-glimmer-1.5-30b";
    info_.caps = family().caps;
    info_.vocab_size = model_.vocab_size;
    info_.logits_row_stride = model_.vocab_size;
    info_.kv_format = kv_.format;
    info_.kv_page_tokens = pt;
    info_.kv_bytes_per_page = page_b;
    info_.kv_fixed_bytes = fixed_b;
    info_.has_vision = (vision_ != nullptr);
    info_.vision_grid = vision_ ? vision_grid_spec(vision_->config()) : vision_grid_spec();
    info_.supports_sliced_vision = true;
    info_.supports_paged_solo_spec = true;
    info_.verify_widths = verify_widths_;
    info_.shared_weights = spec::SharedWeights{
        .embed = embed_,
        .embed_norm_dev = nullptr,
        .unembed = lm_head_,
        .valid_vocab_size = arch_.vocab_size,
        .image_placeholder_token_id = img_tok,
        .embed_on_host = embed_on_host_,
        .q8_workspace_dev = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
    };
    sync_model_info();
}

void Model::sync_model_info() noexcept {
    info_.max_ctx_tokens = kv_.max_ctx;
    info_.pruned_unembed_active = pruned_head_.ready;
    info_.has_drafter = (drafter_ != nullptr);
    info_.kv_resident_active = kv_.resident.is_active();
    info_.batch_spec = build_batch_spec();
    register_working_arenas(
        {&decode_scratch_, &prefill_io_arena_, &prefill_taps_arena_, &fixed_io_arena_});
    set_effective_prefill_chunk_tokens(std::max(1, cfg_.profile.prefill_chunk_tokens));
    const std::size_t swa_bytes = swa_ring_arena_.capacity_bytes();
    set_kv_memory_stats(kv_.kv_memory_stats(swa_bytes, swa_bytes));
}

Model::~Model() noexcept {
    if (stream_.get() != nullptr) {
        step_graphs_.clear(stream_.get());
        slots_.drain_uploads();
        prefill_tok_ring_.teardown();
        cuda::drain_teardown(stream_.get());
    }
}

void Model::bind_drafter(spec::Drafter* drafter) {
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
        sync_model_info();
        return;
    }
    if (embed_on_host_ && drafter_->kind() == spec::Kind::dflash2) {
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
    sync_model_info();
}

}  // namespace seppia::models::muse_glimmer
