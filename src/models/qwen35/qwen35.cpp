#include "models/qwen35/qwen35.h"
#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/scope.h"
#include "kernels/cpu/moe/quant.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/reclaim.h"
#include "models/common/registry.h"
#include "vision/encode.h"
#include "vision/layout.h"
#include "weights/layout.h"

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

std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg, weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}

const uint16_t* stage_encoded_images_for_chunk(std::span<const vision::EncodedImage> encoded_imgs,
                                               int pos0, int chunk_len, int hidden, Stream stream,
                                               cuda::Arena& stage_arena,
                                               std::vector<int32_t>& out_rows) {
    out_rows.clear();
    if (encoded_imgs.empty() || chunk_len <= 0) return nullptr;
    const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    for (const vision::EncodedImage& ei : encoded_imgs) {
        const int lo = std::max(pos0, ei.begin_pos);
        const int hi = std::min(pos0 + chunk_len, ei.end_pos);
        for (int t = lo; t < hi; ++t) out_rows.push_back(t - pos0);
    }
    if (out_rows.empty()) return nullptr;
    stage_arena.resize(math::align_up(out_rows.size() * row_b, weights::k_align_bytes));
    auto* dst = reinterpret_cast<uint16_t*>(stage_arena.data());
    std::size_t out_idx = 0;
    for (const vision::EncodedImage& ei : encoded_imgs) {
        const int lo = std::max(pos0, ei.begin_pos);
        const int hi = std::min(pos0 + chunk_len, ei.end_pos);
        if (lo >= hi) continue;
        const std::size_t copy_rows = static_cast<std::size_t>(hi - lo);
        const auto* src = reinterpret_cast<const uint16_t*>(ei.embeddings.data()) +
                          static_cast<std::size_t>(lo - ei.begin_pos) * hidden;
        CUDA_CHECK(cudaMemcpyAsync(dst + out_idx * hidden, src, copy_rows * row_b,
                                   cudaMemcpyDeviceToDevice, stream));
        out_idx += copy_rows;
    }
    return dst;
}

struct SpillPrefillSetup {
    moe::Spill::PrefillScope scope;
    int effective_chunk_cap = 0;
};

SpillPrefillSetup start_spill_prefill(
    moe::Spill& spill_moe, int& pending_spill_settle_rows, int total_tokens, int start_pos,
    int chunk_cap, int hidden, int top_k, std::size_t current_scratch_bytes,
    std::size_t inference_vram_floor_bytes, Stream stream,
    FunctionRef<std::size_t(int chunk_tokens, int kv_len)> measure_scratch) {
    if (pending_spill_settle_rows > 0) {
        spill_moe.settle_accepted(pending_spill_settle_rows);
        pending_spill_settle_rows = 0;
    }
    const int est_chunk = std::min(total_tokens, std::max(64, chunk_cap));
    const int est_kv_len = start_pos + total_tokens;
    const std::size_t est_scratch = measure_scratch(est_chunk, est_kv_len);
    const std::size_t need_extra =
        est_scratch > current_scratch_bytes ? (est_scratch - current_scratch_bytes) : std::size_t{0};
    const std::size_t stream_bytes_per_tok =
        static_cast<std::size_t>(hidden) * sizeof(uint16_t);
    SpillPrefillSetup out{};
    out.scope =
        spill_moe.start_prefill(total_tokens, need_extra, stream, est_chunk, stream_bytes_per_tok);
    out.effective_chunk_cap = chunk_cap;
    if (out.scope.is_staged()) {
        if (const auto free_avail =
                cuda::try_available_vram_above_floor(-1, inference_vram_floor_bytes)) {
            const std::size_t budget = *free_avail + current_scratch_bytes;
            while (out.effective_chunk_cap > 128 &&
                   measure_scratch(std::min(total_tokens, out.effective_chunk_cap), est_kv_len) >
                       budget) {
                out.effective_chunk_cap = std::max(128, out.effective_chunk_cap / 2);
            }
        }
    } else {
        out.effective_chunk_cap = std::min(
            chunk_cap,
            std::min(kernels::cpu::moe::k_spill_tile_nt, 128 / std::max(1, top_k)));
    }
    return out;
}

uint64_t hash_edit_plan(const weights::edit::Plan& plan) noexcept {
    if (!plan.is_active()) return 0;
    uint64_t h = math::fnv1a64("seppia.qwen35.edit");
    h = math::hash_combine(h, static_cast<uint64_t>(plan.kind));
    for (std::size_t i = 0; i < plan.mlp.size(); ++i) {
        const weights::edit::Visit& v = plan.mlp[i];
        if (!v.is_active()) continue;
        h = math::hash_combine(h, static_cast<uint64_t>(i));
        h = math::hash_combine(h, reinterpret_cast<uintptr_t>(v.steer_vec));
    }
    return h;
}

}  // namespace

void register_family() { register_factory(ArchFamily::qwen35, &make_runtime); }

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen35_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      graphs_enabled_(cfg.use_cuda_graphs) {
    models::validate_mlp_steer_only(edit_plan_, "qwen35");
    CUDA_CHECK(cudaGetDevice(&device_index_));
    lora_hash_ = lora::hash_files(0, cfg_.loras);
    edit_plan_hash_ = hash_edit_plan(edit_plan_);
    kv_.format = kv::require_format(cfg_.profile.precision.kv, "qwen35");
    aux_stream_ = cuda::OwnedStream::create(false);
    aux_sync_streams_[0] = aux_stream_.get();
    fork_event_ = cuda::Event::create();
    join_event_ = cuda::Event::create();
    draft_bg_stream_ = cuda::OwnedStream::create(false);
    draft_fork_event_ = cuda::Event::create();
    draft_join_event_ = cuda::Event::create();
    q8_workspace_ = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
    kernels::dense::init_q8_workspace(q8_workspace_.data(), q8_workspace_.bytes(), stream_.get());
    num_full_ = full_layer_count(model_);
    num_gdn_ = gdn_layer_count(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    lm_head_ = nn::LmHead{
        .w = weights_->lm_head,
        .facts = &cfg_.facts,
        .paths = &cfg_.profile.precision.paths,
        .valid_vocab = model_.vocab_size,
    };
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&kv_.reservoir);
    }

    if (cfg_.vision_mode != gpu::VisionMode::off) {
        if (cfg_.vision_path) {
            vision_ = std::make_unique<vision::VitMergerEncoder>(
                *cfg_.vision_path, cfg_.facts, cfg_.profile.precision.paths,
                cfg_.profile.precision.vision, stream_.get(),
                cfg_.vision_mode == gpu::VisionMode::resident,
                vision::Config::standard_27l(), cfg_.vision_layout);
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

    info_.config = &model_;
    info_.facts = cfg_.facts;
    info_.paths = cfg_.profile.precision.paths;
    info_.stream = stream_.get();
    info_.edit_plan = &edit_plan_;
    info_.resolved_policy = &weights_->resolved_policy;
    info_.model_hash = weights_->hash;
    info_.family_name = "qwen35";
    info_.default_model_id = "qwen3.6-35b-a3b";
    info_.caps = family().caps;
    info_.vocab_size = model_.vocab_size;
    info_.logits_row_stride = model_.vocab_size;
    info_.kv_format = kv_.format;
    info_.kv_page_tokens = kernels::attn::k_kv_page_tokens;
    info_.kv_bytes_per_page = kv_page_bytes_total();
    info_.kv_fixed_bytes =
        kv::is_sealed(kv_.format)
            ? static_cast<std::size_t>(num_full_) *
                  (2u * seppia::kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim) +
                   2u * seppia::kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim))
            : 0u;
    info_.has_vision = (vision_ != nullptr);
    info_.vision_grid = vision_ ? vision_->config().grid : vision::Config::standard_27l().grid;
    info_.has_native_mtp = weights_->has_mtp_tensors;
    info_.supports_paged_solo_spec = true;
    info_.verify_widths = verify_widths_;
    info_.shared_weights = spec::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = model_.vocab_size,
        .image_placeholder_token_id = model_.ple_image_token_id,
        .embed_on_host = weights_->embed_on_host,
        .q8_workspace_dev = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
    };
    sync_model_info();
}

Model::~Model() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    clear_all_graphs();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (aux_stream_) cuda::clear_l2_access_window(aux_stream_.get());
    l2_persist_.reset();
    prefill_tok_ring_.teardown();
    prefill_embed_stage_.teardown();
    slots_.drain_uploads();
    if (draft_bg_stream_) cuda::drain_teardown(draft_bg_stream_.get());
    if (aux_stream_) cuda::drain_teardown(aux_stream_.get());
    if (stream_) cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) moe::report_cache_stats("qwen35", weights_->layers, stream_.get());
}

void Model::sync_model_info() noexcept {
    info_.max_ctx_tokens = kv_.max_ctx;
    info_.pruned_unembed_active = pruned_head_.ready;
    info_.has_drafter = (drafter_ != nullptr);
    info_.kv_resident_active = kv_.resident.is_active();
    info_.batch_spec = build_batch_spec();
    register_working_arenas({&decode_scratch_, &prefill_scratch_, &fixed_arena_});
    set_effective_prefill_chunk_tokens(prefill_chunk_cap());
    if (batch_pool_initialized_) {
        const std::size_t arena_b = kv_vmm_ ? 0u : kv_arena_.capacity_bytes();
        set_kv_memory_stats(kv_.kv_memory_stats(arena_b, arena_b));
    } else {
        set_kv_memory_stats({});
    }
    moe_tier_.refresh_stats();
}

std::unique_ptr<spec::Drafter> Model::make_native_drafter(spec::Kind kind,
                                                          const spec::Settings& settings,
                                                          int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Model::bind_drafter(spec::Drafter* drafter) {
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
            sync_model_info();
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
        ensure_taps_capacity(std::max(k_max_step_rows, batch_logits_rows_), num_taps_);
    }
    sync_model_info();
}

int Model::prefill_chunk_cap() const noexcept {
    if (prefill_chunk_cap_ > 0) return prefill_chunk_cap_;
    const int planned = cfg_.memory_plan.pool.prefill_chunk_tokens > 0
                            ? cfg_.memory_plan.pool.prefill_chunk_tokens
                            : cfg_.profile.prefill_chunk_tokens;
    const int requested = planned > 0 ? planned : 2048;
    return std::max(1, std::min(requested, std::max(1, max_ctx_tokens())));
}

bool Model::can_overlap_draft_ctx_proj(int rows) const noexcept {
    if (drafter_ == nullptr || num_taps_ <= 0 || !draft_bg_stream_) return false;
    const int last_tap = drafter_->last_tap_layer();
    return last_tap >= 0 && last_tap + 1 < model_.num_layers &&
           drafter_->supports_bg_context_proj(rows);
}

uint8_t Model::current_step_flags(bool paged, bool draft_ctx_proj) const noexcept {
    uint8_t f = 0;
    if (paged) f |= k_step_flag_paged;
    if (edit_plan_.is_active()) f |= k_step_flag_cvec_steer;
    if (draft_ctx_proj) f |= k_step_flag_draft_ctx_proj;
    return f;
}

nn::StepKey Model::make_step_key(uint16_t bucket_rows, uint16_t bucket_slots,
                                     nn::StepHeadKind head_kind, nn::StepKind step_kind,
                                     uint8_t flags) const noexcept {
    const uint64_t fam_bits =
        (num_taps_ > 0 ? uint64_t{1} : uint64_t{0}) | (wants_final_h_ ? uint64_t{2} : uint64_t{0});
    return nn::StepKey{
        .bucket_rows = bucket_rows,
        .bucket_slots = bucket_slots,
        .head_kind = static_cast<uint8_t>(head_kind),
        .step_kind = static_cast<uint8_t>(step_kind),
        .kv_format = static_cast<uint8_t>(kv_.format),
        .flags = flags,
        .kv_generation = kv_.generation,
        .device_index = device_index_,
        .active_lora_hash = lora_hash_,
        .edit_plan_hash = edit_plan_hash_,
        .family_bits = fam_bits,
        .direct_experts = moe_tier_.direct_experts,
    };
}

void Model::clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }

void Model::ensure_pool_initialized() {
    if (batch_pool_initialized_) return;
    const int pt = kernels::attn::k_kv_page_tokens;
    const int pages = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), pt);
    mem::PoolConfig pool{};
    pool.max_slots = 1;
    pool.kv.page_tokens = pt;
    pool.kv.reserved_pages = pages;
    pool.kv.initial_mapped_pages = pages;
    pool.kv.floor_pages = pages;
    init_batch_pool(pool);
}

void Model::ensure_taps_capacity(int rows, int slots) {
    if (rows <= 0 || slots <= 0) return;
    if (rows <= taps_capacity_rows_ && slots <= taps_capacity_slots_ && dev_taps_ != nullptr) {
        return;
    }
    const int new_rows = std::max(rows, taps_capacity_rows_);
    const int new_slots = std::max(slots, taps_capacity_slots_);
    const std::size_t bytes =
        static_cast<std::size_t>(new_rows) * static_cast<std::size_t>(new_slots) *
        static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    clear_all_graphs();
    taps_arena_.resize(math::align_up(bytes, weights::k_align_bytes), stream_.get());
    dev_taps_ = reinterpret_cast<uint16_t*>(taps_arena_.data());
    taps_capacity_rows_ = new_rows;
    taps_capacity_slots_ = new_slots;
}

void Model::stage_embed_if_host(std::span<const int32_t> tokens, Stream stream) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const std::size_t row_b = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const int32_t tid = std::clamp(tokens[i], 0, model_.vocab_size - 1);
        CUDA_CHECK(cudaMemcpyAsync(
            dev_embed_stage_ + i * static_cast<std::size_t>(model_.hidden),
            base + static_cast<std::size_t>(tid) * row_b, row_b, cudaMemcpyHostToDevice, stream));
    }
}

cuda::GraphOutcome Model::run_step_graph(const nn::StepKey& key, bool allow_graph,
                                         const BatchStepSlots* bs,
                                         const nn::BatchRequest* sample_req) {
    bool suspend_l2 = false;
    if (l2_persist_.window_bytes() > 0) {
        const int active_slots = (bs != nullptr && bs->bucket_slots > 1) ? bs->bucket_slots : 1;
        const std::size_t per_slot_gdn_bytes =
            (static_cast<std::size_t>(gdn_rec_slot_stride_elems_) +
             static_cast<std::size_t>(num_gdn_) *
                 static_cast<std::size_t>(gdn_conv_slot_stride_elems_)) *
            sizeof(float);
        suspend_l2 = active_slots > 1 &&
                     static_cast<std::size_t>(active_slots) * per_slot_gdn_bytes * 10u >
                         cfg_.facts.l2_bytes * 9u;
    }
    const auto mode = static_cast<nn::StepKind>(key.step_kind);
    models::StepMetric metric = models::StepMetric::decode;
    if (mode == nn::StepKind::solo_drafter_mega) {
        metric = models::StepMetric::mega_graph;
    } else if (mode == nn::StepKind::batch_verify &&
               has_step_flag(key, k_step_flag_batch_tree)) {
        metric = models::StepMetric::batch_tree;
    } else if (mode == nn::StepKind::solo_verify_only ||
               (mode == nn::StepKind::batch_verify && sample_req != nullptr &&
                sample_req->is_spec_verify())) {
        metric = models::StepMetric::spec;
    }
    models::StepLaunch launch{
        .graphs = &step_graphs_,
        .stream = stream_.get(),
        .scratch_ptr = decode_scratch_.data(),
        .scratch_bytes = decode_scratch_.capacity_bytes(),
        .q8_ws = {q8_workspace_.data(), q8_workspace_.bytes()},
        .step_io = step_io_.ref(dev_step_in_, dev_step_out_),
        .spill_moe = weights_->spill_moe.get(),
        .pending_spill_settle_rows = &pending_spill_settle_rows_,
        .next_spill_settle_rows = static_cast<int>(key.bucket_rows),
        .l2_persist = &l2_persist_,
        .l2_aux_stream = aux_stream_ ? aux_stream_.get() : nullptr,
        .suspend_l2_window = suspend_l2,
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .metric = metric,
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "qwen35: step graph capture failed",
    };
    const auto emit_step = [&](nn::Ctx& c) { forward_step(c, key, bs); };
    return models::run_graphed_step(launch, key, emit_step);
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_pool_initialized();
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= kv_.max_ctx,
                 "qwen35::set_inputs: position exceeds max_ctx_tokens");
    last_input_pos_ = position;
    for (int i = 0; i < m; ++i) last_input_tokens_[static_cast<std::size_t>(i)] = tokens[i];
}

const float* Model::run_step(int m) {
    ensure_pool_initialized();
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen35::run_step: invalid width");
    ensure_unpaged_kv_pages(last_input_pos_ + m);
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    step_io_.wait_in_consumed();

    StepInDev in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = last_input_tokens_[static_cast<std::size_t>(i)];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + rope_pos_delta_[0];
    in.cur_gdn_bank = pending_gdn_.cur_bank() & 1;
    in.active_rows = m;
    in.active_slots = 1;
    for (int i = 0; i < nn::k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    *step_io_.in_host() = in;
    stage_embed_if_host(
        std::span<const int32_t>(last_input_tokens_.data(), static_cast<std::size_t>(m)), stream);

    const nn::StepKey key = make_step_key(
        static_cast<uint16_t>(m), 1u, nn::StepHeadKind::dense_logits,
        nn::StepKind::linear_decode, current_step_flags(true));
    (void)run_step_graph(key, true, nullptr, nullptr);
    return dev_batch_logits_;
}

const float* Model::step_logits(std::span<const int32_t> tokens, int pos) {
    set_inputs(tokens, pos);
    return run_step(static_cast<int>(tokens.size()));
}

PrefillOut Model::prefill_one(const PrefillRequest& req, spec::Drafter* drafter) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);

    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen35::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < slots_.max_slots,
                 "qwen35::prefill: slot_id out of range");

    if (req.start_pos == 0) reset_slot(slot_id);
    const bool paged = !req.page_ids.empty();
    if (paged) {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      kernels::attn::k_kv_page_tokens,
                     "qwen35::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= kv_.max_ctx,
                     "qwen35::prefill: prompt exceeds max_ctx_tokens");
        ensure_unpaged_kv_pages(req.start_pos + total);
    }

    const int32_t* bt = dev_block_tables_ +
                        static_cast<std::size_t>(slot_id) * slots_.max_pages_per_slot;
    const bool has_images = !req.images.empty();
    SEPPIA_CHECK(!has_images || vision_ != nullptr,
                 "qwen35::prefill: images provided but vision encoder is not loaded");
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id
                                                             : k_image_placeholder_token_id;

    std::vector<int32_t> mrope_thw;
    VramLoan vis_loan;
    std::vector<vision::EncodedImage> encoded_imgs;
    if (has_images) {
        const int tile_px = vision_->config().tile_px();
        const std::vector<PromptImage> active_imgs =
            vision::filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_len);
        const std::size_t vis_need =
            !active_imgs.empty() ? vision_encode_scratch_bytes(active_imgs) : std::size_t{0};
        vis_loan = reclaim_vram(
            ReclaimTargets{
                .stream = stream,
                .vram_floor_bytes = cfg_.inference_vram_floor_bytes(),
                .mode = cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory,
                .reservoir = &kv_.reservoir,
                .scratch_arenas = {&prefill_scratch_, nullptr, nullptr, nullptr},
                .moe_cache = &weights_->moe_cache,
                .spill_moe = weights_->spill_moe.get(),
                .pending_spill_settle_rows = &pending_spill_settle_rows_,
                .model = this,
                .drafter = drafter_,
            },
            vis_need);
        if (prefill_scratch_.capacity_bytes() == 0) {
            prefill_scratch_cap_bytes_ = 0;
            prefill_scratch_hwm_ = 0;
            prefill_measured_kv_len_ = 0;
        }
        vision::ScratchScope vis_guard(
            vision_.get(), stream,
            models::should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                                  vis_loan.did_reclaim()));
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3u);
        const bool incremental_imgs =
            req.start_pos > 0 &&
            std::all_of(req.images.begin(), req.images.end(),
                        [&](const PromptImage& im) noexcept { return im.token_pos >= req.start_pos; });
        int c_pos = incremental_imgs ? req.start_pos : 0;
        int p = incremental_imgs
                    ? static_cast<int>(static_cast<int64_t>(req.start_pos) +
                                       rope_pos_delta_[static_cast<std::size_t>(slot_id)])
                    : 0;
        std::size_t img_idx = 0;
        for (; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, tile_px);
                const int nx = math::ceil_div(im.width_px, tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3u;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    if (req.cancel.is_requested()) return PrefillOut{nullptr, 0, true};
                    encoded_imgs.push_back(vision::EncodedImage{
                        .embeddings = vision_->encode(im.rgb->data(), im.height_px, im.width_px,
                                                      {q8_workspace_.data(), q8_workspace_.bytes()}),
                        .begin_pos = c_pos,
                        .end_pos = c_pos + n_im,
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
        rope_pos_delta_[static_cast<std::size_t>(slot_id)] =
            static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        rope_pos_delta_[static_cast<std::size_t>(slot_id)] = 0;
    }

    std::vector<int32_t> sanitized;
    if (has_images && spec::has_negative_tokens(req.tokens)) {
        spec::sanitize_tokens(req.tokens, sanitized, img_pad_id);
    }

    spec::Drafter* const active_drafter = drafter;
    const int chunk_cap = prefill_chunk_cap();
    SpillPrefillSetup spill_setup{};
    struct SpillPrefillBind {
        moe::Spill::PrefillScope** slot = nullptr;
        ~SpillPrefillBind() noexcept {
            if (slot != nullptr) *slot = nullptr;
        }
    } spill_bind{};
    int eff_chunk_cap = chunk_cap;
    if (weights_->spill_moe != nullptr) {
        const auto measure_pf = [&](int c_toks, int kv_l) {
            return measure_prefill_scratch_bytes(c_toks, kv_l);
        };
        spill_setup = start_spill_prefill(*weights_->spill_moe, pending_spill_settle_rows_, total,
                                          req.start_pos, chunk_cap, model_.hidden, model_.top_k,
                                          prefill_scratch_.capacity_bytes(),
                                          cfg_.inference_vram_floor_bytes(), stream, measure_pf);
        eff_chunk_cap = spill_setup.effective_chunk_cap;
        if (spill_setup.scope.is_staged()) {
            active_spill_prefill_ = &spill_setup.scope;
            spill_bind.slot = &active_spill_prefill_;
        }
    }
    int done = 0;
    log::progress("prefill", "done=0 total=" + std::to_string(total));

    while (done < total) {
        if (req.cancel.is_requested()) return PrefillOut{nullptr, done, true};
        const int n = std::min(eff_chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            sanitized.empty()
                ? req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n))
                : std::span<const int32_t>(sanitized.data() + done, static_cast<std::size_t>(n));

        const int32_t* mrope_dev = nullptr;
        if (has_images) {
            const std::size_t mb = static_cast<std::size_t>(n) * 3u * sizeof(int32_t);
            if (mrope_arena_.capacity_bytes() < mb) {
                mrope_arena_.resize(math::align_up(mb, weights::k_align_bytes), stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(mrope_arena_.data(),
                                       mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u, mb,
                                       cudaMemcpyHostToDevice, stream));
            mrope_dev = reinterpret_cast<const int32_t*>(mrope_arena_.data());
        }

        std::vector<int32_t> vis_rows;
        cuda::Arena vis_stage;
        const uint16_t* vis_emb_dev = stage_encoded_images_for_chunk(
            encoded_imgs, pos0, n, model_.hidden, stream, vis_stage, vis_rows);

        const PrefillSlotSlice slice{
            .slot_id = slot_id,
            .offset = 0,
            .tokens = n,
            .start_pos = pos0,
            .block_table = bt,
        };
        const bool is_last = (done + n == total);
        const bool spill_decode_chunk =
            weights_->spill_moe != nullptr && !spill_setup.scope.is_staged();
        {
            moe::SpillWindow spill_win(spill_decode_chunk ? weights_->spill_moe.get() : nullptr,
                                    stream);
            run_prefill_chunk(chunk_toks, std::span<const PrefillSlotSlice>(&slice, 1), vis_emb_dev,
                              vis_rows, mrope_dev, is_last && req.wants_logits, req.record_taps,
                              active_drafter);
            spill_win.commit();
        }
        if (spill_decode_chunk) weights_->spill_moe->settle_accepted(n);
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
        req.wants_logits ? (dev_batch_logits_ + static_cast<std::size_t>(slot_id) * model_.vocab_size)
                         : nullptr;
    moe_tier_.refresh_stats();
    return PrefillOut{last_logits, done, false};
}

void Model::clear_caches(bool graphs_only) {
    clear_all_graphs();
    if (graphs_only) return;
    flush_pending_gdn_if_needed(stream_.get());
    if (vision_) vision_->release_scratch();
    if (drafter_) drafter_->clear_caches();
    prefill_scratch_hwm_ = 0;
    prefill_measured_kv_len_ = 0;
}

}  // namespace seppia::models::qwen35
