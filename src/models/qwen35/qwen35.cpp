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
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/registry.h"
#include "models/common/vision/layout.h"
#include "models/common/reclaim.h"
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

std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    std::vector<const kernels::moe::cache::Stats*> stat_ptrs;
    stat_ptrs.reserve(w.layers.size());
    for (const LayerWeights& lw : w.layers) {
        if (lw.moe.cache.is_backed()) stat_ptrs.push_back(lw.moe.cache.stats);
    }
    model::report_moe_cache_stats("qwen35", stat_ptrs, stream);
}

uint64_t hash_edit_plan(const edit::Plan& plan) noexcept {
    if (!plan.is_active()) return 0;
    uint64_t h = math::fnv1a64("seppia.qwen35.edit");
    h = math::hash_combine(h, static_cast<uint64_t>(plan.kind));
    for (std::size_t i = 0; i < plan.mlp.size(); ++i) {
        const edit::Visit& v = plan.mlp[i];
        if (!v.is_active()) continue;
        h = math::hash_combine(h, static_cast<uint64_t>(i));
        h = math::hash_combine(h, reinterpret_cast<uintptr_t>(v.steer_vec));
    }
    return h;
}

struct EncodedImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

}  // namespace

void register_family() { register_factory(ArchFamily::qwen35, &make_runtime); }

Model::Model(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen35_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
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
    CUDA_CHECK(cudaGetDevice(&device_index_));
    lora_hash_ = lora::hash_files(0, cfg_.loras);
    edit_plan_hash_ = hash_edit_plan(edit_plan_);
    kv_.format = require_kv_format(cfg_.profile.precision.kv);
    aux_stream_ = cuda::OwnedStream::create(false);
    aux_sync_streams_[0] = aux_stream_.get();
    fork_event_ = cuda::Event::create();
    join_event_ = cuda::Event::create();
    draft_bg_stream_ = cuda::OwnedStream::create(false);
    draft_fork_event_ = cuda::Event::create();
    draft_join_event_ = cuda::Event::create();
    ev_prefill_tok_done_[0] = cuda::Event::create();
    ev_prefill_tok_done_[1] = cuda::Event::create();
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
    weights_->moe_cache.bind_dispatch_owner(this);
    if (weights_->spill_moe != nullptr) {
        weights_->spill_moe->set_reservoir(&kv_.reservoir);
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

Model::~Model() noexcept {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) weights_->spill_moe->abort();
    clear_all_graphs();
    vision_.reset();
    cuda::clear_l2_access_window(stream_.get());
    if (aux_stream_) cuda::clear_l2_access_window(aux_stream_.get());
    l2_persist_.reset();
    for (std::size_t i = 0; i < ev_prefill_tok_done_.size(); ++i) {
        if (prefill_tok_in_flight_[i] && ev_prefill_tok_done_[i]) {
            cuda::drain_teardown(ev_prefill_tok_done_[i]);
            prefill_tok_in_flight_[i] = false;
        }
    }
    if (prefill_embed_in_flight_ && ev_prefill_embed_done_) {
        cuda::drain_teardown(ev_prefill_embed_done_);
        prefill_embed_in_flight_ = false;
    }
    slots_.drain_uploads();
    if (draft_bg_stream_) cuda::drain_teardown(draft_bg_stream_.get());
    if (aux_stream_) cuda::drain_teardown(aux_stream_.get());
    if (stream_) cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
}

bool Model::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

SpillStats Model::spill_stats() const noexcept {
    if (weights_ == nullptr) return {};
    return model::summarize_spill_stats(weights_->moe_cache, weights_->spill_moe.get(),
                                        cfg_.memory_plan);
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
    sw.q8_workspace_dev = q8_workspace_.data();
    sw.q8_workspace_bytes = q8_workspace_.bytes();
    return sw;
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
        ensure_taps_capacity(std::max(k_max_step_rows, batch_logits_rows_), num_taps_);
    }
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

model::StepKey Model::make_step_key(uint16_t bucket_rows, uint16_t bucket_slots,
                                    model::StepHeadKind head_kind, model::StepKind step_kind,
                                    uint8_t flags) const noexcept {
    const uint64_t fam_bits =
        (num_taps_ > 0 ? uint64_t{1} : uint64_t{0}) | (wants_final_h_ ? uint64_t{2} : uint64_t{0});
    return model::StepKey{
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
    };
}

void Model::clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }

void Model::set_l2_window_suspended(bool suspend) noexcept {
    l2_persist_.set_suspended(suspend, stream_.get(), aux_stream_ ? aux_stream_.get() : nullptr);
}

void Model::ensure_pool_initialized() {
    if (batch_pool_initialized_) return;
    const int pt = kernels::attn::k_kv_page_tokens;
    const int pages = math::ceil_div(std::max(16, cfg_.max_ctx_tokens), pt);
    PoolConfig pool{};
    pool.max_slots = 1;
    pool.reserved_kv_pages = pages;
    pool.initial_kv_pages = pages;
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
    taps_arena_.resize(math::align_up(bytes, model::k_align_bytes), stream_.get());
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

model::GraphCaptureResult Model::run_step_graph(const model::StepKey& key, bool allow_graph,
                                                const BatchStepSlots* bs,
                                                const BatchRequest* sample_req) {
    if (l2_persist_.window_bytes() > 0) {
        const int active_slots = (bs != nullptr && bs->bucket_slots > 1) ? bs->bucket_slots : 1;
        const std::size_t per_slot_gdn_bytes =
            (static_cast<std::size_t>(gdn_rec_slot_stride_elems_) +
             static_cast<std::size_t>(num_gdn_) *
                 static_cast<std::size_t>(gdn_conv_slot_stride_elems_)) *
            sizeof(float);
        const bool suspend_l2 = active_slots > 1 &&
                                static_cast<std::size_t>(active_slots) * per_slot_gdn_bytes * 10u >
                                    cfg_.facts.l2_bytes * 9u;
        set_l2_window_suspended(suspend_l2);
    }
    Stream stream = stream_.get();
    const auto mode = static_cast<model::StepKind>(key.step_kind);
    const bool is_spec_metric =
        (mode == model::StepKind::solo_verify_only || mode == model::StepKind::solo_drafter_mega ||
         (mode == model::StepKind::batch_verify && sample_req != nullptr &&
          sample_req->is_spec_verify()));
    const model::StepRunConfig run_cfg{
        .stream = stream,
        .allow_graph = allow_graph,
        .graphs_enabled = graphs_enabled_,
        .is_spec_metric = is_spec_metric,
        .is_mega_graph = (mode == model::StepKind::solo_drafter_mega),
        .is_batch_tree = (mode == model::StepKind::batch_verify &&
                          has_step_flag(key, k_step_flag_batch_tree)),
        .q8_workspace = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
        .spill_moe = weights_->spill_moe.get(),
        .pending_spill_settle_rows = &pending_spill_settle_rows_,
        .next_spill_settle_rows = static_cast<int>(key.bucket_rows),
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "qwen35: step graph capture failed",
    };
    return model::run_step_graph(step_graphs_, key, run_cfg, step_io_, dev_step_in_, dev_step_out_,
                                 [&] {
                                     nn::Ctx c = nn::Ctx::over(decode_scratch_.data(),
                                                               decode_scratch_.capacity_bytes(),
                                                               stream);
                                     forward_step(c, key, bs);
                                 });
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
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    flush_pending_gdn_if_needed(stream);
    step_io_.wait_in_consumed();

    StepInDev in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = last_input_tokens_[static_cast<std::size_t>(i)];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + rope_pos_delta_[0];
    in.cur_gdn_bank = pending_gdn_.cur_bank() & 1;
    in.active_rows = m;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    *step_io_.in_host() = in;
    stage_embed_if_host(
        std::span<const int32_t>(last_input_tokens_.data(), static_cast<std::size_t>(m)), stream);

    const model::StepKey key = make_step_key(
        static_cast<uint16_t>(m), 1u, model::StepHeadKind::dense_logits,
        model::StepKind::linear_decode, current_step_flags(true));
    (void)run_step_graph(key, true, nullptr, nullptr);
    return dev_batch_logits_;
}

const float* Model::run_step_eager(int m) {
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } restore{graphs_enabled_, prev};
    return run_step(m);
}

void Model::run_greedy_step1() {
    ensure_pool_initialized();
    ensure_unpaged_kv_pages(last_input_pos_ + 1);
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    flush_pending_gdn_if_needed(stream);
    step_io_.wait_in_consumed();

    StepInDev in{};
    in.tokens[0] = last_input_tokens_[0];
    in.pos[0] = static_cast<int64_t>(last_input_pos_);
    in.pos[1] = static_cast<int64_t>(last_input_pos_) + rope_pos_delta_[0];
    in.cur_gdn_bank = pending_gdn_.cur_bank() & 1;
    in.active_rows = 1;
    in.active_slots = 1;
    for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
    *step_io_.in_host() = in;
    stage_embed_if_host(std::span<const int32_t>(last_input_tokens_.data(), 1), stream);

    const bool fast_greedy =
        pruned_head_.ready || kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const model::StepKey key = make_step_key(
        1u, 1u,
        fast_greedy ? model::StepHeadKind::pruned_argmax : model::StepHeadKind::dense_logits,
        model::StepKind::linear_decode, current_step_flags(true));
    (void)run_step_graph(key, true, nullptr, nullptr);
}

const float* Model::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    return run_step(1);
}

PrefillResult Model::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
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
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        const std::vector<PromptImage> active_imgs =
            filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_len);
        const std::size_t vis_need =
            !active_imgs.empty() ? vision_encode_scratch_bytes(active_imgs) : std::size_t{0};
        ReclaimTargets targets{};
        targets.stream = stream;
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.mode =
            cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        targets.reservoir = &kv_.reservoir;
        targets.scratch_arenas = {&prefill_scratch_, nullptr, nullptr, nullptr};
        targets.moe_bank = &weights_->moe_cache;
        targets.spill_moe = weights_->spill_moe.get();
        targets.pending_spill_settle_rows = &pending_spill_settle_rows_;
        targets.model = this;
        targets.drafter = drafter_;
        vis_loan = reclaim_vram(targets, vis_need);
        if (prefill_scratch_.capacity_bytes() == 0) {
            prefill_scratch_cap_bytes_ = 0;
            prefill_scratch_hwm_ = 0;
            prefill_measured_kv_len_ = 0;
        }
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
                                       rope_pos_delta_[static_cast<std::size_t>(slot_id)])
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
        rope_pos_delta_[static_cast<std::size_t>(slot_id)] =
            static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        rope_pos_delta_[static_cast<std::size_t>(slot_id)] = 0;
    }

    std::vector<int32_t> sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, sanitized, img_pad_id);
    }

    draft::Drafter* const active_drafter = drafter;
    const int chunk_cap = prefill_chunk_cap();
    SpillMoe::PrefillGuard spill_guard;
    struct SpillPrefillBind {
        SpillMoe::PrefillGuard** slot = nullptr;
        ~SpillPrefillBind() noexcept {
            if (slot != nullptr) *slot = nullptr;
        }
    } spill_bind{};
    int eff_chunk_cap = chunk_cap;
    if (weights_->spill_moe != nullptr) {
        if (pending_spill_settle_rows_ > 0) {
            weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
            pending_spill_settle_rows_ = 0;
        }
        const int est_chunk = std::min(total, std::max(64, chunk_cap));
        const int est_kv_len = req.start_pos + total;
        const std::size_t est_scratch = measure_prefill_scratch_bytes(est_chunk, est_kv_len);
        const std::size_t cur_scratch = prefill_scratch_.capacity_bytes();
        const std::size_t need_extra =
            est_scratch > cur_scratch ? (est_scratch - cur_scratch) : std::size_t{0};
        const std::size_t stream_bytes_per_tok =
            static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        spill_guard = weights_->spill_moe->begin_prefill(total, need_extra, stream, est_chunk,
                                                         stream_bytes_per_tok);
        if (spill_guard.is_staged()) {
            active_spill_prefill_ = &spill_guard;
            spill_bind.slot = &active_spill_prefill_;
            if (const auto free_avail = cuda::try_available_vram_above_floor(
                    -1, cfg_.inference_vram_floor_bytes())) {
                const std::size_t budget = *free_avail + prefill_scratch_.capacity_bytes();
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
            if (mrope_arena_.capacity_bytes() < mb) {
                mrope_arena_.resize(math::align_up(mb, model::k_align_bytes), stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(mrope_arena_.data(),
                                       mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u, mb,
                                       cudaMemcpyHostToDevice, stream));
            mrope_dev = reinterpret_cast<const int32_t*>(mrope_arena_.data());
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
                vis_stage.resize(math::align_up(vis_rows.size() * row_b, model::k_align_bytes));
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
        {
            spill::Window spill_win(spill_decode_chunk ? weights_->spill_moe.get() : nullptr,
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
    return PrefillResult{last_logits, done, false};
}

void Model::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    model::copy_logits_to_host(logits_dev, out_host, model_.vocab_size, stream_.get());
}

void Model::clear_caches() {
    model::clear_runtime_caches(
        [this] { clear_all_graphs(); },
        [this] {
            if (vision_) vision_->release_scratch();
        },
        drafter_,
        [this] {
            prefill_scratch_hwm_ = 0;
            prefill_measured_kv_len_ = 0;
        });
}

}  // namespace seppia::models::qwen35
