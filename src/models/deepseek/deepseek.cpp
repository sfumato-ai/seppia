#include "models/deepseek/internal.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/common/loader.h"
#include "models/common/reclaim.h"
#include "models/common/registry.h"
#include "models/deepseek/engram.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "seppia/mem.h"
#include "vision/layout.h"
#include "weights/qcache.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <vector>

namespace seppia::models::deepseek {
namespace {

std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg,
                                            weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}

int max_page_id_in(std::span<const int32_t> page_ids) noexcept {
    int max_id = -1;
    for (int32_t pid : page_ids) {
        if (pid > max_id) max_id = pid;
    }
    return max_id;
}

bool sanitize_prompt_tokens(std::span<const int32_t> tokens, std::vector<int32_t>& safe_toks,
                            std::vector<uint8_t>& mask) {
    const std::size_t n = tokens.size();
    mask.assign(n, 0u);
    safe_toks.assign(n, 0);
    bool has_img = false;
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < 0 || t == k_image_token_id) {
            mask[i] = 1u;
            safe_toks[i] = k_pad_token_id;
            has_img = true;
        } else {
            safe_toks[i] = t;
        }
    }
    return has_img;
}

void splice_vision_embeddings(const std::vector<vision::EncodedImage>& img_embs, int chunk_beg,
                              int n, int hidden, __nv_bfloat16* dst_emb, Stream stream) {
    const int chunk_end = chunk_beg + n;
    for (const vision::EncodedImage& sl : img_embs) {
        const int lo = std::max(chunk_beg, sl.begin_pos);
        const int hi = std::min(chunk_end, sl.end_pos);
        if (lo >= hi) continue;
        const int count = hi - lo;
        const auto* src = static_cast<const __nv_bfloat16*>(sl.embeddings.data()) +
                          static_cast<std::size_t>(lo - sl.begin_pos) * hidden;
        auto* dst = dst_emb + static_cast<std::size_t>(lo - chunk_beg) * hidden;
        CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                   static_cast<std::size_t>(count) * hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

}  // namespace

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg),
      edit_plan_(std::move(edit_plan)),
      kv_format_(validate_runtime_contract(cfg.profile.precision.kv, edit_plan_)),
      max_ctx_(cfg.max_ctx_tokens > 0 ? cfg.max_ctx_tokens : k_max_context_tokens) {
    CUDA_CHECK(cudaGetDevice(&device_index_));
    stream_ = cuda::OwnedStream::create();
    if (cfg_.model.num_layers <= 0) cfg_.model = default_config();
    schedule_ = Schedule::from_model_path(cfg_.model_path, cfg_.model);

    weights_ = load_weights(cfg_, schedule_, cfg_.facts, stream_.get());
    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        vision_ = std::make_unique<VisionEncoder>(
            *cfg_.vision_path, schedule_.vision, weights_->cfg.hidden, cfg_.facts,
            cfg_.profile.precision.paths, stream_.get(),
            cfg_.vision_mode == gpu::VisionMode::resident, cfg_.vision_layout);
    }

    q8_workspace_ = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(q8_workspace_.data(), q8_workspace_.bytes(),
                                              stream_.get());
    mapped_kv_pages_ = 0;
    sampler_.init(weights_->cfg.vocab_size, 1, k_step_batch_tokens, stream_.get());

    std::vector<std::filesystem::path> hash_extras = cfg_.extra_weights;
    const bool has_table_override =
        cfg_.host_table_path.has_value() && !cfg_.host_table_path->empty();
    if (has_table_override) hash_extras.push_back(*cfg_.host_table_path);
    model_hash_ = compute_model_hash(*weights_->backing_bundle, weights_->resolved_policy,
                                     cfg_.loras, hash_extras, 0, has_table_override);

    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs, false, true);

    slot_sampler_ = &sampler_;
    weight_heap_ = weights_ ? &weights_->weight_heap : nullptr;

    const int pt = std::max(1, schedule_.page_tokens());
    info_.config = &cfg_.model;
    info_.facts = cfg_.facts;
    info_.paths = cfg_.profile.precision.paths;
    info_.stream = stream_.get();
    info_.edit_plan = &edit_plan_;
    info_.resolved_policy = weights_ ? &weights_->resolved_policy : &cfg_.policy;
    info_.model_hash = model_hash_;
    info_.family_name = "deepseek";
    info_.default_model_id = k_default_model_id;
    info_.caps = family().caps;
    info_.vocab_size = cfg_.model.vocab_size;
    info_.logits_row_stride = cfg_.model.vocab_size;
    info_.kv_format = kv_format_;
    info_.kv_page_tokens = pt;
    info_.kv_bytes_per_page =
        static_cast<std::size_t>(pt) *
        static_cast<std::size_t>(schedule_.kv_bytes_per_token(kv_format_ == kv::Format::bf16));
    info_.kv_fixed_bytes = 0;
    info_.has_vision = (vision_ != nullptr && vision_->loaded());
    info_.vision_grid = schedule_.vision.grid;
    info_.has_native_mtp =
        cfg_.model.has_mtp && weights_ != nullptr && weights_->has_dspark_weights;
    info_.verify_widths = verify_widths_;
    info_.shared_weights = spec::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = weights_->cfg.vocab_size,
        .image_placeholder_token_id = k_image_token_id,
        .embed_on_host = false,
        .q8_workspace_dev = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
    };
    sync_model_info();
}

void Model::sync_model_info() noexcept {
    kv_resident_ = state_ ? state_->kv_resident.get() : nullptr;
    info_.max_ctx_tokens = max_ctx_;
    info_.pruned_unembed_active = false;
    info_.has_drafter = (drafter_ != nullptr);
    info_.kv_resident_active = state_ != nullptr && state_->kv_resident_active();
    info_.supports_paged_solo_spec = !info_.kv_resident_active;
    info_.batch_spec = build_batch_spec();
    register_working_arenas({state_ ? &state_->scratch : nullptr});
    set_effective_prefill_chunk_tokens(
        resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens));
    set_kv_memory_stats(compute_kv_memory_stats());
}

Model::~Model() noexcept {
    prefill_tok_ring_.teardown();
    step_graphs_.clear(stream_.get());
    if (stream_.get() != nullptr) cuda::drain_teardown(stream_.get());
}

int Model::max_compress_ratio() const noexcept {
    int max_r = 1;
    for (int r : schedule_.compress_ratios) {
        if (r > max_r) max_r = r;
    }
    return max_r;
}

std::size_t Model::estimate_checkpoint_slot_bytes(bool bf16_kv) const noexcept {
    if (!weights_) return 0;
    const ModelConfig& mc = weights_->cfg;
    const auto mla_fmt = bf16_kv ? seppia::kernels::attn::mla::LatentKvFormat::fp16
                                 : seppia::kernels::attn::mla::LatentKvFormat::fp8_fp4;
    const std::size_t win_row_b = seppia::kernels::attn::mla::window_row_bytes(mla_fmt);
    const int eff_ring =
        state_ ? state_->ring_slots
               : resolve_window_ring_slots(
                     resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens));
    const std::size_t win_slot_b =
        static_cast<std::size_t>(mc.num_layers) *
        static_cast<std::size_t>(eff_ring + k_step_batch_tokens) * win_row_b;
    const std::size_t comp_state_b =
        static_cast<std::size_t>(schedule_.num_kv_sources()) *
        (static_cast<std::size_t>(mc.head_dim) * 2u * sizeof(float) + sizeof(int32_t));
    const std::size_t logits_b = static_cast<std::size_t>(mc.vocab_size) * sizeof(float);
    return mem::sat_add(mem::sat_add(win_slot_b, comp_state_b), logits_b);
}

std::size_t Model::estimate_slot_state_bytes(bool bf16_kv) const noexcept {
    if (!weights_) return 0;
    const std::size_t ckpt_b = estimate_checkpoint_slot_bytes(bf16_kv);
    const std::size_t sampler_b = nn::SlotSampler::per_slot_state_bytes(weights_->cfg.vocab_size);
    return mem::sat_add(ckpt_b, sampler_b);
}

void Model::ensure_state() {
    if (state_ != nullptr) return;
    const int page_tokens = schedule_.page_tokens();
    const int chunk_tokens = resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    const int req_slots = std::clamp(max_slots_, 1, nn::k_max_active_slots);
    const int max_step_rows = std::max(k_step_batch_tokens, req_slots);
    const int max_pages = reserved_kv_pages_ > 0
                              ? reserved_kv_pages_
                              : std::max(1, math::ceil_div(max_ctx_, page_tokens));
    const int init_pages =
        init_kv_pages_ > 0 ? std::clamp(init_kv_pages_, 1, max_pages) : max_pages;
    const int res_pages = cfg_.memory_plan.uses_kv_resident() ? cfg_.memory_plan.resident_pages : 0;
    const std::size_t scratch_bytes =
        measure_scratch_bytes(*weights_, cfg_.facts, cfg_.profile.precision.paths, chunk_tokens,
                              max_ctx_, max_step_rows, res_pages > 0);
    const RuntimeStateConfig sc{
        .max_ctx_tokens = max_ctx_,
        .max_batch = max_step_rows,
        .prefill_chunk_tokens = chunk_tokens,
        .max_slots = req_slots,
        .checkpoint_slots = checkpoint_slots_,
        .max_kv_pages = max_pages,
        .init_mapped_pages = init_pages,
        .resident_pages = res_pages,
        .scratch_bytes = scratch_bytes,
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = cfg_.required_vram_floor(),
        .is_wddm = cfg_.facts.is_wddm,
    };
    state_ = std::make_unique<RuntimeState>(weights_->cfg, schedule_, kv_format_, sc, stream_.get());
    prefill_tok_ring_.init(chunk_tokens, "deepseek: prefill token ring fell back to pageable RAM");
    reserve_state_engram_stages();
    mapped_kv_pages_ = state_->mapped_kv_pages;
    sync_model_info();
}

nn::BatchSpec Model::build_batch_spec() const noexcept {
    const int pt = schedule_.page_tokens();
    const int max_pages =
        state_ ? state_->max_kv_pages
               : std::max(1, reserved_kv_pages_ > 0 ? reserved_kv_pages_
                                                    : math::ceil_div(max_ctx_, pt));
    const int mapped = state_ ? state_->mapped_kv_pages : mapped_kv_pages_;
    const int slots =
        state_ ? state_->max_slots : (batch_pool_initialized_ ? max_slots_ : nn::k_max_active_slots);
    const int ckpts = state_ ? state_->checkpoint_slots
                             : (batch_pool_initialized_ ? checkpoint_slots_ : nn::k_max_checkpoint_slots);
    const bool bf16_kv = (kv_format_ == kv::Format::bf16);
    nn::BatchSpec s{};
    s.branch_mode = nn::BranchMode::checkpointed;
    s.page_tokens = pt;
    s.min_prefix_align_tokens = pt;
    s.max_slots = slots;
    s.recommended_max_slots = std::min(slots, 8);
    s.max_kv_pages = max_pages;
    s.mapped_kv_pages = mapped;
    s.checkpoint_slots = ckpts;
    s.kv_page_bytes = kv_bytes_for(pt);
    s.slot_state_bytes = estimate_slot_state_bytes(bf16_kv);
    s.checkpoint_bytes = estimate_checkpoint_slot_bytes(bf16_kv);
    s.max_neural_spec_slots = drafter_ != nullptr ? 1 : 0;
    s.max_suffix_spec_slots = slots;
    s.max_spec_verify_rows = 0;
    return s;
}

void Model::init_batch_pool(const mem::PoolConfig& cfg) {
    const int pt = schedule_.page_tokens();
    const nn::ElasticCtxBounds bounds = nn::resolve_elastic_ctx_bounds(cfg, pt);
    const int req_slots = std::clamp(cfg.max_slots > 0 ? cfg.max_slots : 1, 1, nn::k_max_active_slots);
    const int req_ckpts = std::clamp(cfg.checkpoint_slots, 0, nn::k_max_checkpoint_slots);
    const int target_ctx = bounds.reserved_ctx_tokens > 0 ? bounds.reserved_ctx_tokens : max_ctx_;
    const int prev_chunk = resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    const int next_chunk = resolve_prefill_chunk_tokens(
        cfg.prefill_chunk_tokens > 0 ? cfg.prefill_chunk_tokens
                                     : cfg_.profile.prefill_chunk_tokens);
    const bool chunk_changed = next_chunk != prev_chunk;
    if (cfg.prefill_chunk_tokens > 0) cfg_.profile.prefill_chunk_tokens = cfg.prefill_chunk_tokens;

    const bool geom_changed = !state_ || target_ctx != max_ctx_ || req_slots != max_slots_ ||
                              req_ckpts != checkpoint_slots_ ||
                              bounds.reserved_kv_pages != reserved_kv_pages_ ||
                              bounds.initial_kv_pages != init_kv_pages_ || chunk_changed;
    max_slots_ = req_slots;
    checkpoint_slots_ = req_ckpts;
    reserved_kv_pages_ = bounds.reserved_kv_pages;
    init_kv_pages_ = bounds.initial_kv_pages;
    batch_pool_initialized_ = true;

    if (geom_changed) {
        max_ctx_ = target_ctx;
        kv_resident_ = nullptr;
        state_.reset();
        ensure_state();
    }
    mapped_kv_pages_ = state_->mapped_kv_pages;
    const int sampler_rows = nn::resolve_sampler_max_rows(
        max_slots_, cfg.max_spec_verify_rows, k_step_batch_tokens, drafter_ != nullptr);
    if (!sampler_.is_initialized() || sampler_.max_slots() != max_slots_ ||
        sampler_.max_rows() < sampler_rows) {
        sampler_.init(weights_->cfg.vocab_size, max_slots_, sampler_rows, stream_.get());
    }
    step_graphs_.clear(stream_.get());
    sync_model_info();
}

int Model::resize_kv(const KvResizeRequest& req) {
    switch (req.mode) {
        case KvResizeMode::grow: {
            ensure_state();
            const int mapped = state_->grow_kv_pages(
                req.target_pages, req.min_pages, cfg_.vram_floor_bytes, cfg_.required_vram_floor(),
                cfg_.facts.is_wddm, this, drafter_, stream_.get());
            mapped_kv_pages_ = mapped;
            sync_model_info();
            return mapped;
        }
        case KvResizeMode::shrink: {
            if (!state_) return mapped_kv_pages_;
            const int mapped = state_->shrink_kv_pages(
                req.target_pages, req.release_to_driver, cfg_.vram_floor_bytes, cfg_.required_vram_floor(),
                cfg_.facts.is_wddm, this, drafter_, stream_.get());
            mapped_kv_pages_ = mapped;
            sync_model_info();
            return mapped;
        }
        case KvResizeMode::clamp_ctx: {
            const int new_max_ctx_tokens = req.max_ctx_tokens;
            const int checkpoint_tail_pages = req.tail_pages;
            if (new_max_ctx_tokens <= 0) return mapped_kv_pages_;
            const int pt = std::max(1, schedule_.page_tokens());
            const int clamped_ctx = std::min(max_ctx_, new_max_ctx_tokens);
            const int new_max_pages =
                std::max(1, math::ceil_div(clamped_ctx, pt) + std::max(0, checkpoint_tail_pages));
            if (clamped_ctx >= max_ctx_ && new_max_pages >= reserved_kv_pages_) {
                return mapped_kv_pages_;
            }
            max_ctx_ = clamped_ctx;
            if (reserved_kv_pages_ > new_max_pages) reserved_kv_pages_ = new_max_pages;
            if (init_kv_pages_ > new_max_pages) init_kv_pages_ = new_max_pages;
            if (state_) {
                state_->max_ctx = std::min(state_->max_ctx, new_max_ctx_tokens);
                state_->max_kv_pages = std::min(state_->max_kv_pages, new_max_pages);
                state_->init_mapped_pages =
                    std::min(state_->init_mapped_pages, state_->max_kv_pages);
                if (state_->mapped_kv_pages > new_max_pages) {
                    (void)shrink_kv_pages(new_max_pages, false);
                }
                mapped_kv_pages_ = state_->mapped_kv_pages;
            } else {
                mapped_kv_pages_ = std::min(mapped_kv_pages_, new_max_pages);
            }
            sync_model_info();
            return mapped_kv_pages_;
        }
    }
    return mapped_kv_pages_;
}

void Model::reset_all_state() {
    if (state_) state_->reset(stream_.get());
    pending_tokens_.clear();
    pending_pos_ = 0;
}

void Model::reset_slot(int32_t slot_id) {
    if (slot_id == k_all_slots) {
        reset_all_state();
        return;
    }
    const Stream s = stream_.get();
    if (!state_) {
        if (slot_id == 0) {
            pending_tokens_.clear();
            pending_pos_ = 0;
            if (sampler_.is_initialized()) sampler_.reset_slot(0, s);
        }
        return;
    }
    if (slot_id < 0 || slot_id >= state_->max_slots) return;
    state_->slots.clear_slot(slot_id);
    state_->reset_slot_family(slot_id, s);
    if (sampler_.is_initialized()) sampler_.reset_slot(slot_id, s);
    if (slot_id == 0) {
        pending_tokens_.clear();
        pending_pos_ = 0;
    }
}

void Model::update_kv_pages(const KvPageOp& op) {
    switch (op.kind) {
        case KvPageOpKind::set_slot: {
            ensure_state();
            if (!op.pages.empty()) {
                const int need = max_page_id_in(op.pages) + 1;
                if (need > state_->mapped_kv_pages) (void)grow_kv_pages(need, need);
            }
            state_->set_slot_pages(op.slot_id, op.pages, stream_.get());
            return;
        }
        case KvPageOpKind::copy: {
            ensure_state();
            const int need = std::max(max_page_id_in(op.pages), max_page_id_in(op.src_pages)) + 1;
            if (need > state_->mapped_kv_pages) (void)grow_kv_pages(need, need);
            state_->copy_kv_pages(op.pages, op.src_pages, stream_.get());
            return;
        }
        case KvPageOpKind::invalidate:
            if (state_ && state_->kv_resident_active()) {
                state_->kv_resident->invalidate_pages(op.pages, stream_.get());
            }
            return;
    }
}

void Model::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                               std::span<const int32_t> history_tokens) {
    sampler_.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Model::copy_slot(nn::SlotRef dst, nn::SlotRef src) {
    ensure_state();
    state_->copy_slot(dst, src, stream_.get());
    if (dst.kind == nn::SlotKind::active && src.kind == nn::SlotKind::active &&
        sampler_.is_initialized()) {
        sampler_.copy_slot(dst.id, src.id, stream_.get());
    }
}

bool Model::describe_state_bundle(std::span<const int32_t> page_ids,
                                  std::optional<nn::SlotRef> state_slot, StateBundle& out_bundle,
                                  Stream prepare_stream) {
    if (prepare_stream != nullptr && state_ && state_->kv_resident_active()) {
        state_->kv_resident->drain_d2h_host();
        cuda::sync_download(prepare_stream);
    }
    out_bundle = StateBundle{};
    if (!state_) return false;
    return state_->describe_state_bundle(page_ids, state_slot, host_kv_pages_bytes(page_ids),
                                         out_bundle);
}

bool Model::restore_slot_state(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                               Stream unpack_stream) {
    if (unpack_stream != nullptr) return true;
    ensure_state();
    return state_->apply_slot_metadata(state_slot, metadata, stream_.get());
}

void Model::ensure_slot_pages(int32_t slot_id, int needed_tokens, Stream stream) {
    const int needed_pages = math::ceil_div(std::max(1, needed_tokens), state_->page_tokens);
    if (static_cast<int>(state_->slots.host_slot_pages[static_cast<std::size_t>(slot_id)].size()) <
        needed_pages) {
        if (needed_pages > state_->mapped_kv_pages) {
            (void)grow_kv_pages(needed_pages, needed_pages);
        }
        state_->ensure_default_pages(slot_id, needed_tokens, stream);
    }
}

cuda::GraphOutcome Model::run_step_graphed(const nn::StepKey& key, bool allow_graph,
                                           bool emit_step_io, const char* fallback_reason,
                                           FunctionRef<void(nn::Ctx&)> emit) {
    Stream s = stream_.get();
    if (state_->kv_resident_active()) state_->kv_resident->wait_d2h_on_compute(s);
    const bool is_spec = key.step_kind == static_cast<uint8_t>(nn::StepKind::solo_verify_only);
    models::StepLaunch launch{
        .graphs = &step_graphs_,
        .stream = s,
        .scratch_ptr = state_->scratch.data(),
        .scratch_bytes = state_->scratch.capacity_bytes(),
        .q8_ws = {q8_workspace_.data(), q8_workspace_.bytes()},
        .step_io = emit_step_io ? state_->step_io.ref(state_->step_in_ptr()) : models::StepIoRef{},
        .allow_graph = allow_graph,
        .graphs_enabled = cfg_.use_cuda_graphs,
        .metric = is_spec ? models::StepMetric::spec : models::StepMetric::decode,
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = fallback_reason,
    };
    return models::run_graphed_step(launch, key, emit);
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_state();
    pending_tokens_.assign(tokens.begin(), tokens.end());
    pending_pos_ = position;
    const int n_tok = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tok <= k_max_step_rows, "deepseek::set_inputs: tokens exceed k_max_step_rows");
    Stream s = stream_.get();
    ensure_slot_pages(0, position + std::max(1, n_tok), s);

    state_->step_io.wait_in_consumed();
    StepIn& h_in = *state_->step_io.in_host();
    if (!tokens.empty()) {
        const std::size_t nt = tokens.size();
        for (std::size_t i = 0; i < nt; ++i) {
            h_in.tokens[i] = tokens[i];
            h_in.image_mask[i] =
                (tokens[i] < 0 || tokens[i] == k_image_token_id) ? uint8_t{1} : uint8_t{0};
            h_in.pos[i] = position + static_cast<int32_t>(i);
            h_in.pos64[i] = static_cast<int64_t>(position) + static_cast<int64_t>(i);
        }
    } else {
        h_in.pos[0] = position;
        h_in.pos64[0] = static_cast<int64_t>(position);
    }

    h_in.slots[0] = seppia::kernels::SlotInput{
        .slot_id = 0,
        .token_id = tokens.empty() ? k_pad_token_id : tokens[0],
        .seq_tokens = position,
        .draft_tokens = std::max(0, n_tok - 1),
        .offset_rows = 0,
    };

    const std::size_t n_src = state_->kv_sources.size();
    h_comp_len_stage_.resize(n_src);
    h_post_comp_len_stage_.resize(n_src);
    const std::size_t comp_pos_count = static_cast<std::size_t>(std::min(8, state_->max_batch));
    for (std::size_t si = 0; si < n_src; ++si) {
        auto& src = state_->kv_sources[si];
        const int r = std::max(1, src.ratio);
        const int pre_len = src.compress_lens[0];
        const int new_c = (position + n_tok) / r - position / r;
        const int post_len = pre_len + new_c;
        h_comp_len_stage_[si] = pre_len;
        h_post_comp_len_stage_[si] = post_len;
        for (int i = 0; i < 8; ++i) {
            h_comp_pos64_stage_[static_cast<std::size_t>(i)] =
                static_cast<int64_t>(pre_len + i) * static_cast<int64_t>(r);
        }
        CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &h_comp_len_stage_[si],
                                   sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(src.post_compress_len_dev.data(), &h_post_comp_len_stage_[si],
                                   sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(src.comp_pos_i64_dev.data(), h_comp_pos64_stage_.data(),
                                   comp_pos_count * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    }
}

void Model::reserve_state_engram_stages() {
    if (!state_ || !weights_) return;
    std::vector<std::size_t> rbytes(schedule_.engram_layer_ids.size(), 0u);
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size() &&
            weights_->layers[static_cast<std::size_t>(lid)].engram.table.loaded()) {
            rbytes[i] = weights_->layers[static_cast<std::size_t>(lid)].engram.table.row_bytes();
        }
    }
    state_->reserve_engram_stages(rbytes);
}

nn::StepKey Model::make_step_key(const StepKeySpec& spec) const noexcept {
    const int l2_thresh =
        (weights_->cfg.candidate_topk_blocks > 0 ? weights_->cfg.candidate_topk_blocks
                                                 : k_candidate_topk_blocks) *
        (weights_->cfg.candidate_block_size > 0 ? weights_->cfg.candidate_block_size
                                                : k_candidate_block_size);
    uint32_t source_mode_mask = 0u;
    uint16_t pos_mode = 0u;
    if (!spec.is_multi_slot && spec.batch_bucket_slots <= 1) {
        const int max_r = max_compress_ratio();
        pos_mode = static_cast<uint16_t>(pending_pos_ % max_r);
        for (std::size_t si = 0; si < state_->kv_sources.size() && si < 16u; ++si) {
            const auto& kv = state_->kv_sources[si];
            const int r = std::max(1, kv.ratio);
            const int delta = (pending_pos_ + spec.m) / r - pending_pos_ / r;
            const int post_comp = kv.compress_lens[0] + delta;
            const uint32_t mode = (post_comp > l2_thresh) ? 1u : 0u;
            source_mode_mask |= (mode << (static_cast<unsigned>(si) * 2u));
        }
    }
    const uint8_t flags = static_cast<uint8_t>(
        (has_forward_flag(spec.flags, k_fwd_record_taps) ? 1u : 0u) |
        (has_forward_flag(spec.flags, k_fwd_record_verify_history) ? 2u : 0u) | 4u |
        ((state_ != nullptr && state_->kv_resident_active()) ? 8u : 0u) |
        (spec.is_multi_slot ? 16u : 0u));
    const uint8_t step_kind =
        static_cast<uint8_t>((!spec.is_multi_slot && spec.batch_bucket_slots <= 1 && spec.m > 1)
                                 ? nn::StepKind::solo_verify_only
                                 : nn::StepKind::linear_decode);
    const uint64_t family_bits =
        static_cast<uint64_t>(source_mode_mask) | (static_cast<uint64_t>(pos_mode) << 32u) |
        (static_cast<uint64_t>(static_cast<uint16_t>(spec.island + 1)) << 48u);
    return nn::StepKey{
        .bucket_rows = static_cast<uint16_t>(spec.m),
        .bucket_slots = static_cast<uint16_t>(spec.batch_bucket_slots),
        .head_kind = static_cast<uint8_t>(nn::StepHeadKind::dense_logits),
        .step_kind = step_kind,
        .kv_format = static_cast<uint8_t>(state_->kv_fmt),
        .flags = flags,
        .kv_generation = state_ ? state_->kv_generation : 0u,
        .device_index = device_index_,
        .active_lora_hash = weights_->active_lora_hash,
        .edit_plan_hash = edit_plan_.hash,
        .family_bits = family_bits,
    };
}

const float* Model::run_step_impl(int m, bool allow_graph, bool record_verify_history) {
    ensure_state();
    SEPPIA_CHECK(m > 0 && m <= state_->max_batch, "deepseek::Model::run_step: m out of range");
    const bool record_taps = drafter_ != nullptr && drafter_->has_taps();

    struct LoadedEngram {
        int stage_idx = 0;
        int layer_id = 0;
    };
    std::vector<LoadedEngram> active_engrams;
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size()) {
            const auto& lw = weights_->layers[static_cast<std::size_t>(lid)];
            if (lw.has_engram && lw.engram.table.loaded()) {
                active_engrams.push_back(LoadedEngram{static_cast<int>(i), lid});
            }
        }
    }

    auto islands_clean = [&]() -> bool {
        if (active_engrams.size() > state_->engram_ready_ev.size() || pending_tokens_.empty()) {
            return false;
        }
        for (const auto& eng : active_engrams) {
            if (eng.layer_id <= 0 || eng.layer_id >= weights_->cfg.num_layers) return false;
            const int kv_src = schedule_.kv_source_of(eng.layer_id);
            if (kv_src >= 0 && kv_src < eng.layer_id) return false;
        }
        return true;
    };

    const bool can_graph =
        allow_graph && cfg_.use_cuda_graphs && weights_->supports_in_graph_experts;
    if (allow_graph && cfg_.use_cuda_graphs && !weights_->supports_in_graph_experts) {
        perf::state().decode_graph().hit(false, "tier3_nvme_experts", false);
    }

    std::vector<int> prev_comp_lens(state_->kv_sources.size(), 0);
    for (std::size_t i = 0; i < state_->kv_sources.size(); ++i) {
        prev_comp_lens[i] = state_->kv_sources[i].compress_lens[0];
    }

    auto advance_state_after_graph = [&]() {
        for (std::size_t i = 0; i < state_->kv_sources.size(); ++i) {
            auto& kv = state_->kv_sources[i];
            const int r = std::max(1, kv.ratio);
            const int delta = (pending_pos_ + m) / r - pending_pos_ / r;
            kv.compress_lens[0] = prev_comp_lens[i] + delta;
        }
        state_->slots.host_slot_pos[0] = pending_pos_ + m;
        push_recent_tokens(state_->slot_recent_tokens[0], pending_tokens_);
    };

    Stream s = stream_.get();
    StepIn* const step_in_dev = state_->step_in_ptr();
    const ForwardFlags step_flags =
        (record_taps ? k_fwd_record_taps : k_fwd_none) |
        (record_verify_history ? k_fwd_record_verify_history : k_fwd_none);
    const auto make_step_fargs = [&](int start_layer, int end_layer, ForwardFlags flags,
                                     bool eager_host_engram) {
        ForwardArgs fargs{};
        fargs.tokens = m;
        fargs.pos_base = pending_pos_;
        fargs.slot_id = 0;
        fargs.batch_bucket_slots = 1;
        fargs.start_layer = start_layer;
        fargs.end_layer = end_layer;
        fargs.flags = flags | step_flags;
        fargs.pos_dev = step_in_dev->pos.data();
        fargs.pos_i64_dev = step_in_dev->pos64.data();
        fargs.tok_dev = step_in_dev->tokens.data();
        fargs.step_slots_dev = step_in_dev->slots.data();
        fargs.image_mask_dev = step_in_dev->image_mask.data();
        if (start_layer > 0 || end_layer >= 0) {
            fargs.carry_x_dev = static_cast<__nv_bfloat16*>(state_->carry_x_dev.data());
            fargs.carry_pre_dev = static_cast<float*>(state_->carry_pre_dev.data());
        }
        if (eager_host_engram) {
            fargs.host_tokens = pending_tokens_;
            fargs.prev_tokens = state_->slot_recent_tokens[0];
        }
        fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
        fargs.logits_out_dev = has_forward_flag(flags, k_fwd_head)
                                   ? static_cast<float*>(state_->logits_dev.data())
                                   : nullptr;
        return fargs;
    };

    if (can_graph && active_engrams.empty()) {
        const nn::StepKey key = make_step_key({.m = m, .flags = step_flags});
        const ForwardArgs fargs = make_step_fargs(0, -1, k_fwd_embed | k_fwd_head, false);
        auto emit_step = [&](nn::Ctx& c) {
            run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts,
                        cfg_.profile.precision.paths, fargs);
        };
        (void)run_step_graphed(key, true, true, "deepseek: step graph capture failed", emit_step);
        advance_state_after_graph();
        return static_cast<const float*>(state_->logits_dev.data());
    } else if (can_graph && !active_engrams.empty() && islands_clean()) {
        for (std::size_t i = 0; i < active_engrams.size(); ++i) {
            const auto& eng = active_engrams[i];
            const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
            const std::size_t total_rows =
                static_cast<std::size_t>(m) * static_cast<std::size_t>(k_engram_total_heads);
            const std::size_t stage_bytes = total_rows * lw.engram.table.row_bytes();
            auto& stage = state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)];
            SEPPIA_CHECK(stage.capacity_bytes() >= stage_bytes,
                         "deepseek::run_step: unbound Engram staging");
            stage.wait_host_ready();
            weights::HostTablePrefetchJob job{};
            job.slot = static_cast<int>(i);
            job.table = &lw.engram.table;
            job.row_ids_u64.resize(total_rows);
            hash_engram_tokens(lw.engram.params, pending_tokens_, state_->slot_recent_tokens[0],
                               job.row_ids_u64);
            job.host_dst = stage.host_data();
            state_->engram_worker.submit(std::move(job));
        }

        auto run_island = [&](int island_id, int l0, int l1, bool is_last) {
            const nn::StepKey key =
                make_step_key({.m = m, .island = island_id, .flags = step_flags});
            const ForwardFlags flags =
                (island_id == 0 ? k_fwd_embed : k_fwd_preuploaded_engram) |
                (is_last ? k_fwd_head : k_fwd_none);
            const ForwardArgs fargs = make_step_fargs(l0, l1, flags, false);
            auto emit_island = [&](nn::Ctx& c) {
                run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts,
                            cfg_.profile.precision.paths, fargs);
            };
            (void)run_step_graphed(key, true, island_id == 0,
                                   "deepseek: island graph capture failed", emit_island);
        };

        run_island(0, 0, active_engrams[0].layer_id, false);
        for (std::size_t i = 0; i < active_engrams.size(); ++i) {
            const auto& eng = active_engrams[i];
            const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
            const std::size_t upload_bytes = static_cast<std::size_t>(m) *
                                             static_cast<std::size_t>(k_engram_total_heads) *
                                             lw.engram.table.row_bytes();
            state_->engram_worker.wait_slot(static_cast<int>(i));
            if (state_->engram_consumed_armed[i]) {
                state_->engram_consumed_ev[i].wait(state_->engram_copy_stream.get());
            }
            state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)].upload_async(
                upload_bytes, state_->engram_copy_stream.get());
            state_->engram_ready_ev[i].record(state_->engram_copy_stream.get());
            state_->engram_ready_ev[i].wait(s);
            const int l_end = (i + 1u < active_engrams.size()) ? active_engrams[i + 1u].layer_id
                                                               : weights_->cfg.num_layers;
            const bool is_last = (i + 1u == active_engrams.size());
            run_island(static_cast<int>(i + 1u), eng.layer_id, l_end, is_last);
            state_->engram_consumed_ev[i].record(s);
            state_->engram_consumed_armed[i] = true;
        }

        advance_state_after_graph();
        return static_cast<const float*>(state_->logits_dev.data());
    }

    const nn::StepKey eager_key = make_step_key({.m = m, .flags = step_flags});
    const ForwardArgs eager_fargs = make_step_fargs(0, -1, k_fwd_embed | k_fwd_head, true);
    auto emit_eager = [&](nn::Ctx& c) {
        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths,
                    eager_fargs);
    };
    (void)run_step_graphed(eager_key, false, true, "eager", emit_eager);

    state_->slots.host_slot_pos[0] = pending_pos_ + m;
    push_recent_tokens(state_->slot_recent_tokens[0], pending_tokens_);
    return static_cast<const float*>(state_->logits_dev.data());
}

const float* Model::run_step(int m) { return run_step_impl(m, true); }

const float* Model::run_step_eager(int m) { return run_step_impl(m, false); }

const float* Model::step_logits(std::span<const int32_t> tokens, int pos) {
    set_inputs(tokens, pos);
    return run_step(static_cast<int>(tokens.size()));
}

PrefillOut Model::prefill_layer_major(const PrefillRequest& req,
                                         const std::vector<vision::EncodedImage>& img_embs) {
    PrefillOut res{};
    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    const auto su = static_cast<std::size_t>(slot_id);
    const ModelConfig& cfg = weights_->cfg;
    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int num_layers = cfg.num_layers;
    const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
    const int window_size = cfg.sliding_window > 0 ? cfg.sliding_window : k_window_tokens;
    const int last_kv_src =
        schedule_.kv_source_layer_ids.empty() ? -1 : schedule_.kv_source_layer_ids.back();
    const int mask_stride = state_->l20_block_mask_stride;
    float* const slot_logits_dev =
        static_cast<float*>(state_->logits_dev.data()) + su * static_cast<std::size_t>(cfg.vocab_size);

    const int chunk_tokens = resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    const std::size_t free_vram =
        cuda::try_available_vram_above_floor(-1, cfg_.vram_floor_bytes).value_or(0);
    const std::size_t per_tok_bytes =
        static_cast<std::size_t>(hc_count) * hidden * sizeof(__nv_bfloat16) +
        static_cast<std::size_t>(hc_count) * sizeof(float) +
        static_cast<std::size_t>(idx_topk) * sizeof(int32_t) +
        static_cast<std::size_t>(mask_stride) + sizeof(int32_t) + 1u;
    const std::size_t chunk_io_bytes =
        static_cast<std::size_t>(chunk_tokens) * (sizeof(int32_t) + hidden * sizeof(__nv_bfloat16));
    const std::size_t raw_budget = free_vram / 2u;
    const std::size_t budget_vram =
        raw_budget > chunk_io_bytes ? (raw_budget - chunk_io_bytes) : 0u;
    const int max_sb = std::clamp(
        per_tok_bytes > 0 ? static_cast<int>(budget_vram / per_tok_bytes) : 1024, 64, 4096);

    const std::vector<int32_t> init_recent = state_->slot_recent_tokens[su];
    h_comp_len_stage_.resize(std::max<std::size_t>(1u, state_->kv_sources.size()));

    for (int sb_off = 0; sb_off < total; sb_off += max_sb) {
        if (req.cancel.is_requested()) {
            res.cancelled = true;
            return res;
        }
        const int sb_n = std::min(max_sb, total - sb_off);
        const bool is_last_sb = (sb_off + sb_n == total);
        const int rem_after_sb = total - (sb_off + sb_n);

        cuda::DeviceBuffer carry_x(static_cast<std::size_t>(sb_n) * hc_count * hidden *
                                   sizeof(__nv_bfloat16));
        cuda::DeviceBuffer carry_pre(static_cast<std::size_t>(sb_n) * hc_count * sizeof(float));
        cuda::DeviceBuffer sb_sel(static_cast<std::size_t>(sb_n) * idx_topk * sizeof(int32_t));
        cuda::DeviceBuffer sb_l20_mask(static_cast<std::size_t>(sb_n) *
                                       static_cast<std::size_t>(std::max(1, mask_stride)));
        cuda::DeviceBuffer sb_mask_dev(static_cast<std::size_t>(sb_n));
        cuda::DeviceBuffer chunk_toks(static_cast<std::size_t>(chunk_tokens) * sizeof(int32_t));
        cuda::DeviceBuffer chunk_emb(static_cast<std::size_t>(chunk_tokens) * hidden *
                                     sizeof(__nv_bfloat16));
        cuda::StreamDrain sb_drain(stream_.get());

        (void)sanitize_prompt_tokens(
            req.tokens.subspan(static_cast<std::size_t>(sb_off), static_cast<std::size_t>(sb_n)),
            h_prefill_safe_toks_, h_prefill_mask_);
        CUDA_CHECK(cudaMemcpyAsync(sb_mask_dev.data(), h_prefill_mask_.data(),
                                   static_cast<std::size_t>(sb_n), cudaMemcpyHostToDevice,
                                   stream_.get()));

        for (int off = 0; off < sb_n; off += chunk_tokens) {
            const int n = std::min(chunk_tokens, sb_n - off);
            prefill_tok_ring_.upload(
                static_cast<int32_t*>(chunk_toks.data()),
                std::span<const int32_t>(h_prefill_safe_toks_.data() + off,
                                         static_cast<std::size_t>(n)),
                stream_.get(), "deepseek: prefill_layer_major token H2D fallback");
            nn::Ctx c_emb = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
            nn::Embedding emb_op{.table = weights_->embed};
            emb_op.forward(c_emb, static_cast<const int32_t*>(chunk_toks.data()), n,
                           nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(chunk_emb.data()),
                                                     n, hidden});
            if (!img_embs.empty()) {
                splice_vision_embeddings(img_embs, req.start_pos + sb_off + off, n, hidden,
                                         static_cast<__nv_bfloat16*>(chunk_emb.data()),
                                         stream_.get());
            }
            auto* dst_x = static_cast<__nv_bfloat16*>(carry_x.data()) +
                          static_cast<std::size_t>(off) * hc_count * hidden;
            auto* dst_p =
                static_cast<float*>(carry_pre.data()) + static_cast<std::size_t>(off) * hc_count;
            kernels::repeat_streams_bf16(chunk_emb.data(), dst_x, n, hidden, hc_count,
                                         stream_.get());
            kernels::init_pre_mix_f32(dst_p, n, hc_count, stream_.get());
        }

        std::vector<int32_t> prev_buf;
        prev_buf.reserve(8);
        std::vector<int64_t> layer_freq(static_cast<std::size_t>(std::max(1, cfg.experts)), 0);

        for (int l = 0; l < num_layers; ++l) {
            if (req.cancel.is_requested()) {
                res.cancelled = true;
                return res;
            }
            const DecoderSuffixBounds gb = compute_decoder_suffix_bounds(
                total, l, num_layers, last_kv_src, window_size, 1);
            const int local_full_beg = std::clamp(gb.full_start - sb_off, 0, sb_n);
            const int local_warm_beg = std::clamp(gb.warm_start - sb_off, 0, sb_n);
            const int local_warm_end = std::clamp(gb.warm_start + gb.warm_rows - sb_off, 0, sb_n);

            if (local_warm_end > local_warm_beg) {
                for (int off = local_warm_beg; off < local_warm_end; off += chunk_tokens) {
                    const int n = std::min(chunk_tokens, local_warm_end - off);
                    nn::Ctx cw = nn::Ctx::over(state_->scratch.data(),
                                               state_->scratch.capacity_bytes(), stream_.get(), {},
                                               {q8_workspace_.data(), q8_workspace_.bytes()});
                    const auto* cx = static_cast<const __nv_bfloat16*>(carry_x.data()) +
                                     static_cast<std::size_t>(off) * hc_count * hidden;
                    const auto* cp = static_cast<const float*>(carry_pre.data()) +
                                     static_cast<std::size_t>(off) * hc_count;
                    run_layer_kv_warm(cw, *weights_, *state_, l, n, req.start_pos + sb_off + off,
                                      cx, cp, cfg_.facts, cfg_.profile.precision.paths, slot_id);
                }
            }

            if (local_full_beg >= sb_n) continue;

            std::fill(layer_freq.begin(), layer_freq.end(), 0);
            const DecoderSuffixBounds next_gb =
                (l + 1 < num_layers)
                    ? compute_decoder_suffix_bounds(total, l + 1, num_layers, last_kv_src,
                                                    window_size, 1)
                    : DecoderSuffixBounds{};
            const bool is_kv_src = schedule_.is_kv_source(l);
            const int kv_src_idx = is_kv_src ? schedule_.kv_source_slot(l) : -1;

            for (int off = local_full_beg; off < sb_n; off += chunk_tokens) {
                const int n = std::min(chunk_tokens, sb_n - off);
                const int global_off = sb_off + off;
                prev_buf.clear();
                if (global_off < 8) {
                    const int take_init =
                        std::min(static_cast<int>(init_recent.size()), 8 - global_off);
                    const std::size_t skip =
                        init_recent.size() - static_cast<std::size_t>(take_init);
                    prev_buf.insert(prev_buf.end(), init_recent.begin() + skip, init_recent.end());
                    for (int k = 0; k < global_off; ++k) {
                        prev_buf.push_back(req.tokens[static_cast<std::size_t>(k)]);
                    }
                } else {
                    for (int k = global_off - 8; k < global_off; ++k) {
                        prev_buf.push_back(req.tokens[static_cast<std::size_t>(k)]);
                    }
                }

                const bool skip_ffn = (l == last_kv_src && l + 1 < num_layers &&
                                       global_off + n <= next_gb.warm_start);

                nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get(), {},
                                          {q8_workspace_.data(), q8_workspace_.bytes()});
                ForwardArgs fargs{};
                fargs.tokens = n;
                fargs.pos_base = req.start_pos + global_off;
                fargs.slot_id = slot_id;
                fargs.start_layer = l;
                fargs.end_layer = l + 1;
                fargs.flags = k_fwd_prefill | (skip_ffn ? k_fwd_skip_ffn : k_fwd_none);
                fargs.image_mask_dev =
                    static_cast<const uint8_t*>(sb_mask_dev.data()) + static_cast<std::size_t>(off);
                fargs.carry_x_dev = static_cast<__nv_bfloat16*>(carry_x.data()) +
                                    static_cast<std::size_t>(off) * hc_count * hidden;
                fargs.carry_pre_dev = static_cast<float*>(carry_pre.data()) +
                                      static_cast<std::size_t>(off) * hc_count;
                fargs.ext_shared_sel_dev = static_cast<int32_t*>(sb_sel.data()) +
                                           static_cast<std::size_t>(off) * idx_topk;
                fargs.ext_l20_block_mask_dev =
                    static_cast<uint8_t*>(sb_l20_mask.data()) +
                    static_cast<std::size_t>(off) *
                        static_cast<std::size_t>(std::max(1, mask_stride));
                fargs.ext_l20_block_mask_stride = mask_stride;
                fargs.host_tokens = req.tokens.subspan(static_cast<std::size_t>(global_off),
                                                       static_cast<std::size_t>(n));
                fargs.prev_tokens = prev_buf;
                fargs.expert_freq_out = &layer_freq;
                fargs.total_prompt_tokens = total;
                fargs.chunk_prompt_offset = global_off;
                run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts,
                            cfg_.profile.precision.paths, fargs);

                if (is_kv_src && kv_src_idx >= 0) {
                    const auto ksu = static_cast<std::size_t>(kv_src_idx);
                    auto& src = state_->kv_sources[ksu];
                    h_comp_len_stage_[ksu] = static_cast<int32_t>(src.compress_lens[su]);
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<int32_t*>(src.compress_len_dev.data()) + su,
                        &h_comp_len_stage_[ksu], sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_.get()));
                }
            }

            const auto& lw = weights_->layers[static_cast<std::size_t>(l)];
            if (is_last_sb && lw.experts_offloaded && weights_->expert_tier != nullptr &&
                lw.expert_tier_index >= 0 && cfg.experts > 0) {
                std::vector<int32_t> ranked(static_cast<std::size_t>(cfg.experts));
                std::iota(ranked.begin(), ranked.end(), 0);
                std::stable_sort(ranked.begin(), ranked.end(), [&](int32_t a, int32_t b) {
                    return layer_freq[static_cast<std::size_t>(a)] >
                           layer_freq[static_cast<std::size_t>(b)];
                });
                weights_->expert_tier->seed_lru_experts(
                    static_cast<std::size_t>(lw.expert_tier_index), ranked, stream_.get());
            }
            if (rem_after_sb > 0 && l == last_kv_src) {
                const DecoderSuffixBounds next_any = compute_decoder_suffix_bounds(
                    total, l + 1, num_layers, last_kv_src, window_size, 1);
                if (sb_off + sb_n <= next_any.warm_start) break;
            }
        }

        if (is_last_sb && req.wants_logits) {
            nn::Ctx ch = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                       stream_.get(), {},
                                       {q8_workspace_.data(), q8_workspace_.bytes()});
            auto sub_in = ch.alloc<__nv_bfloat16>(1, hidden);
            auto norm_in = ch.alloc<__nv_bfloat16>(1, hidden);
            const auto* last_x = static_cast<const __nv_bfloat16*>(carry_x.data()) +
                                 static_cast<std::size_t>(sb_n - 1) * hc_count * hidden;
            const auto* last_p = static_cast<const float*>(carry_pre.data()) +
                                 static_cast<std::size_t>(sb_n - 1) * hc_count;
            seppia::kernels::norm::mhc::pre_collapse(last_x, last_p, 1, hidden, hc_count,
                                                     sub_in.data, stream_.get());
            seppia::kernels::norm::rms_norm(sub_in.data, weights_->final_norm, 1, hidden,
                                            cfg.rms_norm_eps, norm_in.data, stream_.get());
            nn::LmHead head{.w = weights_->lm_head,
                            .facts = &cfg_.facts,
                            .paths = &cfg_.profile.precision.paths};
            emit_lm_head(ch, head, norm_in,
                         LmHeadEmitArgs{
                             .path = nn::HeadSamplePath::dense_logits,
                             .logits_dev = slot_logits_dev,
                         });
        }

        res.processed_tokens = sb_off + sb_n;
    }

    auto& recent = state_->slot_recent_tokens[su];
    const int keep_from = std::max(0, total - 8);
    if (total >= 8) recent.clear();
    push_recent_tokens(recent, req.tokens.subspan(static_cast<std::size_t>(keep_from)));
    state_->slots.host_slot_pos[su] = req.start_pos + total;
    res.last_logits_dev = req.wants_logits ? slot_logits_dev : nullptr;
    return res;
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return vision::measure_vision_request(images, vision_.get());
}

void Model::prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                    spec::Drafter* drafter) {
    SEPPIA_CHECK(out.size() >= reqs.size(), "deepseek::prefill: output span too small");
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        out[i] = prefill_one(reqs[i], drafter);
    }
}

PrefillOut Model::prefill_one(const PrefillRequest& req, spec::Drafter* drafter) {
    ensure_state();
    PrefillOut res{};
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return res;
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "deepseek::prefill: slot_id out of range");
    const auto su = static_cast<std::size_t>(slot_id);
    if (req.start_pos == 0) state_->reset_slot(slot_id, stream_.get());

    const int full_end = req.start_pos + total;
    if (!req.page_ids.empty()) {
        const int need_map = max_page_id_in(req.page_ids) + 1;
        if (need_map > state_->mapped_kv_pages) {
            (void)grow_kv_pages(need_map, need_map);
        }
        state_->set_slot_pages(slot_id, req.page_ids, stream_.get());
    } else {
        ensure_slot_pages(slot_id, full_end, stream_.get());
    }

    const int hidden = weights_->cfg.hidden;
    VramLoan vis_loan;
    std::vector<vision::EncodedImage> img_embs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(has_vision(),
                     "deepseek::prefill: prompt contains images but vision is disabled");
        const auto active =
            vision::filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_end);
        const std::size_t vis_need = vision_encode_scratch_bytes(active);
        ReclaimTargets targets{};
        targets.stream = stream_.get();
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.mode =
            cfg_.has_user_vram_limit ? ReclaimMode::strict_floor : ReclaimMode::advisory;
        targets.model = this;
        vis_loan = reclaim_vram(targets, vis_need);
        vision::ScratchScope vis_guard(
            vision_.get(), stream_.get(),
            models::should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
                                                  vis_loan.did_reclaim()));
        img_embs.reserve(active.size());
        for (const auto& img : active) {
            if (req.cancel.is_requested()) {
                res.cancelled = true;
                return res;
            }
            cuda::DeviceBuffer enc = vision_->encode(img.rgb->data(), img.height_px, img.width_px);
            const int img_rows = static_cast<int>(
                enc.bytes() / (static_cast<std::size_t>(hidden) * sizeof(uint16_t)));
            vision::EncodedImage ei{};
            ei.embeddings = std::move(enc);
            ei.begin_pos = img.token_pos;
            ei.end_pos = img.token_pos + img_rows;
            ei.total_tokens = img_rows;
            img_embs.push_back(std::move(ei));
        }
    }

    const int chunk_tokens = resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    if (weights_->has_offloaded_experts && total >= 512 && !req.record_taps) {
        const ModelConfig& mc = weights_->cfg;
        const int hc_count = mc.hc_count > 0 ? mc.hc_count : k_hc_count;
        const int idx_topk = mc.indexer_budget > 0 ? mc.indexer_budget : k_indexer_topk;
        const std::size_t per_tok_bytes =
            static_cast<std::size_t>(hc_count) * hidden * sizeof(__nv_bfloat16) +
            static_cast<std::size_t>(hc_count) * sizeof(float) +
            static_cast<std::size_t>(idx_topk) * sizeof(int32_t) +
            static_cast<std::size_t>(state_->l20_block_mask_stride) + sizeof(int32_t) + 1u;
        const std::size_t min_sb_bytes =
            std::size_t{64} * per_tok_bytes +
            static_cast<std::size_t>(chunk_tokens) *
                (sizeof(int32_t) + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
        const std::size_t free_vram =
            cuda::try_available_vram_above_floor(-1, cfg_.vram_floor_bytes).value_or(0);
        if (free_vram >= min_sb_bytes) {
            return prefill_layer_major(req, img_embs);
        }
    }
    const int tail_start = std::max(0, total - k_prompt_skip_tail_tokens);
    constexpr std::size_t k_io_align = 256;
    std::size_t io_off = 0;
    auto io_slice = [&](std::size_t bytes) {
        io_off = math::align_up(io_off, k_io_align);
        const std::size_t cur = io_off;
        io_off += bytes;
        return cur;
    };
    const std::size_t off_toks =
        io_slice(static_cast<std::size_t>(chunk_tokens) * sizeof(int32_t));
    const std::size_t off_mask = io_slice(static_cast<std::size_t>(chunk_tokens));
    const std::size_t off_emb = io_slice(static_cast<std::size_t>(chunk_tokens) *
                                         static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t off_taps =
        io_slice(static_cast<std::size_t>(chunk_tokens) * 3u * static_cast<std::size_t>(hidden) *
                 sizeof(__nv_bfloat16));
    if (state_->prefill_io_arena.capacity_bytes() < io_off) {
        state_->prefill_io_arena.resize(io_off, stream_.get());
    }
    auto* io_base = static_cast<std::byte*>(state_->prefill_io_arena.data());
    auto* chunk_toks_dev = reinterpret_cast<int32_t*>(io_base + off_toks);
    auto* chunk_mask_dev = reinterpret_cast<uint8_t*>(io_base + off_mask);
    auto* chunk_emb_dev = reinterpret_cast<__nv_bfloat16*>(io_base + off_emb);
    auto* chunk_taps_dev = reinterpret_cast<__nv_bfloat16*>(io_base + off_taps);

    float* const slot_logits_dev =
        static_cast<float*>(state_->logits_dev.data()) +
        su * static_cast<std::size_t>(weights_->cfg.vocab_size);
    h_comp_len_stage_.resize(std::max<std::size_t>(1u, state_->kv_sources.size()));

    for (int off = 0; off < total; off += chunk_tokens) {
        if (req.cancel.is_requested()) {
            res.cancelled = true;
            return res;
        }
        const int n = std::min(chunk_tokens, total - off);
        const bool is_last_chunk = (off + n == total);
        const bool skip_chunk =
            cfg_.allow_prompt_skip && !req.record_taps && (off + n <= tail_start);

        std::span<const int32_t> tok_span =
            req.tokens.subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(n));
        const bool has_img_in_chunk =
            sanitize_prompt_tokens(tok_span, h_prefill_safe_toks_, h_prefill_mask_);
        prefill_tok_ring_.upload(chunk_toks_dev, h_prefill_safe_toks_, stream_.get(),
                                 "deepseek: prefill token H2D fallback");
        CUDA_CHECK(cudaMemcpyAsync(chunk_mask_dev, h_prefill_mask_.data(),
                                   static_cast<std::size_t>(n), cudaMemcpyHostToDevice,
                                   stream_.get()));

        const __nv_bfloat16* emb_override = nullptr;
        if (has_img_in_chunk && !img_embs.empty()) {
            nn::Ctx c_emb = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
            nn::Embedding emb_op{.table = weights_->embed};
            emb_op.forward(c_emb, chunk_toks_dev, n,
                           nn::Tensor<__nv_bfloat16>{chunk_emb_dev, n, hidden});
            splice_vision_embeddings(img_embs, req.start_pos + off, n, hidden, chunk_emb_dev,
                                     stream_.get());
            emb_override = chunk_emb_dev;
        }

        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                  stream_.get(), {},
                                  {q8_workspace_.data(), q8_workspace_.bytes()});
        ForwardArgs fargs{};
        fargs.tokens = n;
        fargs.pos_base = req.start_pos + off;
        fargs.slot_id = slot_id;
        fargs.flags = k_fwd_embed | k_fwd_head | k_fwd_prefill | k_fwd_logits_last_row_only |
                      ((req.record_taps && drafter != nullptr) ? k_fwd_record_taps : k_fwd_none) |
                      (skip_chunk ? k_fwd_allow_prompt_skip : k_fwd_none);
        fargs.tok_dev = chunk_toks_dev;
        fargs.embed_override_dev = emb_override;
        fargs.image_mask_dev = chunk_mask_dev;
        fargs.host_tokens = tok_span;
        fargs.prev_tokens = state_->slot_recent_tokens[su];
        fargs.taps_out_dev = chunk_taps_dev;
        fargs.logits_out_dev = (is_last_chunk && req.wants_logits) ? slot_logits_dev : nullptr;

        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths,
                    fargs);
        for (std::size_t si = 0; si < state_->kv_sources.size(); ++si) {
            auto& src = state_->kv_sources[si];
            h_comp_len_stage_[si] = static_cast<int32_t>(src.compress_lens[su]);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(src.compress_len_dev.data()) + su,
                                       &h_comp_len_stage_[si], sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
        }

        if (drafter != nullptr && req.record_taps) {
            models::notify_drafter_prefill({
                .drafter = drafter,
                .tokens = tok_span,
                .taps_dev = reinterpret_cast<const uint16_t*>(chunk_taps_dev),
                .tap_row_elems = 3 * hidden,
                .slot_id = slot_id,
                .pos0 = req.start_pos + off,
                .stream = stream_.get(),
            });
        }

        push_recent_tokens(state_->slot_recent_tokens[su], tok_span);
        state_->slots.host_slot_pos[su] = req.start_pos + off + n;
        res.processed_tokens = off + n;
    }

    res.last_logits_dev = req.wants_logits ? slot_logits_dev : nullptr;
    return res;
}

void Model::clear_caches(bool graphs_only) {
    step_graphs_.clear(stream_.get());
    if (graphs_only) return;
    if (state_) state_->prefill_io_arena.resize(0, stream_.get());
    if (drafter_) drafter_->clear_caches();
}

KvMemoryStats Model::compute_kv_memory_stats() const noexcept {
    std::size_t committed = 0;
    std::size_t reserved = 0;
    std::size_t reservoir = 0;
    if (state_) {
        for (const auto& r : state_->window_rings) {
            committed += r.bytes();
            reserved += r.bytes();
        }
        for (const auto& s : state_->kv_sources) {
            committed += s.compressed_kv_heap.mapped_bytes() + s.indexer_k_heap.mapped_bytes();
            reserved += s.compressed_kv_heap.reserved_bytes() + s.indexer_k_heap.reserved_bytes();
        }
        reservoir = state_->kv_reservoir.cached_bytes();
    }
    return KvMemoryStats{committed, reserved, reservoir};
}

void register_family() { register_factory(ArchFamily::deepseek, &make_runtime); }

}  // namespace seppia::models::deepseek
