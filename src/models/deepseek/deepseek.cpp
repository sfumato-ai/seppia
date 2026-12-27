#include "models/deepseek/deepseek.h"
#include "models/common/vision/layout.h"
#include "models/common/vram_reclaim.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/common/qcache.h"
#include "models/common/registry.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/round.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/forward.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "seppia/vram.h"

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

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<DeepSeekRuntime>(cfg, std::move(edit_plan));
}

int max_page_id_in(std::span<const int32_t> page_ids) noexcept {
    int max_id = -1;
    for (int32_t pid : page_ids) {
        if (pid > max_id) max_id = pid;
    }
    return max_id;
}

}  // namespace

DeepSeekRuntime::DeepSeekRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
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

    sample_out_dev_ = cuda::DeviceBuffer(sizeof(int32_t) * 8u);
    const auto swb = kernels::head::workspace_bytes(8);
    sampler_ws_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.scratch_bytes, 4096u));
    sampler_cnt_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.counter_bytes, 256u));
    CUDA_CHECK(cudaMemsetAsync(sampler_cnt_dev_.data(), 0, sampler_cnt_dev_.bytes(), stream_.get()));
    q8_workspace_ = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
    kernels::dense::init_q8_workspace(q8_workspace_.data(), q8_workspace_.bytes(), stream_.get());
    mapped_kv_pages_ = 0;
    batch_sampler_.init(weights_->cfg.vocab_size, 1, k_step_batch_tokens, stream_.get());

    uint64_t h = 14695981039346656037ULL;
    const ModelConfig& mc = weights_->cfg;
    const auto mix_i = [&](int v) noexcept {
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
    };
    mix_i(mc.num_layers);
    mix_i(mc.hidden);
    mix_i(mc.vocab_size);
    mix_i(mc.experts);
    mix_i(mc.top_k);
    mix_i(mc.q_heads);
    mix_i(mc.kv_heads);
    mix_i(mc.head_dim);
    mix_i(mc.inter_size);
    mix_i(mc.shared_inter_size);
    mix_i(mc.q_lora_rank);
    mix_i(mc.o_lora_rank);
    mix_i(mc.o_groups);
    mix_i(mc.kv_lora_rank);
    mix_i(mc.qk_rope_head_dim);
    mix_i(mc.rotary_dim);
    mix_i(mc.hc_count);
    mix_i(mc.ple_layer_idx);
    mix_i(mc.ple_embed_dim);
    mix_i(mc.num_nextn_predict_layers);
    mix_i(mc.kv_bytes_per_token_fp8);
    mix_i(mc.kv_bytes_per_token_fp16);
    mix_i(mc.has_vision ? 1 : 0);
    mix_i(mc.has_mtp ? 1 : 0);
    h = math::fnv1a64(os::path_utf8(cfg_.model_path), h);
    h = math::hash_combine(h, qcache::fingerprint(cfg_.model_path, cfg_.extra_weights));
    for (const auto& extra : cfg_.extra_weights) {
        h = math::fnv1a64(os::path_utf8(extra), h);
    }
    h = math::hash_combine(h, weights_->active_lora_hash);
    model_hash_ = h;

    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs, false, true);
}

DeepSeekRuntime::~DeepSeekRuntime() noexcept {
    if (state_) state_->clear_graphs(stream_.get());
    if (stream_.get() != nullptr) cuda::drain_teardown(stream_.get());
}

std::size_t DeepSeekRuntime::kv_bytes_for(int ctx_tokens) const noexcept {
    if (ctx_tokens <= 0) return 0;
    return static_cast<std::size_t>(ctx_tokens) *
           static_cast<std::size_t>(schedule_.kv_bytes_per_token(kv_format_ == kv::Format::bf16));
}

bool DeepSeekRuntime::has_width(int m) const noexcept {
    return std::find(verify_widths_.begin(), verify_widths_.end(), m) != verify_widths_.end();
}

int DeepSeekRuntime::max_compress_ratio() const noexcept {
    int max_r = 1;
    for (int r : schedule_.compress_ratios) {
        if (r > max_r) max_r = r;
    }
    return max_r;
}

std::size_t DeepSeekRuntime::estimate_checkpoint_slot_bytes(bool bf16_kv) const noexcept {
    if (!weights_) return 0;
    const ModelConfig& mc = weights_->cfg;
    const auto mla_fmt = bf16_kv ? kernels::attn::mla::LatentKvFormat::fp16
                                 : kernels::attn::mla::LatentKvFormat::fp8_fp4;
    const std::size_t win_row_b = kernels::attn::mla::window_row_bytes(mla_fmt);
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
    return vram::sat_add(vram::sat_add(win_slot_b, comp_state_b), logits_b);
}

std::size_t DeepSeekRuntime::estimate_slot_state_bytes(bool bf16_kv) const noexcept {
    if (!weights_) return 0;
    const std::size_t ckpt_b = estimate_checkpoint_slot_bytes(bf16_kv);
    const std::size_t sampler_b = models::Sampler::per_slot_state_bytes(weights_->cfg.vocab_size);
    return vram::sat_add(ckpt_b, sampler_b);
}

draft::SharedWeights DeepSeekRuntime::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = weights_->cfg.vocab_size,
        .image_placeholder_token_id = k_image_token_id,
        .embed_on_host = false,
        .q8_workspace_dev = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
    };
}

std::unique_ptr<draft::Drafter> DeepSeekRuntime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (kind != draft::Kind::dspark && kind != draft::Kind::hybrid) return nullptr;
    const auto path = settings.weights_path.value_or(cfg_.model_path);
    auto dw = load_dspark_weights(path, weights_->cfg, settings, cfg_.facts, stream_.get());
    if (kind == draft::Kind::hybrid) {
        return make_hybrid_dspark(std::move(dw), shared_drafter_weights(), settings, cfg_.facts,
                                  cfg_.profile.precision.paths, max_ctx_tokens, stream_.get());
    }
    return std::make_unique<DeepSeekDSpark>(std::move(dw), shared_drafter_weights(), settings,
                                            cfg_.facts, cfg_.profile.precision.paths, stream_.get());
}

void DeepSeekRuntime::ensure_state() {
    if (state_ != nullptr) return;
    const int page_tokens = schedule_.page_tokens();
    const int chunk_tokens = resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    const int req_slots = std::clamp(max_slots_, 1, k_max_active_slots);
    const int max_step_rows = std::max(k_step_batch_tokens, req_slots);
    const int max_pages =
        reserved_kv_pages_ > 0 ? reserved_kv_pages_ : std::max(1, math::ceil_div(max_ctx_, page_tokens));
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
    reserve_state_engram_stages();
    mapped_kv_pages_ = state_->mapped_kv_pages;
}

BatchSpec DeepSeekRuntime::batch_spec() const noexcept {
    const int pt = schedule_.page_tokens();
    const int max_pages =
        state_ ? state_->max_kv_pages
               : std::max(1, reserved_kv_pages_ > 0 ? reserved_kv_pages_
                                                    : math::ceil_div(max_ctx_, pt));
    const int mapped = state_ ? state_->mapped_kv_pages : mapped_kv_pages_;
    const int slots =
        state_ ? state_->max_slots : (batch_pool_initialized_ ? max_slots_ : k_max_active_slots);
    const int ckpts = state_ ? state_->checkpoint_slots
                             : (batch_pool_initialized_ ? checkpoint_slots_ : k_max_checkpoint_slots);
    const bool bf16_kv = (kv_format_ == kv::Format::bf16);
    BatchSpec s{};
    s.branch_mode = BranchMode::checkpointed;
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
    s.max_neural_spec_slots = bound_drafter_ != nullptr ? 1 : 0;
    s.max_suffix_spec_slots = slots;
    s.max_spec_verify_rows = 0;
    return s;
}

void DeepSeekRuntime::init_batch_pool(const PoolConfig& cfg) {
    const int pt = schedule_.page_tokens();
    const ElasticCtxBounds bounds = resolve_elastic_ctx_bounds(cfg, pt);
    const int req_slots = std::clamp(cfg.max_slots > 0 ? cfg.max_slots : 1, 1, k_max_active_slots);
    const int req_ckpts = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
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
        state_.reset();
        ensure_state();
    }
    mapped_kv_pages_ = state_->mapped_kv_pages;
    const int sampler_rows = std::max(k_step_batch_tokens, max_slots_);
    if (!batch_sampler_.is_initialized() || batch_sampler_.max_slots() != max_slots_ ||
        batch_sampler_.max_rows() < sampler_rows) {
        batch_sampler_.init(weights_->cfg.vocab_size, max_slots_, sampler_rows, stream_.get());
    }
    state_->clear_graphs(stream_.get());
}

void DeepSeekRuntime::warm_batch_graphs(std::span<const int> slot_buckets,
                                        std::span<const int> verify_row_buckets,
                                        std::size_t vram_floor_bytes) {
    if (!cfg_.use_cuda_graphs || !batch_pool_initialized_) return;
    ensure_state();
    std::vector<int> valid_buckets;
    for (int bucket : slot_buckets) {
        if (bucket >= 1 && bucket <= state_->max_slots && bucket <= state_->mapped_kv_pages &&
            std::find(valid_buckets.begin(), valid_buckets.end(), bucket) == valid_buckets.end()) {
            valid_buckets.push_back(bucket);
        }
    }
    const bool decode1 =
        std::find(valid_buckets.begin(), valid_buckets.end(), 1) != valid_buckets.end();
    if (valid_buckets.empty() && verify_row_buckets.empty()) return;
    kernels::blas::prewarm(device_index_, stream_.get());
    if (!weights_->supports_in_graph_experts) {
        if (decode1) prepare_batch(*this, {.slots = 1, .rows = 1, .allow_graph = false});
        return;
    }

    try {
        state_->graphs.prepare(vram_floor_bytes, [&] {
            for (int bucket : valid_buckets) {
                prepare_batch(*this, {.slots = bucket, .rows = bucket});
            }
            const int max_r = max_compress_ratio();
            for (int width : verify_widths_) {
                const bool requested =
                    std::ranges::find(verify_row_buckets, width) != verify_row_buckets.end();
                if (width == 1 ? !decode1 : !requested && !bound_drafter_) continue;

                const int pos_start = (width == 1) ? 1 : 0;
                for (int pos = pos_start; pos < max_r; ++pos) {
                    prepare_solo(*this, pos + width, [&](std::span<const int32_t> tokens) {
                        if (pos > 0) {
                            set_inputs(tokens.first(static_cast<std::size_t>(pos)), 0);
                            (void)run_step_eager(pos);
                            cuda::sync_setup(stream_.get());
                        }
                        set_inputs(tokens.subspan(static_cast<std::size_t>(pos)), pos);
                        (void)run_step_impl(width, true, width > 1);
                    });
                }
            }
        });
    } catch (...) {
        state_->engram_worker.cancel_noexcept();
        if (state_->engram_copy_stream) cuda::drain_teardown(state_->engram_copy_stream.get());
        throw;
    }
}

int DeepSeekRuntime::grow_kv_pages(int target_pages, int min_target_pages) {
    ensure_state();
    const int mapped = state_->grow_kv_pages(
        target_pages, min_target_pages, cfg_.vram_floor_bytes, cfg_.required_vram_floor(),
        cfg_.facts.is_wddm, bound_drafter_, stream_.get(),
        [this] {
            if (state_) state_->clear_graphs(stream_.get());
        });
    mapped_kv_pages_ = mapped;
    return mapped;
}

int DeepSeekRuntime::shrink_kv_pages(int target_pages, bool release_to_driver) {
    if (!state_) return mapped_kv_pages_;
    const int mapped = state_->shrink_kv_pages(
        target_pages, release_to_driver, cfg_.vram_floor_bytes, cfg_.required_vram_floor(),
        cfg_.facts.is_wddm, bound_drafter_, stream_.get(),
        [this] {
            if (state_) state_->clear_graphs(stream_.get());
        });
    mapped_kv_pages_ = mapped;
    return mapped;
}

void DeepSeekRuntime::reset_state() {
    if (state_) state_->reset(stream_.get());
    pending_tokens_.clear();
    pending_pos_ = 0;
}

void DeepSeekRuntime::reset_slot(int32_t slot_id) {
    if (!state_) {
        if (slot_id == 0) {
            pending_tokens_.clear();
            pending_pos_ = 0;
            if (batch_sampler_.is_initialized()) batch_sampler_.reset_slot(0, stream_.get());
        }
        return;
    }
    if (slot_id < 0 || slot_id >= state_->max_slots) return;
    state_->reset_slot(slot_id, stream_.get());
    if (slot_id == 0) {
        pending_tokens_.clear();
        pending_pos_ = 0;
    }
    if (batch_sampler_.is_initialized()) batch_sampler_.reset_slot(slot_id, stream_.get());
}

void DeepSeekRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    ensure_state();
    if (!page_ids.empty()) {
        const int need = max_page_id_in(page_ids) + 1;
        if (need > state_->mapped_kv_pages) {
            (void)grow_kv_pages(need, need);
        }
    }
    state_->set_slot_pages(slot_id, page_ids, stream_.get());
}

void DeepSeekRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                         std::span<const int32_t> history_tokens) {
    if (!batch_sampler_.is_initialized() || slot_id < 0 || slot_id >= batch_sampler_.max_slots()) {
        return;
    }
    batch_sampler_.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void DeepSeekRuntime::copy_slot(SlotRef dst, SlotRef src) {
    ensure_state();
    state_->copy_slot(dst, src, stream_.get());
    if (dst.kind == SlotKind::active && src.kind == SlotKind::active &&
        batch_sampler_.is_initialized()) {
        batch_sampler_.copy_slot(dst.id, src.id, stream_.get());
    }
}

void DeepSeekRuntime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                    std::span<const int32_t> src_pages) {
    ensure_state();
    const int need = std::max(max_page_id_in(dst_pages), max_page_id_in(src_pages)) + 1;
    if (need > state_->mapped_kv_pages) {
        (void)grow_kv_pages(need, need);
    }
    state_->copy_kv_pages(dst_pages, src_pages, stream_.get());
}

void DeepSeekRuntime::invalidate_kv_pages(std::span<const int32_t> page_ids) {
    if (state_ && state_->kv_resident_active()) {
        state_->kv_resident->invalidate_pages(page_ids, stream_.get());
    }
}

std::size_t DeepSeekRuntime::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return (state_ && state_->kv_resident_active()) ? state_->kv_resident->host_pages_bytes(page_ids)
                                                    : 0u;
}

void DeepSeekRuntime::pack_host_kv_pages(std::span<const int32_t> page_ids,
                                         std::size_t offset_bytes, std::size_t len_bytes,
                                         std::byte* dst) const {
    if (state_ && state_->kv_resident_active()) {
        state_->kv_resident->pack_host_pages(page_ids, offset_bytes, len_bytes, dst);
    }
}

void DeepSeekRuntime::unpack_host_kv_pages(std::span<const int32_t> page_ids,
                                           std::size_t offset_bytes, std::size_t len_bytes,
                                           const std::byte* src) {
    if (state_ && state_->kv_resident_active()) {
        state_->kv_resident->unpack_host_pages(page_ids, offset_bytes, len_bytes, src,
                                               stream_.get());
    }
}

KvResidentRuntimeStats DeepSeekRuntime::kv_resident_stats() const noexcept {
    if (!state_ || !state_->kv_resident_active()) return {};
    const model::KvResidentStats st = state_->kv_resident->cached_stats();
    return KvResidentRuntimeStats{
        .is_active = st.is_active,
        .resident_pages = st.resident_pages,
        .hits = st.hits,
        .misses = st.misses,
        .hit_pct = st.hit_pct,
    };
}

void DeepSeekRuntime::prepare_page_transfer(Stream stream,
                                            std::optional<SlotRef> /*state_slot*/) {
    if (state_ && state_->kv_resident_active()) {
        state_->kv_resident->drain_d2h_host();
        cuda::sync_download(stream != nullptr ? stream : stream_.get());
    }
}

bool DeepSeekRuntime::describe_page_segments(std::span<const int32_t> page_ids,
                                             std::optional<SlotRef> state_slot,
                                             cuda::PackPlan& plan) const {
    if (!state_) return false;
    return state_->describe_page_segments(page_ids, state_slot, plan);
}

void DeepSeekRuntime::finalize_page_unpack(Stream /*stream*/,
                                           std::optional<SlotRef> /*state_slot*/) {}

std::vector<int32_t> DeepSeekRuntime::pack_slot_metadata(SlotRef state_slot) const {
    if (!state_) return {};
    return state_->pack_slot_metadata(state_slot);
}

void DeepSeekRuntime::unpack_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) {
    ensure_state();
    state_->unpack_slot_metadata(state_slot, metadata, stream_.get());
}

SlotSampleResult DeepSeekRuntime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                     const uint32_t* bitmask_host,
                                                     int bitmask_stride_words) {
    ensure_state();
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots && batch_sampler_.is_initialized(),
                 "deepseek::sample_slot_logits: invalid slot");
    const float* logits_ptr = static_cast<const float*>(state_->logits_dev.data()) +
                              static_cast<std::size_t>(slot_id) *
                                  static_cast<std::size_t>(weights_->cfg.vocab_size);
    return batch_sampler_.sample_single_logits(slot_id, logits_ptr, weights_->cfg.vocab_size,
                                               sampling, bitmask_host, bitmask_stride_words,
                                               stream_.get());
}

SlotSampleResult DeepSeekRuntime::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                                    int64_t logits_stride_elems, int row_idx,
                                                    const SlotSampling& sampling,
                                                    const uint32_t* bitmask_host,
                                                    int bitmask_stride_words) {
    ensure_state();
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots && batch_sampler_.is_initialized() &&
                     logits_dev != nullptr && row_idx >= 0,
                 "deepseek::sample_logits_row: invalid arguments");
    return batch_sampler_.sample_single_logits(
        slot_id, logits_dev + static_cast<int64_t>(row_idx) * logits_stride_elems,
        logits_stride_elems, sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

BatchResult DeepSeekRuntime::step_batch(const BatchRequest& req) {
    ensure_state();
    if (req.active_slots <= 0) return BatchResult{};
    SEPPIA_CHECK(batch_sampler_.is_initialized() && !req.slots.empty(),
                 "deepseek::step_batch: invalid request");
    SEPPIA_CHECK(!req.is_spec_verify(),
                 "deepseek::step_batch: multi-slot spec verify is not supported");
    const int bucket = std::max(1, req.bucket_slots);
    SEPPIA_CHECK(bucket <= state_->max_slots && bucket <= state_->max_batch,
                 "deepseek::step_batch: bucket_slots exceeds pool capacity");
    SEPPIA_CHECK(req.active_slots <= bucket && static_cast<int>(req.slots.size()) <= bucket,
                 "deepseek::step_batch: active slots exceed bucket_slots");

    for (const SlotInput& si : req.slots) {
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0) {
            if (si.new_page_id + 1 > state_->mapped_kv_pages) {
                (void)grow_kv_pages(si.new_page_id + 1, si.new_page_id + 1);
            }
            state_->set_slot_page(si.slot_id, si.new_logical_page, si.new_page_id, stream_.get());
        }
    }

    if (bucket == 1 && req.active_slots == 1 && !req.slots.empty() && req.slots[0].slot_id == 0 &&
        req.slots[0].draft_tokens == 0) {
        batch_sampler_.stage_request(req, stream_.get());
        const SlotInput& s0 = req.slots[0];
        const int32_t tok = s0.token_id;
        set_inputs(std::span<const int32_t>(&tok, 1), s0.seq_tokens);
        const float* logits = req.allow_graph ? run_step(1) : run_step_eager(1);
        auto* mut_logits = const_cast<float*>(logits);
        const SamplerGraphKey sk = batch_sampler_.select_graph_key(req, false, false);
        batch_sampler_.emit_apply_and_sample(mut_logits, weights_->cfg.vocab_size, req,
                                             stream_.get(), sk.has_modifiers);
        return batch_sampler_.download_and_commit(req, stream_.get(), logits,
                                                  weights_->cfg.vocab_size);
    }

    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    batch_sampler_.stage_request(req, stream_.get());

    const auto bu = static_cast<std::size_t>(bucket);
    h_step_tokens_.assign(bu, k_pad_token_id);
    h_step_image_mask_.assign(bu, 0u);
    h_step_pos_.assign(bu, 0);
    h_step_pos64_.assign(bu, 0);
    h_step_batch_slot_ids_.assign(bu, -1);
    h_step_slots_.assign(bu, kernels::SlotInput{});

    for (int i = 0; i < bucket; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        if (iu < req.slots.size() && req.slots[iu].slot_id >= 0) {
            const SlotInput& si = req.slots[iu];
            SEPPIA_CHECK(si.slot_id < state_->max_slots,
                         "deepseek::step_batch: slot_id out of range");
            SEPPIA_CHECK(si.draft_tokens == 0,
                         "deepseek::step_batch: draft_tokens not supported in multi-slot decode");
            const int needed = si.seq_tokens + 1;
            const int needed_pages = math::ceil_div(needed, state_->page_tokens);
            if (static_cast<int>(
                    state_->host_slot_pages[static_cast<std::size_t>(si.slot_id)].size()) <
                needed_pages) {
                if (needed_pages > state_->mapped_kv_pages) {
                    (void)grow_kv_pages(needed_pages, needed_pages);
                }
                state_->ensure_default_pages(si.slot_id, needed, stream_.get());
            }
            const int32_t tok = si.token_id;
            if (tok < 0 || tok == k_image_token_id) {
                h_step_image_mask_[iu] = 1u;
                h_step_tokens_[iu] = k_pad_token_id;
            } else {
                h_step_tokens_[iu] = tok;
            }
            h_step_pos_[iu] = si.seq_tokens;
            h_step_pos64_[iu] = static_cast<int64_t>(si.seq_tokens);
            h_step_batch_slot_ids_[iu] = si.slot_id;
            h_step_slots_[iu] = si;
        } else {
            h_step_slots_[iu] = kernels::SlotInput{
                .slot_id = -1,
                .token_id = k_pad_token_id,
                .seq_tokens = 0,
                .draft_tokens = 0,
                .offset_rows = i,
            };
        }
    }

    Stream s = stream_.get();
    CUDA_CHECK(cudaMemcpyAsync(state_->tok_dev.data(), h_step_tokens_.data(),
                               bu * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->image_mask_dev.data(), h_step_image_mask_.data(), bu,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), h_step_pos_.data(), bu * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->pos_i64_dev.data(), h_step_pos64_.data(),
                               bu * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->batch_slot_ids_dev.data(), h_step_batch_slot_ids_.data(),
                               bu * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->step_slots_dev.data(), h_step_slots_.data(),
                               bu * sizeof(kernels::SlotInput), cudaMemcpyHostToDevice, s));

    const auto slot_count = static_cast<std::size_t>(state_->max_slots);
    h_comp_len_stage_.resize(state_->kv_sources.size() * slot_count);
    for (std::size_t k = 0; k < state_->kv_sources.size(); ++k) {
        auto& src = state_->kv_sources[k];
        int32_t* const stage_ptr = h_comp_len_stage_.data() + k * slot_count;
        for (std::size_t si = 0; si < slot_count; ++si) {
            stage_ptr[si] = static_cast<int32_t>(src.compress_lens[si]);
        }
        CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), stage_ptr,
                                   slot_count * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    }

    struct LoadedEngram {
        int stage_idx = 0;
        int layer_id = 0;
    };
    std::vector<LoadedEngram> active_engrams;
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size()) {
            const auto& lw = weights_->layers[static_cast<std::size_t>(lid)];
            if (lw.has_engram && lw.engram_host.loaded()) {
                active_engrams.push_back(LoadedEngram{static_cast<int>(i), lid});
            }
        }
    }

    const bool use_preuploaded_engram = !active_engrams.empty();
    if (use_preuploaded_engram) {
        std::vector<uint64_t> row_ids(static_cast<std::size_t>(k_engram_total_heads), 0u);
        for (const auto& eng : active_engrams) {
            const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
            const std::size_t rb = lw.engram_host.row_bytes();
            const std::size_t total_rows = bu * static_cast<std::size_t>(k_engram_total_heads);
            const std::size_t stage_bytes = total_rows * rb;
            auto& stage = state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)];
            SEPPIA_CHECK(stage.capacity_bytes() >= stage_bytes,
                         "deepseek::step_batch: unbound Engram staging");
            stage.wait_host_ready();
            auto* hdst = static_cast<std::byte*>(stage.host_data());
            std::memset(hdst, 0, stage_bytes);
            for (std::size_t iu = 0; iu < req.slots.size() && iu < bu; ++iu) {
                const SlotInput& si = req.slots[iu];
                if (si.slot_id < 0) continue;
                const std::array<int32_t, 1> tok_one{si.token_id};
                hash_engram_tokens(lw.engram_host.params(), tok_one,
                                   state_->slot_recent_tokens[static_cast<std::size_t>(si.slot_id)],
                                   row_ids);
                lw.engram_host.host_table().gather_rows_u64(
                    row_ids,
                    hdst + iu * static_cast<std::size_t>(k_engram_total_heads) * rb);
            }
            stage.upload_async(stage_bytes, s);
        }
    }

    const bool can_graph = req.allow_graph && cfg_.use_cuda_graphs &&
                           weights_->supports_in_graph_experts && !use_preuploaded_engram;
    auto launch = [&]() {
        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), s);
        ForwardArgs fargs{};
        fargs.tokens = bucket;
        fargs.pos_base = 0;
        fargs.slot_id = 0;
        fargs.batch_bucket_slots = bucket;
        fargs.use_preuploaded_engram = use_preuploaded_engram;
        fargs.use_paged_block_table = true;
        fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
        fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
        fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
        fargs.batch_slot_ids_dev = static_cast<const int32_t*>(state_->batch_slot_ids_dev.data());
        fargs.step_slots_dev = static_cast<const kernels::SlotInput*>(state_->step_slots_dev.data());
        fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
        fargs.record_taps = false;
        fargs.compute_logits = true;
        fargs.allow_prompt_skip = false;
        fargs.update_cache = true;
        fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths,
                    fargs);
    };

    if (can_graph) {
        const GraphKey key = make_graph_key(bucket, false, false, -1, bucket, true, true);
        model::replay_or_emit(state_->graphs, key, s, perf::state().decode_graph,
                              "decode_graph_fallback",
                              "deepseek: batch step graph capture failed", launch);
    } else {
        launch();
    }

    for (const SlotInput& si : req.slots) {
        if (si.slot_id < 0) continue;
        const auto su = static_cast<std::size_t>(si.slot_id);
        for (auto& src : state_->kv_sources) {
            const int r = std::max(1, src.ratio);
            const int delta = (si.seq_tokens + 1) / r - si.seq_tokens / r;
            src.compress_lens[su] += delta;
        }
        state_->slot_pos[su] = si.seq_tokens + 1;
        auto& recent = state_->slot_recent_tokens[su];
        recent.push_back(si.token_id);
        if (recent.size() > 8u) recent.erase(recent.begin());
    }

    auto* logits = static_cast<float*>(state_->logits_dev.data());
    const SamplerGraphKey sk = batch_sampler_.select_graph_key(req, false, false);
    batch_sampler_.emit_apply_and_sample(logits, weights_->cfg.vocab_size, req, s,
                                         sk.has_modifiers);
    return batch_sampler_.download_and_commit(req, s, logits, weights_->cfg.vocab_size);
}

void DeepSeekRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_state();
    pending_tokens_.assign(tokens.begin(), tokens.end());
    pending_pos_ = position;
    const int n_tok = static_cast<int>(tokens.size());
    const int needed = position + std::max(1, n_tok);
    const int needed_pages = math::ceil_div(needed, state_->page_tokens);
    if (static_cast<int>(state_->host_slot_pages[0].size()) < needed_pages) {
        if (needed_pages > state_->mapped_kv_pages) {
            (void)grow_kv_pages(needed_pages, needed_pages);
        }
        state_->ensure_default_pages(0, needed, stream_.get());
    }

    Stream s = stream_.get();
    if (!tokens.empty()) {
        const std::size_t nt = tokens.size();
        h_step_image_mask_.assign(nt, 0u);
        h_step_pos_.resize(nt);
        h_step_pos64_.resize(nt);
        for (std::size_t i = 0; i < nt; ++i) {
            if (tokens[i] < 0 || tokens[i] == k_image_token_id) h_step_image_mask_[i] = 1u;
            h_step_pos_[i] = position + static_cast<int32_t>(i);
            h_step_pos64_[i] = static_cast<int64_t>(position) + static_cast<int64_t>(i);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->tok_dev.data(), pending_tokens_.data(),
                                   nt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->image_mask_dev.data(), h_step_image_mask_.data(), nt,
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), h_step_pos_.data(),
                                   nt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_i64_dev.data(), h_step_pos64_.data(),
                                   nt * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    } else {
        h_step_pos_.assign(1u, position);
        h_step_pos64_.assign(1u, static_cast<int64_t>(position));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), h_step_pos_.data(), sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_i64_dev.data(), h_step_pos64_.data(),
                                   sizeof(int64_t), cudaMemcpyHostToDevice, s));
    }

    h_step_slots_.assign(1u, kernels::SlotInput{
                                 .slot_id = 0,
                                 .token_id = tokens.empty() ? k_pad_token_id : tokens[0],
                                 .seq_tokens = position,
                                 .draft_tokens = std::max(0, n_tok - 1),
                                 .offset_rows = 0,
                             });
    CUDA_CHECK(cudaMemcpyAsync(state_->step_slots_dev.data(), h_step_slots_.data(),
                               sizeof(kernels::SlotInput), cudaMemcpyHostToDevice, s));

    const std::size_t n_src = state_->kv_sources.size();
    h_comp_len_stage_.resize(n_src);
    h_post_comp_len_stage_.resize(n_src);
    const std::size_t comp_pos_count =
        static_cast<std::size_t>(std::min(8, state_->max_batch));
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

void DeepSeekRuntime::reserve_state_engram_stages() {
    if (!state_ || !weights_) return;
    std::vector<std::size_t> rbytes(schedule_.engram_layer_ids.size(), 0u);
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size() &&
            weights_->layers[static_cast<std::size_t>(lid)].engram_host.loaded()) {
            rbytes[i] = weights_->layers[static_cast<std::size_t>(lid)].engram_host.row_bytes();
        }
    }
    state_->reserve_engram_stages(rbytes);
}

GraphKey DeepSeekRuntime::make_graph_key(int m, bool record_taps, bool record_verify_history,
                                         int island, int batch_bucket_slots, bool is_paged,
                                         bool is_multi_slot) const noexcept {
    const int idx_topk =
        weights_->cfg.indexer_budget > 0 ? weights_->cfg.indexer_budget : k_indexer_topk;
    const int l2_thresh =
        (weights_->cfg.candidate_topk_blocks > 0 ? weights_->cfg.candidate_topk_blocks
                                                 : k_candidate_topk_blocks) *
        (weights_->cfg.candidate_block_size > 0 ? weights_->cfg.candidate_block_size
                                                : k_candidate_block_size);
    uint32_t source_mode_mask = 0u;
    int pos_mode = 0;
    if (!is_multi_slot && batch_bucket_slots <= 1) {
        const int max_r = max_compress_ratio();
        pos_mode = pending_pos_ % max_r;
        for (std::size_t si = 0; si < state_->kv_sources.size() && si < 16u; ++si) {
            const auto& kv = state_->kv_sources[si];
            const int r = std::max(1, kv.ratio);
            const int delta = (pending_pos_ + m) / r - pending_pos_ / r;
            const int post_comp = kv.compress_lens[0] + delta;
            const uint32_t mode =
                (post_comp > l2_thresh) ? 2u : ((post_comp > idx_topk) ? 1u : 0u);
            source_mode_mask |= (mode << (static_cast<unsigned>(si) * 2u));
        }
    }
    return GraphKey{
        .width = m,
        .pos_mode = pos_mode,
        .kv_format = static_cast<int>(state_->kv_fmt),
        .head_mode = 0,
        .pruned_top_k = 0,
        .source_mode_mask = source_mode_mask,
        .record_taps = record_taps,
        .record_verify_history = record_verify_history,
        .spec_mode = (!is_multi_slot && batch_bucket_slots <= 1 && m > 1) ? 1 : 0,
        .active_lora_hash = weights_->active_lora_hash,
        .edit_plan_hash = edit_plan_.hash,
        .max_active_experts = 0,
        .has_images = false,
        .is_paged = is_paged,
        .kv_resident_active = state_ != nullptr && state_->kv_resident_active(),
        .is_multi_slot = is_multi_slot,
        .batch_bucket_slots = batch_bucket_slots,
        .device_index = device_index_,
        .island = island,
    };
}

const float* DeepSeekRuntime::run_step_impl(int m, bool allow_graph, bool record_verify_history) {
    ensure_state();
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    SEPPIA_CHECK(m > 0 && m <= state_->max_batch,
                 "deepseek::DeepSeekRuntime::run_step: m out of range");
    const bool record_taps = bound_drafter_ != nullptr && bound_drafter_->has_taps();

    struct LoadedEngram {
        int stage_idx = 0;
        int layer_id = 0;
    };
    std::vector<LoadedEngram> active_engrams;
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size()) {
            const auto& lw = weights_->layers[static_cast<std::size_t>(lid)];
            if (lw.has_engram && lw.engram_host.loaded()) {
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
        perf::state().decode_graph.hit(false, "tier3_nvme_experts", false);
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
        state_->slot_pos[0] = pending_pos_ + m;
        auto& recent = state_->slot_recent_tokens[0];
        for (int32_t tok : pending_tokens_) {
            recent.push_back(tok);
            if (recent.size() > 8u) {
                recent.erase(recent.begin());
            }
        }
    };

    auto run_graph = [&](const GraphKey& key, const char* fallback_msg, auto&& launch) {
        auto& metric = (m > 1) ? perf::state().spec_graph : perf::state().decode_graph;
        model::replay_or_emit(state_->graphs, key, stream_.get(), metric, "decode_graph_fallback",
                              fallback_msg, launch);
    };

    if (can_graph && active_engrams.empty()) {
        const GraphKey key = make_graph_key(m, record_taps, record_verify_history, -1, 1, true);
        auto launch = [&]() {
            nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                      stream_.get());
            ForwardArgs fargs{};
            fargs.tokens = m;
            fargs.pos_base = pending_pos_;
            fargs.slot_id = 0;
            fargs.batch_bucket_slots = 1;
            fargs.use_paged_block_table = true;
            fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
            fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
            fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
            fargs.step_slots_dev =
                static_cast<const kernels::SlotInput*>(state_->step_slots_dev.data());
            fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
            fargs.record_taps = record_taps;
            fargs.record_verify_history = record_verify_history;
            fargs.compute_logits = true;
            fargs.allow_prompt_skip = false;
            fargs.update_cache = true;
            fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
            fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
            run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths,
                        fargs);
        };
        run_graph(key, "deepseek: step graph capture failed", launch);
        advance_state_after_graph();
        return static_cast<const float*>(state_->logits_dev.data());
    } else if (can_graph && !active_engrams.empty() && islands_clean()) {
        for (std::size_t i = 0; i < active_engrams.size(); ++i) {
            const auto& eng = active_engrams[i];
            const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
            const std::size_t total_rows =
                static_cast<std::size_t>(m) * static_cast<std::size_t>(k_engram_total_heads);
            const std::size_t stage_bytes = total_rows * lw.engram_host.row_bytes();
            auto& stage = state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)];
            SEPPIA_CHECK(stage.capacity_bytes() >= stage_bytes,
                         "deepseek::run_step: unbound Engram staging");
            stage.wait_host_ready();
            HostTablePrefetchJob job{};
            job.slot = static_cast<int>(i);
            job.table = &lw.engram_host.host_table();
            job.row_ids_u64.resize(total_rows);
            hash_engram_tokens(lw.engram_host.params(), pending_tokens_,
                               state_->slot_recent_tokens[0], job.row_ids_u64);
            job.host_dst = stage.host_data();
            state_->engram_worker.submit(std::move(job));
        }

        auto run_island = [&](int island_id, int l0, int l1, bool do_embed, bool do_head,
                              bool use_preuploaded) {
            const GraphKey key =
                make_graph_key(m, record_taps, record_verify_history, island_id, 1, true);
            auto launch = [&]() {
                nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
                ForwardArgs fargs{};
                fargs.tokens = m;
                fargs.pos_base = pending_pos_;
                fargs.slot_id = 0;
                fargs.batch_bucket_slots = 1;
                fargs.start_layer = l0;
                fargs.end_layer = l1;
                fargs.do_embed = do_embed;
                fargs.do_head = do_head;
                fargs.use_preuploaded_engram = use_preuploaded;
                fargs.record_verify_history = record_verify_history;
                fargs.use_paged_block_table = true;
                fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
                fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
                fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
                fargs.step_slots_dev =
                    static_cast<const kernels::SlotInput*>(state_->step_slots_dev.data());
                fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
                fargs.carry_x_dev = static_cast<__nv_bfloat16*>(state_->carry_x_dev.data());
                fargs.carry_pre_dev = static_cast<float*>(state_->carry_pre_dev.data());
                fargs.record_taps = record_taps;
                fargs.compute_logits = do_head;
                fargs.allow_prompt_skip = false;
                fargs.update_cache = true;
                fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
                fargs.logits_out_dev =
                    do_head ? static_cast<float*>(state_->logits_dev.data()) : nullptr;
                run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts,
                            cfg_.profile.precision.paths, fargs);
            };
            run_graph(key, "deepseek: island graph capture failed", launch);
        };

        run_island(0, 0, active_engrams[0].layer_id, true, false, false);
        for (std::size_t i = 0; i < active_engrams.size(); ++i) {
            const auto& eng = active_engrams[i];
            const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
            const std::size_t upload_bytes = static_cast<std::size_t>(m) *
                                             static_cast<std::size_t>(k_engram_total_heads) *
                                             lw.engram_host.row_bytes();
            state_->engram_worker.wait_slot(static_cast<int>(i));
            if (state_->engram_consumed_armed[i]) {
                state_->engram_consumed_ev[i].wait(state_->engram_copy_stream.get());
            }
            state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)].upload_async(
                upload_bytes, state_->engram_copy_stream.get());
            state_->engram_ready_ev[i].record(state_->engram_copy_stream.get());
            CUDA_CHECK(cudaStreamWaitEvent(stream_.get(), state_->engram_ready_ev[i].get(), 0));
            const int l_end = (i + 1u < active_engrams.size()) ? active_engrams[i + 1u].layer_id
                                                               : weights_->cfg.num_layers;
            const bool is_last = (i + 1u == active_engrams.size());
            run_island(static_cast<int>(i + 1u), eng.layer_id, l_end, false, is_last, true);
            state_->engram_consumed_ev[i].record(stream_.get());
            state_->engram_consumed_armed[i] = true;
        }

        advance_state_after_graph();
        return static_cast<const float*>(state_->logits_dev.data());
    }

    nn::Ctx c =
        nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
    ForwardArgs fargs{};
    fargs.tokens = m;
    fargs.pos_base = pending_pos_;
    fargs.slot_id = 0;
    fargs.batch_bucket_slots = 1;
    fargs.use_paged_block_table = true;
    fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
    fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
    fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
    fargs.step_slots_dev = static_cast<const kernels::SlotInput*>(state_->step_slots_dev.data());
    fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
    fargs.host_tokens = pending_tokens_;
    fargs.prev_tokens = state_->slot_recent_tokens[0];
    fargs.record_taps = record_taps;
    fargs.record_verify_history = record_verify_history;
    fargs.compute_logits = true;
    fargs.allow_prompt_skip = false;
    fargs.update_cache = true;
    fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
    fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
    run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);

    state_->slot_pos[0] = pending_pos_ + m;
    auto& recent = state_->slot_recent_tokens[0];
    for (int32_t tok : pending_tokens_) {
        recent.push_back(tok);
        if (recent.size() > 8u) recent.erase(recent.begin());
    }
    return static_cast<const float*>(state_->logits_dev.data());
}

const float* DeepSeekRuntime::run_step(int m) { return run_step_impl(m, true); }

const float* DeepSeekRuntime::run_step_eager(int m) { return run_step_impl(m, false); }

void DeepSeekRuntime::run_greedy_step1() {
    const float* logits = run_step(1);
    nn::Sampler sampler{};
    nn::Ctx c =
        nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
    kernels::head::Workspace hws{sampler_ws_dev_.data(), sampler_ws_dev_.bytes(),
                                 static_cast<uint32_t*>(sampler_cnt_dev_.data()),
                                 sampler_cnt_dev_.bytes()};
    sampler.argmax(c, nn::Tensor<const float>{logits, 1, weights_->cfg.vocab_size},
                   static_cast<int32_t*>(state_->argmax_dev.data()), weights_->cfg.vocab_size, hws);
}

const float* DeepSeekRuntime::decode_logits(int32_t token, int position) {
    set_inputs(std::span<const int32_t>(&token, 1), position);
    return run_step(1);
}

PrefillResult DeepSeekRuntime::prefill_layer_major(
    const PrefillRequest& req, const std::vector<EncodedImageSlice>& img_embs) {
    PrefillResult res{};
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

    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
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
    const std::size_t raw_budget =
        free_vram > (128u << 20) ? (free_vram - (128u << 20)) / 2u : 0u;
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
        struct SbDrainGuard {
            Stream s = nullptr;
            ~SbDrainGuard() noexcept {
                if (s != nullptr) cuda::drain_teardown(s);
            }
        } sb_drain{stream_.get()};

        h_prefill_mask_.assign(static_cast<std::size_t>(sb_n), 0u);
        h_prefill_safe_toks_.assign(static_cast<std::size_t>(sb_n), 0);
        for (int i = 0; i < sb_n; ++i) {
            const int32_t t = req.tokens[static_cast<std::size_t>(sb_off + i)];
            if (t < 0 || t == k_image_token_id) {
                h_prefill_mask_[static_cast<std::size_t>(i)] = 1u;
                h_prefill_safe_toks_[static_cast<std::size_t>(i)] = k_pad_token_id;
            } else {
                h_prefill_safe_toks_[static_cast<std::size_t>(i)] = t;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(sb_mask_dev.data(), h_prefill_mask_.data(),
                                   static_cast<std::size_t>(sb_n), cudaMemcpyHostToDevice,
                                   stream_.get()));

        for (int off = 0; off < sb_n; off += chunk_tokens) {
            const int n = std::min(chunk_tokens, sb_n - off);
            CUDA_CHECK(cudaMemcpyAsync(chunk_toks.data(), h_prefill_safe_toks_.data() + off,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            nn::Ctx c_emb = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
            nn::Embedding emb_op{.table = weights_->embed};
            emb_op.forward(c_emb, static_cast<const int32_t*>(chunk_toks.data()), n,
                           nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(chunk_emb.data()),
                                                     n, hidden});
            if (!img_embs.empty()) {
                const int chunk_beg = req.start_pos + sb_off + off;
                const int chunk_end = chunk_beg + n;
                for (const EncodedImageSlice& sl : img_embs) {
                    const int lo = std::max(chunk_beg, sl.begin_pos);
                    const int hi = std::min(chunk_end, sl.end_pos);
                    if (lo >= hi) continue;
                    const int count = hi - lo;
                    const auto* src = static_cast<const __nv_bfloat16*>(sl.emb.data()) +
                                      static_cast<std::size_t>(lo - sl.begin_pos) * hidden;
                    auto* dst = static_cast<__nv_bfloat16*>(chunk_emb.data()) +
                                static_cast<std::size_t>(lo - chunk_beg) * hidden;
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst, src, static_cast<std::size_t>(count) * hidden * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, stream_.get()));
                }
            }
            auto* dst_x = static_cast<__nv_bfloat16*>(carry_x.data()) +
                          static_cast<std::size_t>(off) * hc_count * hidden;
            auto* dst_p =
                static_cast<float*>(carry_pre.data()) + static_cast<std::size_t>(off) * hc_count;
            ek::repeat_streams_bf16(chunk_emb.data(), dst_x, n, hidden, hc_count, stream_.get());
            ek::init_pre_mix_f32(dst_p, n, hc_count, stream_.get());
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
                                               state_->scratch.capacity_bytes(), stream_.get());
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
                                          stream_.get());
                ForwardArgs fargs{};
                fargs.tokens = n;
                fargs.pos_base = req.start_pos + global_off;
                fargs.slot_id = slot_id;
                fargs.start_layer = l;
                fargs.end_layer = l + 1;
                fargs.do_embed = false;
                fargs.do_head = false;
                fargs.skip_ffn = skip_ffn;
                fargs.is_prefill = true;
                fargs.use_paged_block_table = true;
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
                fargs.record_taps = false;
                fargs.compute_logits = false;
                fargs.allow_prompt_skip = false;
                fargs.update_cache = true;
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
                                       stream_.get());
            auto sub_in = ch.alloc<__nv_bfloat16>(1, hidden);
            auto norm_in = ch.alloc<__nv_bfloat16>(1, hidden);
            const auto* last_x = static_cast<const __nv_bfloat16*>(carry_x.data()) +
                                 static_cast<std::size_t>(sb_n - 1) * hc_count * hidden;
            const auto* last_p = static_cast<const float*>(carry_pre.data()) +
                                 static_cast<std::size_t>(sb_n - 1) * hc_count;
            kernels::norm::mhc::pre_collapse(last_x, last_p, 1, hidden, hc_count, sub_in.data,
                                             stream_.get());
            kernels::norm::rms_norm(sub_in.data, weights_->final_norm, 1, hidden, cfg.rms_norm_eps,
                                    norm_in.data, stream_.get());
            nn::LmHead head{.w = weights_->lm_head,
                            .facts = &cfg_.facts,
                            .paths = &cfg_.profile.precision.paths};
            nn::Tensor<float> logits_t{slot_logits_dev, 1, cfg.vocab_size};
            head.forward(ch, norm_in, logits_t);
        }

        res.processed_tokens = sb_off + sb_n;
    }

    auto& recent = state_->slot_recent_tokens[su];
    const int keep_from = std::max(0, total - 8);
    if (total >= 8) recent.clear();
    for (int i = keep_from; i < total; ++i) {
        recent.push_back(req.tokens[static_cast<std::size_t>(i)]);
        if (recent.size() > 8u) {
            recent.erase(recent.begin());
        }
    }
    state_->slot_pos[su] = req.start_pos + total;
    res.last_logits_dev = req.wants_logits ? slot_logits_dev : nullptr;
    return res;
}

std::size_t DeepSeekRuntime::vision_encode_scratch_bytes(
    std::span<const PromptImage> images) const {
    return measure_vision_request(images, vision_.get());
}

PrefillResult DeepSeekRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    ensure_state();
    PrefillResult res{};
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return res;
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "deepseek::prefill: slot_id out of range");
    const auto su = static_cast<std::size_t>(slot_id);
    if (req.start_pos == 0) state_->reset_slot(slot_id, stream_.get());

    const int full_end = req.start_pos + total;
    const int needed_pages = math::ceil_div(full_end, state_->page_tokens);
    if (!req.page_ids.empty()) {
        const int need_map = max_page_id_in(req.page_ids) + 1;
        if (need_map > state_->mapped_kv_pages) {
            (void)grow_kv_pages(need_map, need_map);
        }
        state_->set_slot_pages(slot_id, req.page_ids, stream_.get());
    } else {
        if (needed_pages > state_->mapped_kv_pages) {
            (void)grow_kv_pages(needed_pages, needed_pages);
        }
        state_->ensure_default_pages(slot_id, full_end, stream_.get());
    }

    const int hidden = weights_->cfg.hidden;
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    VramLoan vis_loan;
    std::vector<EncodedImageSlice> img_embs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(has_vision(),
                     "deepseek::prefill: prompt contains images but vision is disabled");
        const auto active =
            filter_active_prompt_images(req.images, vision_grid(), req.start_pos, full_end);
        const std::size_t vis_need = vision_encode_scratch_bytes(active);
        ReclaimTargets targets{};
        targets.stream = stream_.get();
        targets.vram_floor_bytes = cfg_.inference_vram_floor_bytes();
        targets.required_floor = cfg_.inference_required_floor();
        targets.clear_caches = [this] { clear_caches(); };
        vis_loan = reclaim_vram(targets, vis_need);
        VisionScratchGuard vis_guard(
            vision_.get(), stream_.get(),
            should_release_vision_scratch(cfg_.vision_mode, vis_loan.is_armed(),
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
            img_embs.push_back(
                EncodedImageSlice{img.token_pos, img.token_pos + img_rows, std::move(enc)});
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
                (sizeof(int32_t) + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16)) +
            (std::size_t{64} << 20);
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
        h_prefill_mask_.assign(static_cast<std::size_t>(n), 0u);
        h_prefill_safe_toks_.assign(static_cast<std::size_t>(n), 0);
        bool has_img_in_chunk = false;
        for (int i = 0; i < n; ++i) {
            const int32_t t = tok_span[static_cast<std::size_t>(i)];
            if (t < 0 || t == k_image_token_id) {
                h_prefill_mask_[static_cast<std::size_t>(i)] = 1u;
                h_prefill_safe_toks_[static_cast<std::size_t>(i)] = k_pad_token_id;
                has_img_in_chunk = true;
            } else {
                h_prefill_safe_toks_[static_cast<std::size_t>(i)] = t;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_toks_dev, h_prefill_safe_toks_.data(),
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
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
            const int chunk_beg = req.start_pos + off;
            const int chunk_end = chunk_beg + n;
            for (const EncodedImageSlice& sl : img_embs) {
                const int lo = std::max(chunk_beg, sl.begin_pos);
                const int hi = std::min(chunk_end, sl.end_pos);
                if (lo >= hi) continue;
                const int count = hi - lo;
                const auto* src = static_cast<const __nv_bfloat16*>(sl.emb.data()) +
                                  static_cast<std::size_t>(lo - sl.begin_pos) * hidden;
                auto* dst = chunk_emb_dev + static_cast<std::size_t>(lo - chunk_beg) * hidden;
                CUDA_CHECK(cudaMemcpyAsync(
                    dst, src, static_cast<std::size_t>(count) * hidden * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, stream_.get()));
            }
            emb_override = chunk_emb_dev;
        }

        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                  stream_.get());
        ForwardArgs fargs{};
        fargs.tokens = n;
        fargs.pos_base = req.start_pos + off;
        fargs.slot_id = slot_id;
        fargs.is_prefill = true;
        fargs.use_paged_block_table = true;
        fargs.tok_dev = chunk_toks_dev;
        fargs.embed_override_dev = emb_override;
        fargs.image_mask_dev = chunk_mask_dev;
        fargs.host_tokens = tok_span;
        fargs.prev_tokens = state_->slot_recent_tokens[su];
        fargs.record_taps = req.record_taps && drafter != nullptr;
        fargs.compute_logits = is_last_chunk && req.wants_logits;
        fargs.logits_last_row_only = true;
        fargs.allow_prompt_skip = skip_chunk;
        fargs.update_cache = true;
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
            drafter->note_prompt(tok_span, reinterpret_cast<const uint16_t*>(chunk_taps_dev),
                                 req.start_pos + off, stream_.get());
        }

        auto& recent = state_->slot_recent_tokens[su];
        for (int32_t t : tok_span) {
            recent.push_back(t);
            if (recent.size() > 8u) {
                recent.erase(recent.begin());
            }
        }
        state_->slot_pos[su] = req.start_pos + off + n;
        res.processed_tokens = off + n;
    }

    res.last_logits_dev = req.wants_logits ? slot_logits_dev : nullptr;
    return res;
}

void DeepSeekRuntime::ensure_spec_buffers() {
    if (spec_logits_scratch_dev_ != nullptr) return;
    const int vocab = weights_->cfg.vocab_size;
    constexpr int k_max_rows = 8;
    constexpr std::size_t k_align = 256;
    const int bm_words = kernels::head::bitmask_words(vocab);
    const int bm_stride = kernels::head::bitmask_stride_words(vocab);

    std::size_t db = 0;
    auto add_d = [&](std::size_t n) {
        db = math::align_up(db, k_align);
        const std::size_t off = db;
        db += n;
        return off;
    };
    const std::size_t d_pen = add_d(penalty_dev_bytes(vocab));
    const std::size_t d_bm = add_d(static_cast<std::size_t>(k_max_rows) *
                                   static_cast<std::size_t>(bm_stride) * sizeof(uint32_t));
    const std::size_t d_log = add_d(static_cast<std::size_t>(k_max_rows) *
                                    static_cast<std::size_t>(vocab) * sizeof(float));
    const std::size_t d_probs = add_d(static_cast<std::size_t>(k_max_rows) *
                                      static_cast<std::size_t>(vocab) * sizeof(float));
    const std::size_t d_resid = add_d(static_cast<std::size_t>(vocab) * sizeof(float));
    const std::size_t d_draft = add_d(static_cast<std::size_t>(k_max_rows) * sizeof(int32_t));
    const std::size_t d_acc = add_d(sizeof(kernels::head::AcceptResult));

    spec_buf_dev_.resize(db, stream_.get());
    auto* dbase = static_cast<std::byte*>(spec_buf_dev_.data());
    bind_penalty_dev(dbase + d_pen, vocab, penalty_buf_);
    bitmask_buf_.dev_words = reinterpret_cast<uint32_t*>(dbase + d_bm);
    bitmask_buf_.words = bm_words;
    bitmask_buf_.stride_words = bm_stride;
    spec_logits_scratch_dev_ = reinterpret_cast<float*>(dbase + d_log);
    spec_verify_probs_dev_ = reinterpret_cast<float*>(dbase + d_probs);
    spec_verify_resid_dev_ = reinterpret_cast<float*>(dbase + d_resid);
    spec_draft_tokens_dev_ = reinterpret_cast<int32_t*>(dbase + d_draft);
    spec_accept_dev_ = reinterpret_cast<kernels::head::AcceptResult*>(dbase + d_acc);

    std::size_t hb = 0;
    auto add_h = [&](std::size_t n) {
        hb = math::align_up(hb, k_align);
        const std::size_t off = hb;
        hb += n;
        return off;
    };
    const std::size_t h_pen = add_h(penalty_host_bytes());
    const std::size_t h_bm = add_h(static_cast<std::size_t>(k_max_rows) *
                                   static_cast<std::size_t>(bm_stride) * sizeof(uint32_t));
    const std::size_t h_acc = add_h(sizeof(kernels::head::AcceptResult));
    const std::size_t h_draft = add_h(static_cast<std::size_t>(k_max_rows) * sizeof(int32_t));
    const std::size_t h_cnt = add_h(sizeof(int32_t));
    const std::size_t h_tok = add_h(sizeof(int32_t));

    std::byte* hbase = nullptr;
    if (auto pinned = cuda::try_pin(hb, os::host_pin_headroom_bytes(), nullptr,
                                    "deepseek_spec_pageable")) {
        spec_buf_host_ = std::move(*pinned);
        hbase = static_cast<std::byte*>(spec_buf_host_.data());
    } else {
        perf::state().note("deepseek_spec_pageable",
                           "deepseek: spec staging fell back to pageable RAM");
        spec_buf_pageable_.resize(hb);
        hbase = spec_buf_pageable_.data();
    }
    bind_penalty_host(hbase + h_pen, penalty_buf_);
    bitmask_buf_.host_words = reinterpret_cast<uint32_t*>(hbase + h_bm);
    spec_accept_host_ = reinterpret_cast<kernels::head::AcceptResult*>(hbase + h_acc);
    spec_draft_tokens_host_ = reinterpret_cast<int32_t*>(hbase + h_draft);
    spec_draft_count_host_ = reinterpret_cast<int32_t*>(hbase + h_cnt);
    spec_out_token_host_ = reinterpret_cast<int32_t*>(hbase + h_tok);
}

SpecStats DeepSeekRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SpecStats stats{};
    stats.finish = FinishReason::length;
    if (max_new_tokens <= 0 || first_logits_dev == nullptr) return stats;
    ensure_state();

    ensure_spec_buffers();
    Stream s = stream_.get();
    const int vocab = weights_->cfg.vocab_size;
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    kernels::head::Workspace hws{sampler_ws_dev_.data(), sampler_ws_dev_.bytes(),
                                 static_cast<uint32_t*>(sampler_cnt_dev_.data()),
                                 sampler_cnt_dev_.bytes()};
    const kernels::head::VerifyScratch vsc{spec_verify_probs_dev_, spec_verify_resid_dev_, nullptr,
                                           nullptr};
    LogitModifier modifier;
    modifier.begin(penalty_buf_, sampling, prompt_ids, s);
    TokenConstraint* const constraint = sampling.constraint.get();
    const bool forced_mode = !sampling.forced.empty();

    auto sample_one = [&](const float* logits_row) -> int32_t {
        const float* modified =
            modifier.apply(logits_row, spec_logits_scratch_dev_, nullptr, 1, vocab, s);
        const float* masked = apply_single_bitmask(bitmask_buf_, modified, spec_logits_scratch_dev_,
                                                   vocab, vocab, constraint, s);
        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), s);
        nn::Tensor<const float> lt{masked, 1, vocab};
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, lt, static_cast<int32_t*>(sample_out_dev_.data()), vocab, hws);
        } else {
            sampler.sample(c, lt, rng, static_cast<int32_t*>(sample_out_dev_.data()), vocab, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_out_token_host_, sample_out_dev_.data(), sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        return *spec_out_token_host_;
    };

    int32_t anchor = forced_mode ? sampling.forced[0] : sample_one(first_logits_dev);
    validate_sampled_token(anchor, vocab);
    if (constraint != nullptr) {
        constraint->accept(anchor);
        constraint->commit();
    }
    modifier.commit(std::span<const int32_t>(&anchor, 1), s);
    ++stats.generated_tokens;

    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    const bool hit_stop0 = is_stop_token(anchor, stop_ids);
    const bool hit_len0 =
        stats.generated_tokens >= max_new_tokens ||
        (forced_mode && static_cast<std::size_t>(stats.generated_tokens) >= sampling.forced.size());
    const bool hit_ctx0 = start_pos >= max_ctx_;
    const bool hit_cancel0 = !go_initial || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int pos = start_pos;
    std::array<int32_t, 8> verify_toks{};
    std::array<int32_t, 8> committed{};
    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        const int rem_ctx = max_ctx_ - pos;
        if (rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            return stats;
        }
        int rem_gen = max_new_tokens - stats.generated_tokens;
        if (forced_mode) {
            rem_gen = std::min(rem_gen,
                               static_cast<int>(sampling.forced.size()) - stats.generated_tokens);
        }
        if (rem_gen <= 0) {
            stats.finish = FinishReason::length;
            return stats;
        }

        const SoloConstraintGate gate = eval_solo_constraint_gate(constraint, rem_gen, 5, 15, 5);

        if (!forced_mode && gate.has_pending_forced) {
            const int take = std::min(
                {static_cast<int>(constraint->pending_forced_tokens().size()), rem_gen, rem_ctx});
            if (take > 0) {
                if (hook != nullptr && hook->before_round && !hook->before_round(pos, take)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    return stats;
                }
                const PendingForcedStep pf =
                    take_pending_forced_tokens(constraint, anchor, rem_gen, rem_ctx, stop_ids);
                const int n_f = static_cast<int>(pf.emitted.size());
                (void)prefill(PrefillRequest{.tokens = pf.feed,
                                             .start_pos = pos,
                                             .record_taps = drafter.has_taps(),
                                             .cancel = cancel,
                                             .wants_logits = false},
                              &drafter);
                modifier.commit(pf.emitted, s);
                pos += n_f;
                anchor = pf.emitted.back();
                stats.generated_tokens += n_f;
                ++stats.rounds;
                const bool hit_len_f = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx_f = pos >= max_ctx_;
                const bool hit_cancel_f =
                    cancel.is_requested() || (on_tokens && !on_tokens(pf.emitted));
                if (pf.hit_stop || hit_len_f || hit_ctx_f || hit_cancel_f) {
                    stats.drafter_synced = !hit_cancel_f;
                    stats.finish =
                        finish_reason_of(hit_cancel_f, pf.hit_stop, hit_len_f, hit_ctx_f);
                    return stats;
                }
                if (hook != nullptr && hook->after_round && !hook->after_round(pos, pf.emitted)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    return stats;
                }
                continue;
            }
        }

        const int req_rows = forced_mode ? 1 : std::min({5, rem_ctx, std::max(1, gate.rem_spec)});
        if (hook != nullptr && hook->before_round && !hook->before_round(pos, req_rows)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            return stats;
        }

        if (forced_mode) {
            const float* nxt = decode_logits(anchor, pos);
            (void)nxt;
            const int32_t tok = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
            validate_sampled_token(tok, vocab);
            const std::array<int32_t, 1> tok_arr{tok};
            const SpecRoundCommit rc =
                commit_spec_round_tokens(tok_arr, rem_gen, stop_ids, constraint, true);
            modifier.commit(tok_arr, s);
            ++pos;
            anchor = tok;
            ++stats.rounds;
            stats.generated_tokens += rc.emit_tokens;
            const bool hit_len =
                stats.generated_tokens >= max_new_tokens ||
                static_cast<std::size_t>(stats.generated_tokens) >= sampling.forced.size();
            const bool hit_ctx = pos >= max_ctx_;
            const bool hit_cancel = cancel.is_requested() || (on_tokens && !on_tokens(tok_arr));
            if (rc.hit_stop || hit_len || hit_ctx || hit_cancel) {
                stats.drafter_synced = false;
                stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
                return stats;
            }
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, tok_arr)) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                return stats;
            }
            continue;
        }

        const int max_k = std::min({4, drafter.max_tokens(), gate.rem_spec - 1, rem_ctx - 1});
        int n_draft = 0;
        draft::Proposal prop{};
        if (max_k > 0) {
            prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                   rng.seed + static_cast<uint64_t>(stats.rounds), s);
            n_draft = download_draft_tokens(prop, max_k, spec_draft_count_host_,
                                            spec_draft_tokens_host_, s);
            const bool may_act = constraint != nullptr && constraint->may_activate_within(n_draft);
            if (constraint != nullptr && (gate.constrain_round || may_act) && n_draft > 0) {
                n_draft = clip_constrained_draft(
                    constraint, std::span<const int32_t>(spec_draft_tokens_host_,
                                                         static_cast<std::size_t>(n_draft)));
            }
        }

        if (n_draft <= 0) {
            const float* nxt = decode_logits(anchor, pos);
            const int32_t tok = sample_one(nxt);
            validate_sampled_token(tok, vocab);
            const std::array<int32_t, 1> tok_arr{tok};
            const SpecRoundCommit rc =
                commit_spec_round_tokens(tok_arr, rem_gen, stop_ids, constraint, true);
            modifier.commit(tok_arr, s);
            drafter.finish_round({}, nullptr,
                                 reinterpret_cast<const uint16_t*>(state_->taps_dev.data()),
                                 pos + 1, s);
            ++pos;
            anchor = tok;
            ++stats.rounds;
            stats.generated_tokens += rc.emit_tokens;
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= max_ctx_;
            const bool hit_cancel = cancel.is_requested() || (on_tokens && !on_tokens(tok_arr));
            if (rc.hit_stop || hit_len || hit_ctx || hit_cancel) {
                stats.drafter_synced = !hit_cancel;
                stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
                return stats;
            }
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, tok_arr)) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                return stats;
            }
            continue;
        }

        const int m = n_draft + 1;
        verify_toks[0] = anchor;
        for (int i = 0; i < n_draft; ++i) {
            verify_toks[static_cast<std::size_t>(i + 1)] = spec_draft_tokens_host_[i];
        }

        state_->save_draft_checkpoint(0, pos, m, s);
        set_inputs(std::span<const int32_t>(verify_toks.data(), static_cast<std::size_t>(m)), pos);
        const float* ver_logits = run_step_impl(m, true, true);

        CUDA_CHECK(cudaMemcpyAsync(spec_draft_tokens_dev_, spec_draft_tokens_host_,
                                   static_cast<std::size_t>(n_draft) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        const float* mod_logits = modifier.apply(ver_logits, spec_logits_scratch_dev_,
                                                 spec_draft_tokens_dev_, m, vocab, s);
        if (gate.constrain_round) {
            if (mod_logits != spec_logits_scratch_dev_) {
                CUDA_CHECK(cudaMemcpyAsync(spec_logits_scratch_dev_, mod_logits,
                                           static_cast<std::size_t>(m) * vocab * sizeof(float),
                                           cudaMemcpyDeviceToDevice, s));
                mod_logits = spec_logits_scratch_dev_;
            }
            apply_batch_bitmask(bitmask_buf_, spec_logits_scratch_dev_, vocab, vocab,
                                std::span<const int32_t>(spec_draft_tokens_host_,
                                                         static_cast<std::size_t>(n_draft)),
                                constraint, s);
        }
        const draft::Proposal clipped =
            draft::bind_verify_proposal(prop, spec_draft_tokens_dev_, n_draft, false);
        nn::Ctx vc = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), s);
        sampler.verify(vc, {mod_logits, m, vocab}, clipped, rng, spec_accept_dev_, vocab, vsc, hws);
        CUDA_CHECK(cudaMemcpyAsync(spec_accept_host_, spec_accept_dev_,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);

        const int raw_accepted = std::clamp(spec_accept_host_->accepted, 0, n_draft);
        const int32_t next_tok = spec_accept_host_->next;
        for (int i = 0; i < raw_accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = spec_draft_tokens_host_[i];
        }
        committed[static_cast<std::size_t>(raw_accepted)] = next_tok;
        const int raw_round_len = raw_accepted + 1;
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_round_len)),
            vocab);

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_round_len)),
            rem_gen, stop_ids, constraint, gate.constrain_round);
        const int emit_n = rc.emit_tokens;
        const int round_len = std::min(rc.round_tokens, emit_n);
        const int keep_acc = std::max(0, round_len - 1);

        if (round_len < m) {
            state_->rollback_draft_checkpoint(0, pos, m, round_len, s);
            auto& recent = state_->slot_recent_tokens[0];
            for (int i = 0; i < round_len; ++i) {
                recent.push_back(verify_toks[static_cast<std::size_t>(i)]);
                if (recent.size() > 8u) {
                    recent.erase(recent.begin());
                }
            }
        } else {
            state_->draft_ckpts[0].active = false;
        }

        const std::span<const int32_t> emit_span(committed.data(),
                                                 static_cast<std::size_t>(round_len));
        modifier.commit(emit_span, s);
        ++stats.rounds;
        stats.draft_tokens += n_draft;
        stats.accepted_tokens += keep_acc;
        stats.generated_tokens += round_len;
        drafter.finish_round(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)), nullptr,
            reinterpret_cast<const uint16_t*>(state_->taps_dev.data()), pos + 1, s);
        pos += round_len;
        anchor = committed[static_cast<std::size_t>(round_len - 1)];

        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = pos >= max_ctx_;
        const bool hit_cancel =
            cancel.is_requested() || (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
        if (rc.hit_stop || hit_len || hit_ctx || hit_cancel) {
            stats.drafter_synced = !hit_cancel;
            stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
            return stats;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            return stats;
        }
    }
    return stats;
}

void DeepSeekRuntime::copy_logits_to_host(const float* logits_dev,
                                          std::span<float> out_host) const {
    if (out_host.empty()) return;
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

bool DeepSeekRuntime::sleep_to_ram(std::size_t /*ram_floor_bytes*/) {
    if (state_) state_->clear_graphs(stream_.get());
    weights_->sleep_to_ram(stream_.get());
    return true;
}

bool DeepSeekRuntime::wake_from_ram() {
    weights_->wake_from_ram(stream_.get());
    if (state_) state_->clear_graphs(stream_.get());
    return true;
}

void DeepSeekRuntime::clear_caches() {
    if (state_) {
        state_->clear_graphs(stream_.get());
        state_->prefill_io_arena.resize(0, stream_.get());
    }
    if (bound_drafter_) bound_drafter_->clear_caches();
}

void DeepSeekRuntime::clamp_max_ctx_tokens(int new_max_ctx_tokens) {
    if (new_max_ctx_tokens <= 0 || new_max_ctx_tokens >= max_ctx_) return;
    max_ctx_ = new_max_ctx_tokens;
    const int pt = std::max(1, schedule_.page_tokens());
    const int new_max_pages = std::max(1, math::ceil_div(max_ctx_, pt));
    if (reserved_kv_pages_ > new_max_pages) reserved_kv_pages_ = new_max_pages;
    if (init_kv_pages_ > new_max_pages) init_kv_pages_ = new_max_pages;
    if (state_) {
        state_->max_ctx = std::min(state_->max_ctx, new_max_ctx_tokens);
        state_->max_kv_pages = std::min(state_->max_kv_pages, new_max_pages);
        state_->init_mapped_pages = std::min(state_->init_mapped_pages, state_->max_kv_pages);
        if (state_->mapped_kv_pages > new_max_pages) {
            (void)shrink_kv_pages(new_max_pages, false);
        }
        mapped_kv_pages_ = state_->mapped_kv_pages;
    } else {
        mapped_kv_pages_ = std::min(mapped_kv_pages_, new_max_pages);
    }
}

KvMemoryStats DeepSeekRuntime::kv_memory_stats() const noexcept {
    std::size_t committed = 0;
    std::size_t reserved = 0;
    if (state_) {
        for (const auto& r : state_->window_rings) {
            committed += r.bytes();
            reserved += r.bytes();
        }
        for (const auto& s : state_->kv_sources) {
            committed += s.compressed_kv_heap.mapped_bytes() + s.indexer_k_heap.mapped_bytes();
            reserved += s.compressed_kv_heap.reserved_bytes() + s.indexer_k_heap.reserved_bytes();
        }
    }
    return KvMemoryStats{committed, reserved};
}

void register_family() { register_factory(ArchFamily::deepseek, &make_runtime); }

}  // namespace seppia::models::deepseek
