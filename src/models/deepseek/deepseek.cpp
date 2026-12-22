#include "models/deepseek/deepseek.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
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
    if (cfg_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath;
        if (cfg_.vision_path.has_value() && !cfg_.vision_path->empty()) {
            vpath = *cfg_.vision_path;
        } else {
            vpath = find_vision_weights(cfg_.model_path);
        }
        if (vpath.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(
                *vpath, schedule_.vision, weights_->cfg.hidden, cfg_.facts,
                cfg_.profile.precision.paths, stream_.get(),
                cfg_.vision_mode == gpu::VisionMode::resident);
        } else if (cfg_.is_vision_explicit || cfg_.vision_path.has_value()) {
            throw std::invalid_argument(
                "deepseek: explicit vision requested (--vision/--vision-path) but no vision "
                "weights were found");
        }
    }

    ckpt_logits_dev_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(weights_->cfg.vocab_size) * sizeof(float));
    sample_out_dev_ = cuda::DeviceBuffer(sizeof(int32_t) * 8u);
    const auto swb = kernels::head::workspace_bytes(8);
    sampler_ws_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.scratch_bytes, 4096u));
    sampler_cnt_dev_ = cuda::DeviceBuffer(std::max<std::size_t>(swb.counter_bytes, 256u));
    CUDA_CHECK(cudaMemsetAsync(sampler_cnt_dev_.data(), 0, sampler_cnt_dev_.bytes(), stream_.get()));
    mapped_kv_pages_ = 0;
    batch_sampler_.init(weights_->cfg.vocab_size, 1, 8, stream_.get());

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
    if (state_) state_->clear_graphs();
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

draft::SharedWeights DeepSeekRuntime::shared_drafter_weights() const noexcept {
    return draft::SharedWeights{
        .embed = weights_->embed,
        .embed_norm_dev = nullptr,
        .unembed = weights_->lm_head,
        .valid_vocab_size = weights_->cfg.vocab_size,
        .image_placeholder_token_id = k_image_token_id,
        .embed_on_host = false,
    };
}

std::unique_ptr<draft::Drafter> DeepSeekRuntime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int /*max_ctx_tokens*/) {
    if (kind != draft::Kind::dspark) return nullptr;
    const auto path = settings.weights_path.value_or(cfg_.model_path);
    auto dw = load_dspark_weights(path, weights_->cfg, settings, cfg_.facts, stream_.get());
    return std::make_unique<DeepSeekDSpark>(std::move(dw), shared_drafter_weights(), settings,
                                            cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs,
                                            stream_.get());
}

std::size_t DeepSeekRuntime::estimate_state_non_kv_bytes(int ctx_tokens) const noexcept {
    if (!weights_) return 0;
    const ModelConfig& mc = weights_->cfg;
    const auto mla_fmt = (kv_format_ == kv::Format::bf16)
                             ? kernels::attn::mla::LatentKvFormat::fp16
                             : kernels::attn::mla::LatentKvFormat::fp8_fp4;
    constexpr int k_max_b = 8;
    const std::size_t win_row_b = kernels::attn::mla::window_row_bytes(mla_fmt);
    std::size_t total =
        static_cast<std::size_t>(mc.num_layers) *
        static_cast<std::size_t>(k_window_ring_slots + k_max_b) * win_row_b;

    int max_comp_any = 1;
    for (int l = 0; l < mc.num_layers; ++l) {
        if (!schedule_.is_kv_source(l)) continue;
        const int ratio = std::max(1, schedule_.compress_ratio_of(l));
        max_comp_any = std::max(max_comp_any, (ctx_tokens + ratio - 1) / ratio);
        total = vram::sat_add(total, static_cast<std::size_t>(2 + 2 * k_max_b) *
                                         static_cast<std::size_t>(mc.head_dim) * sizeof(float));
    }
    const int block_sz =
        mc.candidate_block_size > 0 ? mc.candidate_block_size : k_candidate_block_size;
    const std::size_t mask_stride =
        static_cast<std::size_t>(std::max(1, (max_comp_any + block_sz - 1) / block_sz));
    total = vram::sat_add(total, static_cast<std::size_t>(k_prefill_chunk_tokens) * mask_stride);

    const int hc = mc.hc_count > 0 ? mc.hc_count : k_hc_count;
    total = vram::sat_add(total, static_cast<std::size_t>(k_max_b) * static_cast<std::size_t>(hc) *
                                     static_cast<std::size_t>(mc.hidden) * sizeof(uint16_t));
    total = vram::sat_add(total, static_cast<std::size_t>(k_max_b) * 3u *
                                     static_cast<std::size_t>(mc.hidden) * sizeof(uint16_t));
    total = vram::sat_add(total, static_cast<std::size_t>(k_max_b) *
                                     static_cast<std::size_t>(mc.vocab_size) * sizeof(float));

    for (const int lid : schedule_.engram_layer_ids) {
        if (lid >= 0 && static_cast<std::size_t>(lid) < weights_->layers.size() &&
            weights_->layers[static_cast<std::size_t>(lid)].engram_host.loaded()) {
            const std::size_t rb =
                weights_->layers[static_cast<std::size_t>(lid)].engram_host.row_bytes();
            total = vram::sat_add(
                total, static_cast<std::size_t>(k_prefill_chunk_tokens) *
                           static_cast<std::size_t>(k_engram_total_heads) * rb);
        }
    }

    try {
        const std::size_t scratch_b =
            measure_scratch_bytes(*weights_, cfg_.facts, cfg_.profile.precision.paths,
                                  k_prefill_chunk_tokens, ctx_tokens);
        total = vram::sat_add(total, scratch_b);
    } catch (...) {
    }
    return total;
}

std::size_t DeepSeekRuntime::finalize_reserve_bytes() const noexcept {
    if (state_ != nullptr) return 0;
    const int eff_ctx = (cfg_.memory_plan.fitted_ctx_tokens > 0)
                            ? std::min(max_ctx_, cfg_.memory_plan.fitted_ctx_tokens)
                            : max_ctx_;
    return estimate_state_non_kv_bytes(std::max(16, eff_ctx));
}

void DeepSeekRuntime::ensure_state() {
    if (state_ != nullptr) return;
    const std::size_t scratch_bytes =
        measure_scratch_bytes(*weights_, cfg_.facts, cfg_.profile.precision.paths,
                              k_prefill_chunk_tokens, max_ctx_);
    state_ = std::make_unique<RuntimeState>(weights_->cfg, schedule_, kv_format_, max_ctx_, 8,
                                            scratch_bytes, stream_.get());
    reserve_state_engram_stages();
    mapped_kv_pages_ = (max_ctx_ + 15) / 16;
}

BatchSpec DeepSeekRuntime::batch_spec() const noexcept {
    const int pages = std::max(1, (max_ctx_ + 15) / 16);
    const std::size_t page_bytes = kv_bytes_for(16);
    BatchSpec s{};
    s.branch_mode = BranchMode::checkpointed;
    s.page_tokens = 16;
    s.min_prefix_align_tokens = 16;
    s.max_slots = 1;
    s.recommended_max_slots = 1;
    s.max_kv_pages = pages;
    s.mapped_kv_pages = mapped_kv_pages_;
    s.checkpoint_slots = batch_pool_initialized_ ? checkpoint_slots_ : 1;
    s.kv_page_bytes = page_bytes;
    s.slot_state_bytes = state_ ? state_->scratch.capacity_bytes() : 0;
    s.checkpoint_bytes = kv_bytes_for(max_ctx_) + ckpt_logits_dev_.bytes();
    return s;
}

void DeepSeekRuntime::init_batch_pool(const PoolConfig& cfg) {
    const ElasticCtxBounds bounds = resolve_elastic_ctx_bounds(cfg, 16);
    const int req_pages = bounds.reserved_kv_pages;
    const int fitted_ctx = bounds.reserved_ctx_tokens;
    checkpoint_slots_ = std::max(0, cfg.checkpoint_slots);
    batch_pool_initialized_ = true;
    const int target_ctx = fitted_ctx > 0 ? fitted_ctx : max_ctx_;
    if (!state_ || target_ctx != max_ctx_) {
        max_ctx_ = target_ctx;
        state_.reset();
        ensure_state();
    }
    mapped_kv_pages_ = req_pages;
    if (!batch_sampler_.is_initialized()) {
        batch_sampler_.init(weights_->cfg.vocab_size, 1, 8, stream_.get());
    }
    state_->clear_graphs();
}

void DeepSeekRuntime::warm_batch_graphs(std::span<const int> slot_buckets,
                                        std::span<const int> verify_row_buckets,
                                        std::size_t vram_floor_bytes) {
    if (!cfg_.use_cuda_graphs || !batch_pool_initialized_ || !weights_->supports_in_graph_experts) {
        return;
    }
    ensure_state();

    constexpr std::size_t k_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor = std::max(vram_floor_bytes, k_min_free_bytes);
    auto has_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor) {
            perf::state().note("graph_warm_clamped",
                               "deepseek: stopped boot batch graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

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
    if (!active_engrams.empty()) {
        if (active_engrams.size() > 2u) return;
        for (const auto& eng : active_engrams) {
            if (eng.layer_id <= 0 || eng.layer_id >= weights_->cfg.num_layers) return;
            const int kv_src = schedule_.kv_source_of(eng.layer_id);
            if (kv_src >= 0 && kv_src < eng.layer_id) return;
        }
    }

    std::vector<int> widths;
    auto push_width = [&](int m) {
        if (m <= 0 || m > state_->max_batch || !has_width(m)) return;
        if (std::find(widths.begin(), widths.end(), m) == widths.end()) widths.push_back(m);
    };
    for (int s : slot_buckets) {
        if (s > 0) {
            push_width(1);
            break;
        }
    }
    if (widths.empty()) push_width(1);
    for (int r : verify_row_buckets) push_width(r);
    if (bound_drafter_ != nullptr) {
        for (int w : verify_widths_) push_width(w);
    }

    const bool record_taps = (bound_drafter_ != nullptr && bound_drafter_->has_taps());
    const int saved_pos = pending_pos_;
    std::vector<int> saved_comp_lens(state_->kv_sources.size(), 0);
    for (std::size_t i = 0; i < state_->kv_sources.size(); ++i) {
        saved_comp_lens[i] = state_->kv_sources[i].compress_len;
    }
    auto restore_host_state = [&]() noexcept {
        pending_pos_ = saved_pos;
        for (std::size_t i = 0; i < state_->kv_sources.size(); ++i) {
            state_->kv_sources[i].compress_len = saved_comp_lens[i];
        }
    };
    struct StateGuard {
        decltype(restore_host_state)& fn;
        ~StateGuard() noexcept { fn(); }
    } state_guard{restore_host_state};

    auto capture_one = [&](const GraphKey& key, int m, int pos_parity, int l0, int l1,
                           bool do_embed, bool do_head, bool use_preuploaded) -> bool {
        if (state_->graphs.contains(key)) return true;
        if (!has_headroom()) return false;
        try {
            state_->graphs.capture_only(key, stream_.get(), [&] {
                nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
                ForwardArgs fargs{};
                fargs.tokens = m;
                fargs.pos_base = pos_parity;
                fargs.start_layer = l0;
                fargs.end_layer = l1;
                fargs.do_embed = do_embed;
                fargs.do_head = do_head;
                fargs.use_preuploaded_engram = use_preuploaded;
                fargs.record_verify_history = (m > 1);
                fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
                fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
                fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
                fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
                if (l0 > 0 || l1 >= 0) {
                    fargs.carry_x_dev = static_cast<__nv_bfloat16*>(state_->carry_x_dev.data());
                    fargs.carry_pre_dev = static_cast<float*>(state_->carry_pre_dev.data());
                }
                fargs.record_taps = record_taps;
                fargs.compute_logits = do_head;
                fargs.allow_prompt_skip = false;
                fargs.update_cache = true;
                fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
                fargs.logits_out_dev =
                    do_head ? static_cast<float*>(state_->logits_dev.data()) : nullptr;
                run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts,
                            cfg_.profile.precision.paths, fargs);
            });
        } catch (const std::exception& exc) {
            perf::state().note("graph_warm_capture_failed",
                               exc.what() ? exc.what()
                                          : "deepseek: boot step graph capture fallback");
        }
        restore_host_state();
        return true;
    };

    for (int m : widths) {
        if (!active_engrams.empty()) {
            for (const auto& eng : active_engrams) {
                const auto& lw = weights_->layers[static_cast<std::size_t>(eng.layer_id)];
                const std::size_t stage_bytes = static_cast<std::size_t>(m) *
                                                static_cast<std::size_t>(k_engram_total_heads) *
                                                lw.engram_host.row_bytes();
                auto& stage = state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)];
                if (stage.capacity_bytes() < stage_bytes) stage.reserve(stage_bytes);
            }
        }
        for (int pos_parity : {0, 1}) {
            pending_pos_ = pos_parity;
            if (active_engrams.empty()) {
                const GraphKey key = make_graph_key(m, record_taps, m > 1, -1);
                if (!capture_one(key, m, pos_parity, 0, -1, true, true, false)) return;
            } else {
                const GraphKey k0 = make_graph_key(m, record_taps, m > 1, 0);
                if (!capture_one(k0, m, pos_parity, 0, active_engrams[0].layer_id, true, false,
                                 false)) {
                    return;
                }
                for (std::size_t i = 0; i < active_engrams.size(); ++i) {
                    const int l_end = (i + 1u < active_engrams.size())
                                          ? active_engrams[i + 1u].layer_id
                                          : weights_->cfg.num_layers;
                    const bool is_last = (i + 1u == active_engrams.size());
                    pending_pos_ = pos_parity;
                    const GraphKey ki =
                        make_graph_key(m, record_taps, m > 1, static_cast<int>(i + 1u));
                    if (!capture_one(ki, m, pos_parity, active_engrams[i].layer_id, l_end, false,
                                     is_last, true)) {
                        return;
                    }
                }
            }
        }
    }
}

void DeepSeekRuntime::reset_state() {
    if (state_) state_->reset(stream_.get());
    pending_tokens_.clear();
    pending_pos_ = 0;
}

void DeepSeekRuntime::reset_slot(int32_t slot_id) {
    if (slot_id != 0) return;
    reset_state();
    if (batch_sampler_.is_initialized()) batch_sampler_.reset_slot(0, stream_.get());
}

void DeepSeekRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                         std::span<const int32_t> history_tokens) {
    if (slot_id != 0 || !batch_sampler_.is_initialized()) return;
    batch_sampler_.set_slot_modifiers(0, sampling, history_tokens, stream_.get());
}

void DeepSeekRuntime::copy_slot(SlotRef dst, SlotRef src) {
    ensure_state();
    if (dst.kind == SlotKind::checkpoint && src.kind == SlotKind::active && src.id == 0) {
        device_ckpt_ = state_->park(stream_.get());
        CUDA_CHECK(cudaMemcpyAsync(ckpt_logits_dev_.data(), state_->logits_dev.data(),
                                   ckpt_logits_dev_.bytes(), cudaMemcpyDeviceToDevice, stream_.get()));
    } else if (dst.kind == SlotKind::active && dst.id == 0 && src.kind == SlotKind::checkpoint) {
        state_->restore(device_ckpt_, stream_.get());
        CUDA_CHECK(cudaMemcpyAsync(state_->logits_dev.data(), ckpt_logits_dev_.data(),
                                   ckpt_logits_dev_.bytes(), cudaMemcpyDeviceToDevice, stream_.get()));
    }
}

SlotSampleResult DeepSeekRuntime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                     const uint32_t* bitmask_host,
                                                     int bitmask_stride_words) {
    ensure_state();
    SEPPIA_CHECK(slot_id == 0 && batch_sampler_.is_initialized(),
                 "deepseek::sample_slot_logits: invalid slot");
    return batch_sampler_.sample_single_logits(
        0, static_cast<const float*>(state_->logits_dev.data()), weights_->cfg.vocab_size,
        sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult DeepSeekRuntime::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                                    int64_t logits_stride_elems, int row_idx,
                                                    const SlotSampling& sampling,
                                                    const uint32_t* bitmask_host,
                                                    int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id == 0 && batch_sampler_.is_initialized() && logits_dev != nullptr &&
                     row_idx >= 0,
                 "deepseek::sample_logits_row: invalid arguments");
    return batch_sampler_.sample_single_logits(
        0, logits_dev + static_cast<int64_t>(row_idx) * logits_stride_elems, logits_stride_elems,
        sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

BatchResult DeepSeekRuntime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(batch_sampler_.is_initialized() && !req.slots.empty(),
                 "deepseek::step_batch: invalid request");
    batch_sampler_.stage_request(req, stream_.get());
    const SlotInput& s0 = req.slots[0];
    const int32_t tok = s0.token_id;
    set_inputs(std::span<const int32_t>(&tok, 1), s0.seq_tokens);
    const float* logits = req.allow_graph ? run_step(1) : run_step_eager(1);
    auto* mut_logits = const_cast<float*>(logits);
    const SamplerGraphKey sk = batch_sampler_.select_graph_key(req, false, false);
    batch_sampler_.emit_apply_and_sample(mut_logits, weights_->cfg.vocab_size, req, stream_.get(),
                                         sk.has_modifiers);
    return batch_sampler_.download_and_commit(req, stream_.get(), logits, weights_->cfg.vocab_size);
}

void DeepSeekRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    ensure_state();
    pending_tokens_.assign(tokens.begin(), tokens.end());
    pending_pos_ = position;
    if (!tokens.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(state_->tok_dev.data(), pending_tokens_.data(),
                                   pending_tokens_.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_.get()));
        std::vector<uint8_t> mask(tokens.size(), 0u);
        std::vector<int32_t> positions(tokens.size(), 0);
        std::vector<int64_t> positions64(tokens.size(), 0);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] == k_image_token_id) mask[i] = 1u;
            positions[i] = position + static_cast<int32_t>(i);
            positions64[i] = static_cast<int64_t>(position) + static_cast<int64_t>(i);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->image_mask_dev.data(), mask.data(), mask.size(),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), positions.data(),
                                   positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_i64_dev.data(), positions64.data(),
                                   positions64.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                                   stream_.get()));
    } else {
        const int64_t pos64 = static_cast<int64_t>(position);
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_dev.data(), &position, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(state_->pos_i64_dev.data(), &pos64, sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    const int n_tok = static_cast<int>(tokens.size());
    std::array<int64_t, 8> comp_pos_h{};
    for (auto& src : state_->kv_sources) {
        const int pre_len = src.compress_len;
        const int new_c =
            (src.ratio == 1) ? n_tok : (((position & 1) + n_tok) / 2);
        const int post_len = pre_len + new_c;
        for (int i = 0; i < 8; ++i) {
            comp_pos_h[static_cast<std::size_t>(i)] =
                static_cast<int64_t>(pre_len + i) * static_cast<int64_t>(src.ratio);
        }
        CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &pre_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(src.post_compress_len_dev.data(), &post_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(src.comp_pos_i64_dev.data(), comp_pos_h.data(),
                                   static_cast<std::size_t>(std::min(8, state_->max_batch)) *
                                       sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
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
                                         int island) const noexcept {
    const int idx_topk = weights_->cfg.indexer_budget > 0 ? weights_->cfg.indexer_budget
                                                          : k_indexer_topk;
    const int l2_thresh =
        (weights_->cfg.candidate_topk_blocks > 0 ? weights_->cfg.candidate_topk_blocks
                                                 : k_candidate_topk_blocks) *
        (weights_->cfg.candidate_block_size > 0 ? weights_->cfg.candidate_block_size
                                                : k_candidate_block_size);
    uint32_t source_mode_mask = 0u;
    for (std::size_t si = 0; si < state_->kv_sources.size() && si < 16u; ++si) {
        const auto& kv = state_->kv_sources[si];
        const int delta = (kv.ratio == 1) ? m : (((pending_pos_ & 1) + m) / 2);
        const int post_comp = kv.compress_len + delta;
        const uint32_t mode = (post_comp > l2_thresh) ? 2u : ((post_comp > idx_topk) ? 1u : 0u);
        source_mode_mask |= (mode << (static_cast<unsigned>(si) * 2u));
    }
    return GraphKey{
        .width = m,
        .pos_mode = pending_pos_ & 1,
        .kv_format = static_cast<int>(state_->kv_fmt),
        .head_mode = 0,
        .pruned_top_k = 0,
        .source_mode_mask = source_mode_mask,
        .record_taps = record_taps,
        .record_verify_history = record_verify_history,
        .spec_mode = m > 1 ? 1 : 0,
        .active_lora_hash = weights_->active_lora_hash,
        .edit_plan_hash = edit_plan_.hash,
        .max_active_experts = 0,
        .has_images = false,
        .device_index = device_index_,
        .island = island,
    };
}

const float* DeepSeekRuntime::run_step_impl(int m, bool allow_graph, bool record_verify_history) {
    ensure_state();
    SEPPIA_CHECK(m > 0 && m <= 8, "deepseek::DeepSeekRuntime::run_step: m out of range");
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
        if (active_engrams.size() > 2u || pending_tokens_.empty()) return false;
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
        prev_comp_lens[i] = state_->kv_sources[i].compress_len;
    }

    auto advance_state_after_graph = [&]() {
        for (std::size_t i = 0; i < state_->kv_sources.size(); ++i) {
            auto& kv = state_->kv_sources[i];
            const int delta = (kv.ratio == 1) ? m : (((pending_pos_ & 1) + m) / 2);
            kv.compress_len = prev_comp_lens[i] + delta;
        }
        state_->pos = pending_pos_ + m;
        for (int32_t tok : pending_tokens_) {
            state_->recent_tokens.push_back(tok);
            if (state_->recent_tokens.size() > 8u) {
                state_->recent_tokens.erase(state_->recent_tokens.begin());
            }
        }
    };

    auto run_graph = [&](const GraphKey& key, const char* fallback_msg, auto&& launch) {
        const model::GraphCaptureResult replay =
            state_->graphs.replay_or_capture(key, stream_.get(), launch);
        auto& metric = (m > 1) ? perf::state().spec_graph : perf::state().decode_graph;
        const char* const reason = replay.error ? replay.error : fallback_msg;
        model::record_graph_result(metric, replay, reason);
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("decode_graph_fallback", reason);
            launch();
        }
    };

    if (can_graph && active_engrams.empty()) {
        const GraphKey key = make_graph_key(m, record_taps, record_verify_history, -1);
        auto launch = [&]() {
            nn::Ctx c =
                nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
            ForwardArgs fargs{};
            fargs.tokens = m;
            fargs.pos_base = pending_pos_;
            fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
            fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
            fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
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
            if (stage.capacity_bytes() < stage_bytes) stage.reserve(stage_bytes);
            HostTablePrefetchJob job{};
            job.slot = static_cast<int>(i);
            job.table = &lw.engram_host.host_table();
            job.row_ids_u64.resize(total_rows);
            hash_engram_tokens(lw.engram_host.params(), pending_tokens_, state_->recent_tokens,
                               job.row_ids_u64);
            job.host_dst = stage.host_data();
            state_->engram_worker.submit(std::move(job));
        }

        auto run_island = [&](int island_id, int l0, int l1, bool do_embed, bool do_head,
                              bool use_preuploaded) {
            const GraphKey key = make_graph_key(m, record_taps, record_verify_history, island_id);
            auto launch = [&]() {
                nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
                ForwardArgs fargs{};
                fargs.tokens = m;
                fargs.pos_base = pending_pos_;
                fargs.start_layer = l0;
                fargs.end_layer = l1;
                fargs.do_embed = do_embed;
                fargs.do_head = do_head;
                fargs.use_preuploaded_engram = use_preuploaded;
                fargs.record_verify_history = record_verify_history;
                fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
                fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
                fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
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
            const std::size_t upload_bytes =
                static_cast<std::size_t>(m) * static_cast<std::size_t>(k_engram_total_heads) *
                lw.engram_host.row_bytes();
            state_->engram_worker.wait_slot(static_cast<int>(i));
            state_->engram_stages[static_cast<std::size_t>(eng.stage_idx)].upload_async(
                upload_bytes, state_->engram_copy_stream.get());
            state_->engram_ready_ev[i].record(state_->engram_copy_stream.get());
            CUDA_CHECK(cudaStreamWaitEvent(stream_.get(), state_->engram_ready_ev[i].get(), 0));
            const int l_end = (i + 1u < active_engrams.size()) ? active_engrams[i + 1u].layer_id
                                                               : weights_->cfg.num_layers;
            const bool is_last = (i + 1u == active_engrams.size());
            run_island(static_cast<int>(i + 1u), eng.layer_id, l_end, false, is_last, true);
        }

        advance_state_after_graph();
        return static_cast<const float*>(state_->logits_dev.data());
    }

    nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
    ForwardArgs fargs{};
    fargs.tokens = m;
    fargs.pos_base = pending_pos_;
    fargs.pos_dev = static_cast<const int32_t*>(state_->pos_dev.data());
    fargs.pos_i64_dev = static_cast<const int64_t*>(state_->pos_i64_dev.data());
    fargs.tok_dev = static_cast<const int32_t*>(state_->tok_dev.data());
    fargs.image_mask_dev = static_cast<const uint8_t*>(state_->image_mask_dev.data());
    fargs.host_tokens = pending_tokens_;
    fargs.prev_tokens = state_->recent_tokens;
    fargs.record_taps = record_taps;
    fargs.record_verify_history = record_verify_history;
    fargs.compute_logits = true;
    fargs.allow_prompt_skip = false;
    fargs.update_cache = true;
    fargs.taps_out_dev = static_cast<__nv_bfloat16*>(state_->taps_dev.data());
    fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
    run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);

    state_->pos = pending_pos_ + m;
    for (int32_t tok : pending_tokens_) {
        state_->recent_tokens.push_back(tok);
        if (state_->recent_tokens.size() > 8u) state_->recent_tokens.erase(state_->recent_tokens.begin());
    }
    return static_cast<const float*>(state_->logits_dev.data());
}

const float* DeepSeekRuntime::run_step(int m) { return run_step_impl(m, true); }

const float* DeepSeekRuntime::run_step_eager(int m) { return run_step_impl(m, false); }

void DeepSeekRuntime::run_greedy_step1() {
    const float* logits = run_step(1);
    nn::Sampler sampler{};
    nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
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
    const ModelConfig& cfg = weights_->cfg;
    const int hidden = cfg.hidden;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int num_layers = cfg.num_layers;
    const int idx_topk = cfg.indexer_budget > 0 ? cfg.indexer_budget : k_indexer_topk;
    const int window_size = cfg.sliding_window > 0 ? cfg.sliding_window : k_window_tokens;
    const int last_kv_src =
        schedule_.kv_source_layer_ids.empty() ? -1 : schedule_.kv_source_layer_ids.back();
    const int mask_stride = state_->l20_block_mask_stride;

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const std::size_t per_tok_bytes =
        static_cast<std::size_t>(hc_count) * hidden * sizeof(__nv_bfloat16) +
        static_cast<std::size_t>(hc_count) * sizeof(float) +
        static_cast<std::size_t>(idx_topk) * sizeof(int32_t) +
        static_cast<std::size_t>(mask_stride) + sizeof(int32_t) + 1u;
    const std::size_t budget_vram = free_vram > (256u << 20) ? (free_vram - (256u << 20)) / 2u : 0u;
    const int max_sb = std::clamp(
        per_tok_bytes > 0 ? static_cast<int>(budget_vram / per_tok_bytes) : 1024, 512, 4096);

    const std::vector<int32_t> init_recent = state_->recent_tokens;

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
        cuda::DeviceBuffer chunk_toks(static_cast<std::size_t>(k_prefill_chunk_tokens) *
                                      sizeof(int32_t));
        cuda::DeviceBuffer chunk_emb(static_cast<std::size_t>(k_prefill_chunk_tokens) * hidden *
                                     sizeof(__nv_bfloat16));

        std::vector<uint8_t> h_mask(static_cast<std::size_t>(sb_n), 0u);
        std::vector<int32_t> h_safe(static_cast<std::size_t>(sb_n), 0);
        for (int i = 0; i < sb_n; ++i) {
            const int32_t t = req.tokens[static_cast<std::size_t>(sb_off + i)];
            if (t < 0 || t == k_image_token_id) {
                h_mask[static_cast<std::size_t>(i)] = 1u;
                h_safe[static_cast<std::size_t>(i)] = k_pad_token_id;
            } else {
                h_safe[static_cast<std::size_t>(i)] = t;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(sb_mask_dev.data(), h_mask.data(), static_cast<std::size_t>(sb_n),
                                   cudaMemcpyHostToDevice, stream_.get()));

        for (int off = 0; off < sb_n; off += k_prefill_chunk_tokens) {
            const int n = std::min(k_prefill_chunk_tokens, sb_n - off);
            CUDA_CHECK(cudaMemcpyAsync(chunk_toks.data(), h_safe.data() + off,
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
                for (int off = local_warm_beg; off < local_warm_end;
                     off += k_prefill_chunk_tokens) {
                    const int n = std::min(k_prefill_chunk_tokens, local_warm_end - off);
                    nn::Ctx cw = nn::Ctx::over(state_->scratch.data(),
                                               state_->scratch.capacity_bytes(), stream_.get());
                    const auto* cx = static_cast<const __nv_bfloat16*>(carry_x.data()) +
                                     static_cast<std::size_t>(off) * hc_count * hidden;
                    const auto* cp = static_cast<const float*>(carry_pre.data()) +
                                     static_cast<std::size_t>(off) * hc_count;
                    run_layer_kv_warm(cw, *weights_, *state_, l, n, req.start_pos + sb_off + off,
                                      cx, cp, cfg_.facts, cfg_.profile.precision.paths);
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

            for (int off = local_full_beg; off < sb_n; off += k_prefill_chunk_tokens) {
                const int n = std::min(k_prefill_chunk_tokens, sb_n - off);
                const int global_off = sb_off + off;
                prev_buf.clear();
                if (global_off < 8) {
                    const int take_init =
                        std::min(static_cast<int>(init_recent.size()), 8 - global_off);
                    const std::size_t skip = init_recent.size() - static_cast<std::size_t>(take_init);
                    prev_buf.insert(prev_buf.end(), init_recent.begin() + skip, init_recent.end());
                    for (int k = 0; k < global_off; ++k) {
                        prev_buf.push_back(req.tokens[static_cast<std::size_t>(k)]);
                    }
                } else {
                    for (int k = global_off - 8; k < global_off; ++k) {
                        prev_buf.push_back(req.tokens[static_cast<std::size_t>(k)]);
                    }
                }

                const bool skip_ffn =
                    (l == last_kv_src && l + 1 < num_layers && global_off + n <= next_gb.warm_start);

                nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                          stream_.get());
                ForwardArgs fargs{};
                fargs.tokens = n;
                fargs.pos_base = req.start_pos + global_off;
                fargs.start_layer = l;
                fargs.end_layer = l + 1;
                fargs.do_embed = false;
                fargs.do_head = false;
                fargs.skip_ffn = skip_ffn;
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
                    static_cast<std::size_t>(off) * static_cast<std::size_t>(std::max(1, mask_stride));
                fargs.ext_l20_block_mask_stride = mask_stride;
                fargs.host_tokens =
                    req.tokens.subspan(static_cast<std::size_t>(global_off), static_cast<std::size_t>(n));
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
                    auto& src = state_->kv_sources[static_cast<std::size_t>(kv_src_idx)];
                    CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &src.compress_len,
                                               sizeof(int32_t), cudaMemcpyHostToDevice,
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

        if (is_last_sb) {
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
            nn::Tensor<float> logits_t{static_cast<float*>(state_->logits_dev.data()), 1,
                                       cfg.vocab_size};
            head.forward(ch, norm_in, logits_t);
        }

        res.processed_tokens = sb_off + sb_n;
    }

    const int keep_from = std::max(0, total - 8);
    if (total >= 8) state_->recent_tokens.clear();
    for (int i = keep_from; i < total; ++i) {
        state_->recent_tokens.push_back(req.tokens[static_cast<std::size_t>(i)]);
        if (state_->recent_tokens.size() > 8u) {
            state_->recent_tokens.erase(state_->recent_tokens.begin());
        }
    }
    state_->pos = req.start_pos + total;
    res.last_logits_dev = static_cast<const float*>(state_->logits_dev.data());
    return res;
}

PrefillResult DeepSeekRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    ensure_state();
    PrefillResult res{};
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return res;
    if (req.start_pos == 0) state_->reset(stream_.get());

    const int hidden = weights_->cfg.hidden;
    const int full_end = req.start_pos + total;
    std::vector<EncodedImageSlice> img_embs;
    if (!req.images.empty()) {
        SEPPIA_CHECK(has_vision(), "deepseek::prefill: prompt contains images but vision is disabled");
        img_embs.reserve(req.images.size());
        for (const auto& img : req.images) {
            const int est_rows = k_vision_grid.tokens(img.height_px, img.width_px);
            if (img.token_pos + est_rows <= req.start_pos || img.token_pos >= full_end) {
                continue;
            }
            cuda::DeviceBuffer enc =
                vision_->encode(img.rgb->data(), img.height_px, img.width_px);
            const int img_rows =
                static_cast<int>(enc.bytes() / (static_cast<std::size_t>(hidden) * sizeof(uint16_t)));
            img_embs.push_back(
                EncodedImageSlice{img.token_pos, img.token_pos + img_rows, std::move(enc)});
        }
    }

    if (weights_->has_offloaded_experts && total >= 512 && !req.record_taps) {
        return prefill_layer_major(req, img_embs);
    }

    const int tail_start = std::max(0, total - k_prompt_skip_tail_tokens);
    cuda::DeviceBuffer chunk_toks(static_cast<std::size_t>(k_prefill_chunk_tokens) *
                                  sizeof(int32_t));
    cuda::DeviceBuffer chunk_mask(static_cast<std::size_t>(k_prefill_chunk_tokens));
    cuda::DeviceBuffer chunk_emb(static_cast<std::size_t>(k_prefill_chunk_tokens) * hidden *
                                 sizeof(__nv_bfloat16));
    cuda::DeviceBuffer chunk_taps(static_cast<std::size_t>(k_prefill_chunk_tokens) * 3u * hidden *
                                  sizeof(__nv_bfloat16));

    for (int off = 0; off < total; off += k_prefill_chunk_tokens) {
        if (req.cancel.is_requested()) {
            res.cancelled = true;
            return res;
        }
        const int n = std::min(k_prefill_chunk_tokens, total - off);
        const bool is_last_chunk = (off + n == total);
        const bool skip_chunk =
            cfg_.allow_prompt_skip && !req.record_taps && (off + n <= tail_start);

        std::span<const int32_t> tok_span = req.tokens.subspan(static_cast<std::size_t>(off),
                                                               static_cast<std::size_t>(n));
        std::vector<uint8_t> mask(static_cast<std::size_t>(n), 0u);
        std::vector<int32_t> safe_toks(static_cast<std::size_t>(n), 0);
        bool has_img_in_chunk = false;
        for (int i = 0; i < n; ++i) {
            const int32_t t = tok_span[static_cast<std::size_t>(i)];
            if (t < 0 || t == k_image_token_id) {
                mask[static_cast<std::size_t>(i)] = 1u;
                safe_toks[static_cast<std::size_t>(i)] = k_pad_token_id;
                has_img_in_chunk = true;
            } else {
                safe_toks[static_cast<std::size_t>(i)] = t;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_toks.data(), safe_toks.data(),
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(chunk_mask.data(), mask.data(), static_cast<std::size_t>(n),
                                   cudaMemcpyHostToDevice, stream_.get()));

        const __nv_bfloat16* emb_override = nullptr;
        if (has_img_in_chunk && !img_embs.empty()) {
            nn::Ctx c_emb = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
            nn::Embedding emb_op{.table = weights_->embed};
            emb_op.forward(c_emb, static_cast<const int32_t*>(chunk_toks.data()), n,
                           nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(chunk_emb.data()),
                                                     n, hidden});
            const int chunk_beg = req.start_pos + off;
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
            emb_override = static_cast<const __nv_bfloat16*>(chunk_emb.data());
        }

        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream_.get());
        ForwardArgs fargs{};
        fargs.tokens = n;
        fargs.pos_base = req.start_pos + off;
        fargs.tok_dev = static_cast<const int32_t*>(chunk_toks.data());
        fargs.embed_override_dev = emb_override;
        fargs.image_mask_dev = static_cast<const uint8_t*>(chunk_mask.data());
        fargs.host_tokens = tok_span;
        fargs.prev_tokens = state_->recent_tokens;
        fargs.record_taps = req.record_taps && drafter != nullptr;
        fargs.compute_logits = is_last_chunk;
        fargs.allow_prompt_skip = skip_chunk;
        fargs.update_cache = true;
        fargs.taps_out_dev = static_cast<__nv_bfloat16*>(chunk_taps.data());
        fargs.logits_out_dev = is_last_chunk ? static_cast<float*>(state_->logits_dev.data())
                                             : nullptr;

        cuda::DeviceBuffer chunk_logits;
        if (is_last_chunk && n > 8) {
            chunk_logits = cuda::DeviceBuffer(static_cast<std::size_t>(n) *
                                              weights_->cfg.vocab_size * sizeof(float));
            fargs.logits_out_dev = static_cast<float*>(chunk_logits.data());
        }

        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths, fargs);
        for (auto& src : state_->kv_sources) {
            CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), &src.compress_len,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream_.get()));
        }

        if (is_last_chunk && n > 1) {
            const float* last_row = fargs.logits_out_dev +
                                    static_cast<std::size_t>(n - 1) * weights_->cfg.vocab_size;
            CUDA_CHECK(cudaMemcpyAsync(
                state_->logits_dev.data(), last_row,
                static_cast<std::size_t>(weights_->cfg.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_.get()));
        }

        if (drafter != nullptr && req.record_taps) {
            drafter->note_prompt(tok_span, reinterpret_cast<const uint16_t*>(chunk_taps.data()),
                                 req.start_pos + off, stream_.get());
        }

        for (int32_t t : tok_span) {
            state_->recent_tokens.push_back(t);
            if (state_->recent_tokens.size() > 8u) {
                state_->recent_tokens.erase(state_->recent_tokens.begin());
            }
        }
        state_->pos = req.start_pos + off + n;
        res.processed_tokens = off + n;
    }

    res.last_logits_dev = static_cast<const float*>(state_->logits_dev.data());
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

    spec_buf_dev_ = cuda::Arena(db);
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
    if (auto pinned = cuda::try_pin(hb, cuda::k_default_pin_headroom_bytes, nullptr,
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
        nn::Ctx c =
            nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), s);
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
            rem_gen = std::min(rem_gen, static_cast<int>(sampling.forced.size()) -
                                            stats.generated_tokens);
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
                    stats.finish = finish_reason_of(hit_cancel_f, pf.hit_stop, hit_len_f, hit_ctx_f);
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
            const bool may_act =
                constraint != nullptr && constraint->may_activate_within(n_draft);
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

        state_->save_draft_checkpoint(pos, m, s);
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
            state_->rollback_draft_checkpoint(pos, m, round_len, s);
            for (int i = 0; i < round_len; ++i) {
                state_->recent_tokens.push_back(verify_toks[static_cast<std::size_t>(i)]);
                if (state_->recent_tokens.size() > 8u) {
                    state_->recent_tokens.erase(state_->recent_tokens.begin());
                }
            }
        } else {
            state_->draft_ckpt.active = false;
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
        if (hook != nullptr && hook->after_round) {
            (void)hook->after_round(pos, emit_span);
        }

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
    if (state_) state_->clear_graphs();
    weights_->sleep_to_ram(stream_.get());
    return true;
}

bool DeepSeekRuntime::wake_from_ram() {
    weights_->wake_from_ram(stream_.get());
    if (state_) state_->clear_graphs();
    return true;
}

void DeepSeekRuntime::clear_caches() {
    if (state_) {
        state_->clear_graphs();
        state_->reset(stream_.get());
    }
}

KvMemoryStats DeepSeekRuntime::kv_memory_stats() const noexcept {
    std::size_t total = 0;
    if (state_) {
        for (const auto& r : state_->window_rings) total += r.bytes();
        for (const auto& s : state_->kv_sources) {
            total += s.compressed_kv.bytes() + s.indexer_k.bytes();
        }
    }
    return KvMemoryStats{total, total};
}

void register_family() {
    register_factory(ArchFamily::deepseek, &make_runtime);
}

}  // namespace seppia::models::deepseek
