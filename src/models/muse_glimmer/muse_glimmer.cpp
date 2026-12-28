#include "models/muse_glimmer/muse_glimmer.h"

#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/head/head.h"
#include "models/common/dflash2_config.h"
#include "models/common/hybrid.h"
#include "models/common/registry.h"
#include "models/common/spec/draft_io.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/vision.h"
#include "nn/embedding.h"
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
#include <vector>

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

int pick_solo_tree_nodes(const draft::Drafter& drafter) noexcept {
    const int budget = drafter.max_verify_nodes();
    const int cap = budget > 0 ? std::min(k_max_decode_m, budget) : k_max_decode_m;
    if (cap >= 16) return 16;
    if (cap >= 12) return 12;
    if (cap >= 8) return 8;
    return 0;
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

    const int pt = kernels::attn::k_kv_page_tokens;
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

image::GridSpec Model::vision_grid() const noexcept {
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
        kernels::attn::gqa_visit_bytes(kv_.format, ctx_tokens, arch_.kv_heads, arch_.head_dim);
    std::size_t total = full_b + swa_ring_slot_bytes(arch_);
    if (kv::is_sealed(kv_.format)) {
        total += static_cast<std::size_t>(arch_.num_full_layers()) *
                 (2u * kernels::attn::gqa_seal_sink_bytes(arch_.kv_heads, arch_.head_dim) +
                  2u * kernels::attn::gqa_seal_win_bytes(arch_.kv_heads, arch_.head_dim));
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

spec::VerifyStepOutcome Model::run_solo_verify_step(const spec::VerifyStepRequest& req) {
    Stream s = stream_.get();
    const int m = req.m;
    const int k_draft = m - 1;
    const int vocab = arch_.vocab_size;
    SEPPIA_CHECK(!kv::is_sealed(kv_.format) || m <= k_max_decode_m,
                 "muse_glimmer::run_solo_verify_step: sealed KV verify width exceeds k_max_decode_m");

    flush_pending_swa_if_needed(s);
    ensure_mapped_ctx(req.pos + m);
    if (req.is_wide) perf::state().record_wide_suffix(true);

    if (req.is_tree) {
        CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, req.tree_spec_dev, sizeof(kernels::TreeSpec),
                                   cudaMemcpyDeviceToDevice, s));
        set_inputs(req.tokens.first(1), req.pos);
        step_io_.in_host()->active_rows = m;
        stage_step_in(s);
        CUDA_CHECK(cudaMemcpyAsync(step_in_dev_->tokens, dev_tree_spec_->tokens,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, s));
    } else if (req.is_device_handoff) {
        set_inputs(req.tokens.first(1), req.pos);
        step_io_.in_host()->active_rows = m;
        stage_step_in(s);
        CUDA_CHECK(cudaMemcpyAsync(step_in_dev_->tokens + 1, req.dev_draft_tokens,
                                   static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, s));
    } else {
        set_inputs(req.tokens, req.pos);
        if (embed_on_host_) {
            nn::Ctx ec = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
            nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
                ec, req.tokens, nn::Tensor<__nv_bfloat16>{dev_embed_stage_, m, model_.hidden});
        }
        stage_step_in(s);
    }

    const int32_t* const bt = slot0_block_table();
    const int max_pages = bt != nullptr ? slots_.max_pages_per_slot : 0;
    const bool defer_swa = (m > 1);
    const bool fast_greedy = (req.sampling.temperature <= 0.0f) && !req.has_modifiers &&
                             !req.constrain_round && !req.is_forced && pruned_unembed_.ready;
    const HeadPath head_path =
        (req.is_tree || fast_greedy) ? HeadPath::pruned_argmax : HeadPath::dense_logits;
    const uint8_t flags =
        (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
        (defer_swa ? static_cast<uint8_t>(k_step_defer_swa | k_step_swa_staged) : uint8_t{0}) |
        (req.record_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
        (req.is_tree ? static_cast<uint8_t>(k_step_tree_verify) : uint8_t{0});
    const model::StepKey key = make_step_key(
        m, 1, head_path, m > 1 ? model::StepKind::wide_verify : model::StepKind::linear_decode,
        flags);
    const LmHeadEmitArgs head_args{
        .path = head_path,
        .top_k = 1,
        .pruned = pruned_unembed_.ready ? &pruned_unembed_ : nullptr,
        .logits_dev = dev_logits_,
        .solo_ids_out = dev_argmax_,
    };

    const uint64_t captures_before = step_graph_captures_;
    (void)run_or_replay_step(key, true, [&](nn::Ctx& c) {
        forward_step(c, flags, m, req.pos, step_in_dev_->pos, step_in_dev_->tokens,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false, defer_swa, bt,
                     max_pages, false, false, head_args, dev_y_final_, 0,
                     req.record_taps ? dev_taps_ : nullptr, req.is_tree ? dev_tree_spec_ : nullptr);
    });

    spec::VerifyStepOutcome out{};
    out.verified_rows = m;
    out.was_graph_capture = (step_graph_captures_ != captures_before);
    out.taps_dev = req.record_taps ? reinterpret_cast<const uint16_t*>(dev_taps_)
                                   : reinterpret_cast<const uint16_t*>(dev_y_final_);
    out.rng_counter_after = req.rng.counter;

    if (req.is_tree) {
        kernels::head::verify_accept_tree_greedy(dev_argmax_, dev_tree_spec_, dev_accept_,
                                                 dev_tree_commit_, dev_tree_emitted_, s);
        spec::commit_gqa_solo(make_gqa_commit_target(), static_cast<int64_t>(req.pos), nullptr, 0,
                              true, false, dev_tree_commit_, bt, max_pages, s);
        if (req.record_taps) {
            hybrid_ops::compact_rows_u16(reinterpret_cast<uint16_t*>(dev_taps_),
                                         num_taps_ * model_.hidden, dev_tree_commit_, s);
        }
        CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(host_tree_commit_pinned_, dev_tree_commit_,
                                   sizeof(kernels::TreeCommit), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(host_tree_emitted_pinned_, dev_tree_emitted_,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        out.accepted = std::clamp(host_accept_pinned_->accepted, 0, m - 1);
        out.next_token = host_accept_pinned_->next;
        out.commit = *host_tree_commit_pinned_;
        out.is_tree_actual = true;
        out.emitted_filled = true;
        for (int i = 0; i < out.accepted; ++i) {
            out.emitted[static_cast<std::size_t>(i)] = host_tree_emitted_pinned_[i];
        }
        out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
    } else if (fast_greedy) {
        if (k_draft == 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_out_token_pinned_, dev_argmax_, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            out.next_token = *host_out_token_pinned_;
        } else if (m > kernels::head::k_fast_max_rows) {
            CUDA_CHECK(cudaMemcpyAsync(host_out_token_pinned_, dev_argmax_,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            if (req.is_device_handoff) {
                CUDA_CHECK(cudaMemcpyAsync(host_batch_tokens_pinned_, req.dev_draft_tokens,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
            }
            cuda::sync_download(s);
            const int32_t* const drafts =
                req.is_device_handoff ? host_batch_tokens_pinned_ : (req.tokens.data() + 1);
            int acc = 0;
            while (acc < k_draft && host_out_token_pinned_[acc] == drafts[acc]) ++acc;
            out.accepted = acc;
            out.next_token = host_out_token_pinned_[acc];
            if (req.is_device_handoff) {
                out.emitted_filled = true;
                for (int i = 0; i < acc; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] = drafts[i];
                }
                out.emitted[static_cast<std::size_t>(acc)] = out.next_token;
            }
        } else {
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev =
                req.is_device_handoff ? req.dev_draft_tokens : (step_in_dev_->tokens + 1);
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            kernels::head::verify_accept_greedy(dev_argmax_, m, ver_prop, dev_accept_, s);
            CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            if (req.is_device_handoff) {
                CUDA_CHECK(cudaMemcpyAsync(host_batch_tokens_pinned_, req.dev_draft_tokens,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
            }
            cuda::sync_download(s);
            out.accepted = std::clamp(host_accept_pinned_->accepted, 0, k_draft);
            out.next_token = host_accept_pinned_->next;
            if (req.is_device_handoff) {
                out.emitted_filled = true;
                for (int i = 0; i < out.accepted; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] = host_batch_tokens_pinned_[i];
                }
                out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            }
        }
    } else if (req.is_forced) {
        out.next_token = req.forced_tokens[static_cast<std::size_t>(req.generated_tokens)];
    } else {
        SEPPIA_CHECK(static_cast<int>(req.tokens.size()) >= m,
                     "muse_glimmer::run_solo_verify_step: host tokens required for dense verify");
        const std::span<const int32_t> draft_span =
            k_draft > 0 ? req.tokens.subspan(1, static_cast<std::size_t>(k_draft))
                        : std::span<const int32_t>{};
        if (req.constraint != nullptr && req.constraint->is_active()) {
            const models::BitmaskBuf bm_buf{host_bitmask_pinned_, dev_bitmask_, bitmask_words_,
                                            bitmask_stride_words_};
            models::apply_batch_bitmask(bm_buf, dev_logits_, vocab, vocab, draft_span,
                                        req.constraint, s);
        }
        SlotInput si{};
        si.slot_id = 0;
        si.token_id = req.tokens[0];
        si.seq_tokens = req.pos;
        si.draft_tokens = k_draft;
        si.offset_rows = 0;
        SlotSampling ss{};
        ss.params = req.sampling;
        ss.params.softcap = 0.0f;
        ss.rng_seed = req.rng.seed;
        ss.rng_counter = req.rng.counter;
        ss.has_modifiers = req.has_modifiers;
        ss.has_gumbel_coupling = (req.sampling.temperature > 0.0f);
        BatchRequest vreq{};
        vreq.bucket_slots = 1;
        vreq.active_slots = 1;
        vreq.total_rows = m;
        vreq.verify_bucket_rows = k_draft > 0 ? m : 0;
        vreq.slots = std::span<const SlotInput>(&si, 1);
        vreq.sampling = std::span<const SlotSampling>(&ss, 1);
        vreq.draft_token_ids = draft_span;
        batch_sampler_.stage_request(vreq, s);
        batch_sampler_.emit_apply_and_sample(dev_logits_, vocab, vreq, s, req.has_modifiers);
        CUDA_CHECK(cudaMemcpyAsync(host_out_token_pinned_, batch_sampler_.sampled_tokens_dev(),
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(host_solo_accepted_pinned_,
                                   batch_sampler_.slot_accepted_tokens_dev(), sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(host_solo_error_pinned_, batch_sampler_.slot_errors_dev(),
                                   sizeof(SlotError), cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        if (*host_solo_error_pinned_ != SlotError::none) throw std::runtime_error("invalid_logits");
        const int emitted = std::clamp(*host_solo_accepted_pinned_, 1, m);
        out.accepted = emitted - 1;
        out.next_token = host_out_token_pinned_[out.accepted];
        if (req.sampling.temperature > 0.0f) {
            out.rng_counter_after = req.rng.counter + static_cast<uint64_t>(emitted);
        }
    }
    return out;
}

void Model::commit_solo_spec_state(const spec::StateCommit& sc) {
    Stream s = stream_.get();
    const bool defer_swa = (sc.verified_rows > 1);
    if (defer_swa) {
        pending_swa_.arm_solo(0, sc.tree_commit, static_cast<int64_t>(sc.round_pos));
        flush_pending_swa_if_needed(s);
    }
    if ((defer_swa || sc.is_tree) && kv::is_sealed(kv_.format) && kv_.num_layers > 0) {
        const int32_t* const bt = slot0_block_table();
        spec::commit_gqa_solo(make_gqa_commit_target(), static_cast<int64_t>(sc.round_pos),
                              step_in_dev_->pos, sc.keep_rows, false, true, nullptr, bt,
                              bt != nullptr ? slots_.max_pages_per_slot : 0, s);
    }
}

SpecStats Model::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                 const Sampling& sampling, std::span<const int32_t> stop_ids,
                                 draft::Drafter& drafter,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 CancelToken cancel, std::span<const int32_t> prompt_ids,
                                 const SpecRoundHook* hook) {
    const bool is_nvfp4 =
        !blocks_.empty() && blocks_[0].mlp.fc2.w.format == weights::QuantFormat::nvfp4;
    const int max_wide_rows =
        kv::is_sealed(kv_.format)
            ? k_max_decode_m
            : ((!is_nvfp4 || cfg_.facts.has_block_scaled_mma || cfg_.facts.has_fp8)
                   ? k_max_step_rows
                   : 64);

    spec::Target target{};
    target.self = this;
    target.stream = stream_.get();
    target.vocab_size = arch_.vocab_size;
    target.max_ctx_tokens = kv_.max_ctx;
    target.max_decode_m = k_max_decode_m;
    target.max_wide_rows = max_wide_rows;
    target.max_tree_nodes = pick_solo_tree_nodes(drafter);
    target.has_taps = (num_taps_ > 0 && dev_taps_ != nullptr);
    target.seal_wide_ready = !kv::is_sealed(kv_.format);
    target.tree_temp_greedy = 1.0f;
    target.tree_temp_sampled = 0.0f;
    target.tree_depth_decay = 1.0f;
    target.tree_max_width = 4;
    spec::bind_sampler_slot0(target, batch_sampler_, model_.vocab_size);

    target.verify_caps = [](void* self, const Sampling& s, bool has_modifiers,
                            const draft::Drafter& d) noexcept -> spec::VerifyCaps {
        auto* m = static_cast<Model*>(self);
        const bool fast_greedy = (s.temperature <= 0.0f) && !has_modifiers && s.forced.empty() &&
                                 m->pruned_unembed_.ready;
        spec::VerifyCaps caps = spec::VerifyCaps::none;
        if (!fast_greedy) return caps;
        if (!kv::is_sealed(m->kv_.format)) caps = caps | spec::VerifyCaps::wide_linear_verify;
        if (!m->embed_on_host_) caps = caps | spec::VerifyCaps::device_draft_handoff;
        const bool use_taps = (m->num_taps_ > 0 && m->dev_taps_ != nullptr);
        if (use_taps && d.supports_tree_mode() && pick_solo_tree_nodes(d) >= 8 &&
            !m->embed_on_host_ && m->dev_tree_spec_ != nullptr && m->dev_tree_commit_ != nullptr &&
            m->dev_tree_emitted_ != nullptr) {
            caps = caps | spec::VerifyCaps::tree_greedy;
        }
        return caps;
    };
    target.prefill_forced = [](void* self, std::span<const int32_t> feed_tokens, int pos0,
                               bool record_taps, bool wants_logits, CancelToken tok_cancel,
                               draft::Drafter* d) -> PrefillResult {
        auto* m = static_cast<Model*>(self);
        m->flush_pending_swa_if_needed(m->stream_.get());
        std::vector<int32_t> pages_copy;
        if (m->batch_pool_initialized_ && !m->slots_.host_slot_pages.empty()) {
            pages_copy = m->slots_.host_slot_pages[0];
        }
        return m->prefill(PrefillRequest{.tokens = feed_tokens,
                                         .start_pos = pos0,
                                         .record_taps = record_taps,
                                         .cancel = tok_cancel,
                                         .slot_id = 0,
                                         .page_ids = pages_copy,
                                         .total_seq_tokens =
                                             pos0 + static_cast<int>(feed_tokens.size()),
                                         .wants_logits = wants_logits},
                          d);
    };
    target.verify_step = [](void* self, const spec::VerifyStepRequest& req,
                            draft::Drafter&) -> spec::VerifyStepOutcome {
        return static_cast<Model*>(self)->run_solo_verify_step(req);
    };
    target.commit_or_rollback = [](void* self, const spec::StateCommit& sc) {
        static_cast<Model*>(self)->commit_solo_spec_state(sc);
    };
    target.download_draft = [](void* self, const draft::Proposal& prop, int max_tokens,
                               std::span<int32_t> out_tokens) -> int {
        auto* m = static_cast<Model*>(self);
        int32_t host_count_tmp = 0;
        return models::download_draft_tokens(prop, max_tokens, &host_count_tmp, out_tokens.data(),
                                             m->stream_.get());
    };
    target.taps_dev = [](void* self) noexcept -> const uint16_t* {
        auto* m = static_cast<Model*>(self);
        return (m->num_taps_ > 0 && m->dev_taps_ != nullptr)
                   ? reinterpret_cast<const uint16_t*>(m->dev_taps_)
                   : reinterpret_cast<const uint16_t*>(m->dev_y_final_);
    };
    target.live_max_ctx_tokens = [](void* self) noexcept -> int {
        return static_cast<Model*>(self)->kv_.max_ctx;
    };
    target.solo_draft_cost = [](void* self) noexcept -> draft::DraftCostModel* {
        return &static_cast<Model*>(self)->solo_draft_cost_;
    };
    target.update_slot0_pos = [](void* self, int pos) noexcept {
        auto* m = static_cast<Model*>(self);
        m->cur_pos_ = pos;
        if (!m->slots_.host_slot_pos.empty()) m->slots_.host_slot_pos[0] = pos;
    };

    return spec::Verify::run(target, first_logits_dev, start_pos, max_new_tokens, sampling,
                             stop_ids, drafter, on_tokens, cancel, prompt_ids, hook);
}

}  // namespace seppia::models::muse_glimmer
