#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/control/spec.h"
#include "kernels/head/head.h"
#include "nn/embedding.h"
#include "spec/verify.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

int pick_solo_tree_nodes(const spec::Drafter* drafter, kv::Format kv_fmt) noexcept {
    if (drafter == nullptr) return 0;
    const int max_cap = max_solo_tree_nodes(kv_fmt);
    const int budget = drafter->caps().max_verify_nodes;
    const int cap = budget > 0 ? std::min(max_cap, budget) : max_cap;
    for (int i = static_cast<int>(k_solo_tree_widths.size()) - 1; i >= 0; --i) {
        if (cap >= k_solo_tree_widths[static_cast<std::size_t>(i)]) {
            return k_solo_tree_widths[static_cast<std::size_t>(i)];
        }
    }
    return 0;
}

}  // namespace

class MuseGlimmerVerify final : public models::ModelVerify {
  public:
    MuseGlimmerVerify(Model& model, const std::vector<int32_t>* slot0_pages,
                      const spec::Drafter* drafter) noexcept
        : models::ModelVerify(model, slot0_pages), m_(model), drafter_(drafter) {}

    spec::VerifyCaps caps(const Sampling& s, bool has_modifiers) const noexcept override {
        const bool fast_greedy = (s.temperature <= 0.0f) && !has_modifiers && s.forced.empty() &&
                                 m_.pruned_head_.ready;
        spec::VerifyCaps out = spec::VerifyCaps::none;
        if (fast_greedy) {
            if (!kv::is_sealed(m_.kv_.format)) out = out | spec::VerifyCaps::wide_linear_verify;
            if (!m_.embed_on_host_) out = out | spec::VerifyCaps::device_draft_handoff;
            const bool use_taps = (m_.num_taps_ > 0 && m_.dev_taps_ != nullptr);
            if (use_taps && drafter_ != nullptr && drafter_->caps().supports_tree &&
                pick_solo_tree_nodes(drafter_, m_.kv_.format) >= 8 && !m_.embed_on_host_ &&
                m_.dev_tree_spec_ != nullptr && m_.dev_tree_commit_ != nullptr &&
                m_.dev_tree_emitted_ != nullptr) {
                out = out | spec::VerifyCaps::tree_greedy;
            }
        }
        return out;
    }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        spec::Drafter*) override {
        Stream s = m_.stream_.get();
        const int m = req.m;
        const int k_draft = m - 1;
        const int vocab = m_.arch_.vocab_size;
        SEPPIA_CHECK(
            !kv::is_sealed(m_.kv_.format) || m <= k_max_seal_verify_nodes,
            "muse_glimmer::verify_step: sealed KV verify width exceeds k_max_seal_verify_nodes");

        m_.flush_pending_swa_if_needed(s);
        m_.ensure_mapped_ctx(req.pos + m);
        const bool is_tree = spec::is_tree_path(req.path);
        const bool is_forced = (req.path == spec::VerifyPath::forced);
        if (req.path == spec::VerifyPath::wide) perf::state().record_wide_suffix(true);

        const bool is_device_handoff = (req.delivery == spec::DraftDelivery::device_handoff);
        const bool use_step_io = !is_device_handoff;
        if (is_tree) {
            CUDA_CHECK(cudaMemcpyAsync(m_.dev_tree_spec_, req.tree_spec_dev,
                                       sizeof(seppia::kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                       s));
            m_.set_inputs(req.tokens.first(1), req.pos);
            m_.step_io_.in_host()->active_rows = m;
        } else if (is_device_handoff) {
            m_.set_inputs(req.tokens.first(1), req.pos);
            m_.step_io_.in_host()->active_rows = m;
            m_.stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(m_.step_in_dev_->tokens + 1, req.dev_draft_tokens,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            m_.set_inputs(req.tokens, req.pos);
            if (m_.embed_on_host_) {
                nn::Ctx ec = nn::Ctx::over(m_.decode_scratch_.data(),
                                           m_.decode_scratch_.capacity_bytes(), s);
                nn::Embedding{m_.embed_, nullptr, &m_.paths(), m_.arch_.rms_norm_eps}.forward_host(
                    ec, req.tokens,
                    nn::Tensor<__nv_bfloat16>{m_.dev_embed_stage_, m, m_.model_.hidden});
            }
        }

        const int32_t* const bt = m_.slot0_block_table();
        const int max_pages = bt != nullptr ? m_.slots_.max_pages_per_slot : 0;
        const bool defer_swa = (m > 1);
        const bool fast_greedy = (req.sampling.temperature <= 0.0f) && !req.has_modifiers &&
                                 !req.constrain_round() && !is_forced &&
                                 m_.pruned_head_.ready;
        const nn::HeadSamplePath head_path = (is_tree || fast_greedy)
                                                 ? nn::HeadSamplePath::pruned_argmax
                                                 : nn::HeadSamplePath::dense_logits;
        SEPPIA_CHECK(head_path != nn::HeadSamplePath::dense_logits || m <= k_max_decode_m,
                     "muse_glimmer::verify_step: wide dense_logits exceeds dev_logits_ rows");
        const uint8_t flags = make_solo_step_flags(bt != nullptr, m_.edit_plan_.is_active(), m,
                                                   req.record_taps, is_tree,
                                                   is_device_handoff);
        const nn::StepKey key = m_.make_step_key(
            m, 1, head_path,
            m > 1 ? nn::StepKind::wide_verify : nn::StepKind::linear_decode, flags);
        const LmHeadEmitArgs head_args{
            .path = head_path,
            .top_k = 1,
            .pruned = m_.pruned_head_.ready ? &m_.pruned_head_ : nullptr,
            .logits_dev = m <= k_max_decode_m ? m_.dev_logits_ : nullptr,
            .solo_ids_out = m_.dev_argmax_,
        };
        const int32_t* const tok_dev =
            is_tree ? m_.dev_tree_spec_->tokens : m_.step_in_dev_->tokens;

        const uint64_t captures_before = m_.step_graph_captures_;
        const auto emit_verify = [&](nn::Ctx& c) {
            m_.forward_step(c, flags, m, req.pos, m_.step_in_dev_->pos, tok_dev,
                            m_.embed_on_host_ ? m_.dev_embed_stage_ : nullptr, nullptr, 1, false,
                            defer_swa, bt, max_pages, false, false, head_args, m_.dev_y_final_, 0,
                            req.record_taps ? m_.dev_taps_ : nullptr,
                            is_tree ? m_.dev_tree_spec_ : nullptr);
        };
        (void)m_.run_or_replay_step(key, true, use_step_io, emit_verify);

        spec::VerifyStepOutcome out{};
        out.verified_rows = m;
        out.was_graph_capture = (m_.step_graph_captures_ != captures_before);
        out.taps_dev = req.record_taps ? reinterpret_cast<const uint16_t*>(m_.dev_taps_)
                                       : reinterpret_cast<const uint16_t*>(m_.dev_y_final_);
        out.rng_counter_after = req.rng.counter;

        if (is_tree) {
            seppia::kernels::head::verify_accept_tree_greedy(
                m_.dev_argmax_, m_.dev_tree_spec_, m_.dev_accept_, m_.dev_tree_commit_,
                m_.dev_tree_emitted_, s);
            models::commit_gqa_solo(m_.make_gqa_commit_target(), static_cast<int64_t>(req.pos),
                                  nullptr, 0, true, false, m_.dev_tree_commit_, bt, max_pages, s);
            if (req.record_taps) {
                seppia::kernels::control::compact_rows_u16(
                    reinterpret_cast<uint16_t*>(m_.dev_taps_), m_.num_taps_ * m_.model_.hidden,
                    m_.dev_tree_commit_, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(m_.host_accept_pinned_, m_.dev_accept_,
                                       sizeof(seppia::kernels::head::Acceptance),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(m_.host_tree_commit_pinned_, m_.dev_tree_commit_,
                                       sizeof(seppia::kernels::TreeCommit), cudaMemcpyDeviceToHost,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(m_.host_tree_emitted_pinned_, m_.dev_tree_emitted_,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            out.accepted = std::clamp(m_.host_accept_pinned_->accepted, 0, m - 1);
            out.next_token = m_.host_accept_pinned_->next;
            out.commit = *m_.host_tree_commit_pinned_;
            out.is_tree_actual = true;
            out.emitted_filled = true;
            for (int i = 0; i < out.accepted; ++i) {
                out.emitted[static_cast<std::size_t>(i)] = m_.host_tree_emitted_pinned_[i];
            }
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
        } else if (fast_greedy) {
            if (k_draft == 0) {
                CUDA_CHECK(cudaMemcpyAsync(m_.host_out_token_pinned_, m_.dev_argmax_,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                out.next_token = *m_.host_out_token_pinned_;
            } else if (m > seppia::kernels::head::k_fast_max_rows) {
                CUDA_CHECK(cudaMemcpyAsync(m_.host_out_token_pinned_, m_.dev_argmax_,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                if (is_device_handoff) {
                    CUDA_CHECK(cudaMemcpyAsync(m_.host_batch_tokens_pinned_, req.dev_draft_tokens,
                                               static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                const int32_t* const drafts = is_device_handoff ? m_.host_batch_tokens_pinned_
                                                                : (req.tokens.data() + 1);
                int acc = 0;
                while (acc < k_draft && m_.host_out_token_pinned_[acc] == drafts[acc]) ++acc;
                out.accepted = acc;
                out.next_token = m_.host_out_token_pinned_[acc];
                if (is_device_handoff) {
                    out.emitted_filled = true;
                    for (int i = 0; i < acc; ++i) {
                        out.emitted[static_cast<std::size_t>(i)] = drafts[i];
                    }
                    out.emitted[static_cast<std::size_t>(acc)] = out.next_token;
                }
            } else {
                spec::Proposal ver_prop{};
                ver_prop.tokens_dev =
                    is_device_handoff ? req.dev_draft_tokens : (m_.step_in_dev_->tokens + 1);
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                seppia::kernels::head::verify_accept_greedy(m_.dev_argmax_, m, ver_prop,
                                                            m_.dev_accept_, s);
                CUDA_CHECK(cudaMemcpyAsync(m_.host_accept_pinned_, m_.dev_accept_,
                                           sizeof(seppia::kernels::head::Acceptance),
                                           cudaMemcpyDeviceToHost, s));
                if (is_device_handoff) {
                    CUDA_CHECK(cudaMemcpyAsync(m_.host_batch_tokens_pinned_, req.dev_draft_tokens,
                                               static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                out.accepted = std::clamp(m_.host_accept_pinned_->accepted, 0, k_draft);
                out.next_token = m_.host_accept_pinned_->next;
                if (is_device_handoff) {
                    out.emitted_filled = true;
                    for (int i = 0; i < out.accepted; ++i) {
                        out.emitted[static_cast<std::size_t>(i)] = m_.host_batch_tokens_pinned_[i];
                    }
                    out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
                }
            }
        } else {
            if (is_forced && spec::match_forced_draft(req.tokens, k_draft, req.forced_tokens,
                                                      req.generated_tokens, out)) {
                return out;
            }
            SEPPIA_CHECK(static_cast<int>(req.tokens.size()) >= m,
                         "muse_glimmer::verify_step: host tokens required for dense verify");
            m_.sampler_.ensure_spec_rows(
                vocab, m_.slots_.max_slots, m, s, 0.0f,
                seppia::kernels::head::pruned::k_max_top_k,
                [this] { m_.invalidate_step_graphs(); });
            seppia::kernels::head::SamplingParams sp_no_cap = req.sampling;
            sp_no_cap.softcap = 0.0f;
            const nn::BitmaskBuf bm_buf{m_.host_bitmask_pinned_, m_.dev_bitmask_,
                                        m_.bitmask_words_, m_.bitmask_stride_words_};
            const nn::SlotSampler::SoloVerifyOut res =
                m_.sampler_.verify_solo(nn::SlotSampler::SoloVerifyArgs{
                    .logits_dev = m_.dev_logits_,
                    .logits_stride_elems = vocab,
                    .pos = req.pos,
                    .rows = m,
                    .tokens = req.tokens,
                    .sampling = sp_no_cap,
                    .rng = req.rng,
                    .has_modifiers = req.has_modifiers,
                    .constraint = req.constraint,
                    .bitmask = bm_buf,
                    .stream = s,
                });
            if (is_forced) {
                out.next_token = res.emitted[static_cast<std::size_t>(out.accepted)];
                out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
                out.emitted_filled = true;
                return out;
            }
            out.accepted = res.accepted;
            out.next_token = res.next_token;
            out.rng_counter_after = res.rng_counter_after;
        }
        return out;
    }

    void commit_and_overlap(const spec::StateCommit& sc,
                            FunctionRef<void()> overlap_fn) override {
        Stream s = m_.stream_.get();
        const bool defer_swa = (sc.verified_rows > 1);
        if (defer_swa) {
            m_.pending_swa_.arm_solo(0, sc.tree_commit, static_cast<int64_t>(sc.round_pos));
            m_.flush_pending_swa_if_needed(s);
        }
        if ((defer_swa || spec::is_tree_path(sc.path)) && kv::is_sealed(m_.kv_.format) &&
            m_.kv_.num_layers > 0) {
            const int32_t* const bt = m_.slot0_block_table();
            models::commit_gqa_solo(m_.make_gqa_commit_target(), static_cast<int64_t>(sc.round_pos),
                                  m_.step_in_dev_->pos, sc.keep_rows, false, true, nullptr, bt,
                                  bt != nullptr ? m_.slots_.max_pages_per_slot : 0, s);
        }
        const int new_pos = sc.round_pos + sc.keep_rows;
        m_.cur_pos_ = new_pos;
        if (!m_.slots_.host_slot_pos.empty()) m_.slots_.host_slot_pos[0] = new_pos;
        if (overlap_fn) overlap_fn();
    }

  private:
    Model& m_;
    const spec::Drafter* drafter_ = nullptr;
};

spec::Stats Model::run_spec_decode(const SpecRequest& req,
                                   FunctionRef<bool(std::span<const int32_t>)> on_tokens) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer: init_batch_pool must be called first");
    SEPPIA_CHECK(req.drafter != nullptr || req.suffix != nullptr,
                 "muse_glimmer::run_spec_decode: null drafter and suffix");
    const bool is_nvfp4 =
        !blocks_.empty() && blocks_[0].mlp.fc2.w.format == weights::QuantFormat::nvfp4;
    const int max_wide_rows =
        kv::is_sealed(kv_.format)
            ? k_max_seal_verify_nodes
            : ((!is_nvfp4 || cfg_.facts.has_block_scaled_mma || cfg_.facts.has_fp8)
                   ? k_max_step_rows
                   : 64);

    sampler_.ensure_spec_rows(arch_.vocab_size, slots_.max_slots, k_max_decode_m, stream_.get(),
                              0.0f, seppia::kernels::head::pruned::k_max_top_k,
                              [this] { invalidate_step_graphs(); });

    const std::vector<int32_t>* slot0_pages = nullptr;
    if (batch_pool_initialized_ && !slots_.host_slot_pages.empty()) {
        slot0_pages = &slots_.host_slot_pages[0];
    }

    struct SessionScope {
        Model& rt;
        explicit SessionScope(Model& m) : rt(m) {
            rt.flush_pending_swa_if_needed(rt.stream_.get());
        }
        ~SessionScope() noexcept {
            try {
                rt.flush_pending_swa_if_needed(rt.stream_.get());
            } catch (...) {
                rt.pending_swa_.reset();
            }
        }
    } session(*this);

    const int solo_tree_nodes = pick_solo_tree_nodes(req.drafter, kv_.format);
    MuseGlimmerVerify verify(*this, slot0_pages, req.drafter);
    const spec::VerifyConfig cfg{
        .sampler = &sampler_,
        .budget = req.budget,
        .slot0_pos = !slots_.host_slot_pos.empty() ? &slots_.host_slot_pos[0] : nullptr,
        .cur_pos = &cur_pos_,
        .taps_dev = (num_taps_ > 0 && dev_taps_ != nullptr)
                        ? reinterpret_cast<const uint16_t*>(dev_taps_)
                        : reinterpret_cast<const uint16_t*>(dev_y_final_),
        .stream = stream_.get(),
        .vocab_size = arch_.vocab_size,
        .max_ctx_tokens = kv_.max_ctx,
        .max_decode_m = k_max_decode_m,
        .max_wide_rows = max_wide_rows,
        .max_tree_nodes = solo_tree_nodes,
        .evict_tree_nodes = (solo_tree_nodes > k_max_decode_m) ? k_max_decode_m : 0,
        .has_taps = (num_taps_ > 0 && dev_taps_ != nullptr),
        .seal_wide_ready = !kv::is_sealed(kv_.format),
        .tree_temp_greedy = 1.0f,
        .tree_temp_sampled = 0.0f,
        .tree_depth_decay = 1.0f,
        .tree_max_width = 4,
    };
    return spec::run_verify(verify, cfg, req.first_logits_dev, req.start_pos, req.max_new_tokens,
                            req.sampling, req.stop_ids, spec::Sources{req.drafter, req.suffix},
                            on_tokens, req.cancel, req.prompt_ids, req.sink, &draft_host_io_);
}

}  // namespace seppia::models::muse_glimmer
