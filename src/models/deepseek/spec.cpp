#include "models/deepseek/internal.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/head/head.h"
#include "spec/verify.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace seppia::models::deepseek {

class DeepseekVerify final : public spec::VerifyModel {
  public:
    explicit DeepseekVerify(Model& model) noexcept : m_(model) {}

    spec::VerifyMode mode(const Sampling&, bool, const draft::Drafter&, int, int) override {
        return spec::VerifyMode{
            .caps = spec::VerifyCaps::none,
            .allow_branching_tree = false,
            .prepared_wide_rows = 5,
        };
    }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        draft::Drafter&) override {
        return m_.spec_verify_step(req);
    }

    void commit_or_rollback(const spec::StateCommit& sc) override {
        if (sc.keep_rows < sc.verified_rows) {
            m_.state_->rollback_draft_checkpoint(0, sc.round_pos, sc.verified_rows, sc.keep_rows,
                                                 m_.stream_.get());
            auto& recent = m_.state_->slot_recent_tokens[0];
            for (int32_t tok : sc.batch_tokens) {
                recent.push_back(tok);
                if (recent.size() > 8u) recent.erase(recent.begin());
            }
        } else {
            m_.state_->draft_ckpts[0].active = false;
        }
    }

  private:
    Model& m_;
};

std::unique_ptr<draft::Drafter> Model::make_native_drafter(draft::Kind kind,
                                                           const draft::Settings& settings,
                                                           int max_ctx_tokens) {
    if (kind != draft::Kind::dspark && kind != draft::Kind::hybrid) return nullptr;
    const auto path = settings.weights_path.value_or(cfg_.model_path);
    auto dw = load_dspark_weights(path, weights_->cfg, settings, cfg_.facts, stream_.get());
    if (kind == draft::Kind::hybrid) {
        return make_hybrid_dspark(std::move(dw), shared_drafter_weights(), settings, cfg_.facts,
                                  cfg_.profile.precision.paths, max_ctx_tokens, stream_.get());
    }
    return std::make_unique<Dspark>(std::move(dw), shared_drafter_weights(), settings, cfg_.facts,
                                    cfg_.profile.precision.paths, stream_.get());
}

void Model::ensure_spec_buffers() {
    if (spec_out_tokens_host_ != nullptr) return;
    const int vocab = weights_->cfg.vocab_size;
    constexpr int k_max_rows = 8;
    constexpr std::size_t k_align = 256;
    const int bm_words = seppia::kernels::head::bitmask_words(vocab);
    const int bm_stride = seppia::kernels::head::bitmask_stride_words(vocab);
    const std::size_t bm_bytes = static_cast<std::size_t>(k_max_rows) *
                                 static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);

    spec_buf_dev_.resize(math::align_up(bm_bytes, k_align), stream_.get());
    bitmask_buf_.dev_words = static_cast<uint32_t*>(spec_buf_dev_.data());
    bitmask_buf_.words = bm_words;
    bitmask_buf_.stride_words = bm_stride;

    std::size_t hb = 0;
    auto add_h = [&](std::size_t n) {
        hb = math::align_up(hb, k_align);
        const std::size_t off = hb;
        hb += n;
        return off;
    };
    const std::size_t h_bm = add_h(bm_bytes);
    const std::size_t h_out_toks = add_h(static_cast<std::size_t>(k_max_rows) * sizeof(int32_t));
    const std::size_t h_out_acc = add_h(sizeof(int32_t));
    const std::size_t h_out_err = add_h(sizeof(SlotError));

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
    bitmask_buf_.host_words = reinterpret_cast<uint32_t*>(hbase + h_bm);
    spec_out_tokens_host_ = reinterpret_cast<int32_t*>(hbase + h_out_toks);
    spec_out_accepted_host_ = reinterpret_cast<int32_t*>(hbase + h_out_acc);
    spec_out_error_host_ = reinterpret_cast<SlotError*>(hbase + h_out_err);
}

spec::VerifyStepOutcome Model::spec_verify_step(const spec::VerifyStepRequest& req) {
    const int m = req.m;
    const int n_draft = std::max(0, m - 1);
    const int vocab = weights_->cfg.vocab_size;
    Stream s = stream_.get();

    state_->save_draft_checkpoint(0, req.pos, m, s);
    set_inputs(req.tokens, req.pos);
    auto* ver_logits = const_cast<float*>(run_step_impl(m, true, true));

    if (req.constrain_round && req.constraint != nullptr) {
        apply_batch_bitmask(bitmask_buf_, ver_logits, vocab, vocab, req.tokens.subspan(1),
                            req.constraint, s);
    }

    sampler_.ensure_spec_rows(vocab, std::max(1, state_->max_slots), m, s, 0.0f, 0,
                              [this] { step_graphs_.clear(stream_.get()); });

    const SlotInput si{
        .slot_id = 0,
        .token_id = req.tokens[0],
        .seq_tokens = req.pos,
        .draft_tokens = n_draft,
        .offset_rows = 0,
    };
    const SlotSampling ss{
        .params = req.sampling,
        .rng_seed = req.rng.seed,
        .rng_counter = req.rng.counter,
        .has_bitmask = false,
        .has_modifiers = req.has_modifiers,
    };
    BatchRequest breq{};
    breq.bucket_slots = 1;
    breq.active_slots = 1;
    breq.total_rows = m;
    breq.verify_bucket_rows = m;
    breq.slots = std::span<const SlotInput>(&si, 1);
    breq.sampling = std::span<const SlotSampling>(&ss, 1);
    if (n_draft > 0) breq.draft_token_ids = req.tokens.subspan(1);

    sampler_.stage_request(breq, s);
    sampler_.emit_apply_and_sample(ver_logits, vocab, breq, s, req.has_modifiers);

    CUDA_CHECK(cudaMemcpyAsync(spec_out_tokens_host_, sampler_.sampled_tokens_dev(),
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(spec_out_accepted_host_, sampler_.slot_accepted_tokens_dev(),
                               sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(spec_out_error_host_, sampler_.slot_errors_dev(),
                               sizeof(SlotError), cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    if (*spec_out_error_host_ != SlotError::none) throw std::runtime_error("invalid_logits");

    const int emitted_cnt = std::clamp(*spec_out_accepted_host_, 1, m);
    spec::VerifyStepOutcome out{};
    out.verified_rows = m;
    out.taps_dev = reinterpret_cast<const uint16_t*>(state_->taps_dev.data());
    if (req.path == spec::VerifyPath::forced) {
        if (!spec::match_forced_draft(req.tokens, n_draft, req.forced_tokens, req.generated_tokens,
                                      out)) {
            out.next_token = spec_out_tokens_host_[out.accepted];
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            out.emitted_filled = true;
        }
        return out;
    }
    out.accepted = emitted_cnt - 1;
    out.emitted_filled = true;
    for (int i = 0; i < emitted_cnt; ++i) {
        out.emitted[static_cast<std::size_t>(i)] = spec_out_tokens_host_[i];
    }
    out.next_token = spec_out_tokens_host_[out.accepted];
    if (req.sampling.temperature > 0.0f) {
        out.rng_counter_after = req.rng.counter + static_cast<uint64_t>(emitted_cnt);
    }
    return out;
}

SpecStats Model::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, SpecRoundSink* sink) {
    if (max_new_tokens <= 0 || first_logits_dev == nullptr) {
        return SpecStats{.finish = FinishReason::length};
    }
    ensure_state();
    ensure_spec_buffers();
    sampler_.ensure_spec_rows(weights_->cfg.vocab_size, std::max(1, state_->max_slots),
                              k_step_batch_tokens, stream_.get(), 0.0f, 0,
                              [this] { step_graphs_.clear(stream_.get()); });

    const spec::VerifyConfig cfg{
        .model = this,
        .sampler = &sampler_,
        .solo_draft_cost = &solo_draft_cost_,
        .taps_dev = state_ ? reinterpret_cast<const uint16_t*>(state_->taps_dev.data()) : nullptr,
        .slot0_pages =
            (state_ && !state_->slots.host_slot_pages.empty()) ? &state_->slots.host_slot_pages[0]
                                                               : nullptr,
        .stream = stream_.get(),
        .vocab_size = weights_->cfg.vocab_size,
        .max_ctx_tokens = max_ctx_,
        .logits_stride_elems = weights_->cfg.vocab_size,
        .max_decode_m = 5,
        .has_taps = drafter.has_taps(),
        .has_offloaded_experts = weights_->has_offloaded_experts,
        .use_decode_logits_for_m1 = true,
    };
    DeepseekVerify vm(*this);
    return spec::run_verify(vm, cfg, first_logits_dev, start_pos, max_new_tokens, sampling,
                            stop_ids, drafter, on_tokens, cancel, prompt_ids, sink,
                            &draft_host_io_);
}

}  // namespace seppia::models::deepseek
