#include "models/deepseek/internal.h"
#include "models/deepseek/dspark.h"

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

class DeepseekVerify final : public models::ModelVerify {
  public:
    DeepseekVerify(Model& model, const std::vector<int32_t>* slot0_pages) noexcept
        : models::ModelVerify(model, slot0_pages), m_(model) {}

    spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
        return spec::VerifyCaps::none;
    }

    bool allow_branching_tree(int) const noexcept override { return false; }

    int prepare_wide(int) override { return 5; }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        spec::Drafter*) override {
        return m_.spec_verify_step(req);
    }

    void commit_and_overlap(const spec::StateCommit& sc,
                            FunctionRef<void()> overlap_fn) override {
        if (sc.keep_rows < sc.verified_rows) {
            m_.state_->rollback_draft_checkpoint(0, sc.round_pos, sc.verified_rows, sc.keep_rows,
                                                 m_.stream_.get());
            push_recent_tokens(m_.state_->slot_recent_tokens[0], sc.batch_tokens);
        } else {
            m_.state_->draft_ckpts[0].active = false;
        }
        if (overlap_fn) overlap_fn();
    }

  private:
    Model& m_;
};

std::unique_ptr<spec::Drafter> Model::make_native_drafter(spec::Kind kind,
                                                           const spec::Settings& settings,
                                                           int /*max_ctx_tokens*/) {
    if (kind != spec::Kind::dspark && kind != spec::Kind::hybrid) return nullptr;
    const auto path = settings.weights_path.value_or(cfg_.model_path);
    auto dw = load_dspark_weights(path, weights_->cfg, settings, cfg_.facts, stream_.get());
    return std::make_unique<Dspark>(std::move(dw), shared_weights(), settings, cfg_.facts,
                                    cfg_.profile.precision.paths, stream_.get());
}

void Model::ensure_spec_buffers() {
    if (bitmask_buf_.host_words != nullptr) return;
    const int vocab = weights_->cfg.vocab_size;
    constexpr int k_max_rows = 8;
    constexpr std::size_t k_align = 256;
    const int bm_words = seppia::kernels::head::bitmask_words(vocab);
    const int bm_stride = seppia::kernels::head::bitmask_stride_words(vocab);
    const std::size_t bm_bytes = static_cast<std::size_t>(k_max_rows) *
                                 static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
    const std::size_t aligned_bytes = math::align_up(bm_bytes, k_align);

    spec_buf_dev_.resize(aligned_bytes, stream_.get());
    bitmask_buf_.dev_words = static_cast<uint32_t*>(spec_buf_dev_.data());
    bitmask_buf_.words = bm_words;
    bitmask_buf_.stride_words = bm_stride;

    std::byte* hbase = nullptr;
    if (auto pinned = cuda::try_pin(aligned_bytes, os::host_pin_headroom_bytes(), nullptr,
                                    "deepseek_spec_pageable")) {
        spec_buf_host_ = std::move(*pinned);
        hbase = static_cast<std::byte*>(spec_buf_host_.data());
    } else {
        perf::state().note("deepseek_spec_pageable",
                           "deepseek: spec staging fell back to pageable RAM");
        spec_buf_pageable_.resize(aligned_bytes);
        hbase = spec_buf_pageable_.data();
    }
    bitmask_buf_.host_words = reinterpret_cast<uint32_t*>(hbase);
}

spec::VerifyStepOutcome Model::spec_verify_step(const spec::VerifyStepRequest& req) {
    const int m = req.m;
    const int n_draft = std::max(0, m - 1);
    const int vocab = weights_->cfg.vocab_size;
    Stream s = stream_.get();

    state_->save_draft_checkpoint(0, req.pos, m, s);
    set_inputs(req.tokens, req.pos);
    auto* ver_logits = const_cast<float*>(run_step_impl(m, true, true));

    sampler_.ensure_spec_rows(vocab, std::max(1, state_->max_slots), m, s, 0.0f, 0,
                              [this] { step_graphs_.clear(stream_.get()); });

    const nn::SlotSampler::SoloVerifyOut res =
        sampler_.verify_solo(nn::SlotSampler::SoloVerifyArgs{
            .logits_dev = ver_logits,
            .logits_stride_elems = vocab,
            .pos = req.pos,
            .rows = m,
            .tokens = req.tokens,
            .sampling = req.sampling,
            .rng = req.rng,
            .has_modifiers = req.has_modifiers,
            .constraint = req.constrain_round() ? req.constraint : nullptr,
            .bitmask = bitmask_buf_,
            .stream = s,
        });

    spec::VerifyStepOutcome out{};
    out.verified_rows = m;
    out.taps_dev = reinterpret_cast<const uint16_t*>(state_->taps_dev.data());
    if (req.path == spec::VerifyPath::forced) {
        if (!spec::match_forced_draft(req.tokens, n_draft, req.forced_tokens, req.generated_tokens,
                                      out)) {
            out.next_token = res.emitted[static_cast<std::size_t>(out.accepted)];
            out.emitted[static_cast<std::size_t>(out.accepted)] = out.next_token;
            out.emitted_filled = true;
        }
        return out;
    }
    out.accepted = res.accepted;
    out.emitted_filled = true;
    for (int i = 0; i < res.emitted_count; ++i) {
        out.emitted[static_cast<std::size_t>(i)] = res.emitted[static_cast<std::size_t>(i)];
    }
    out.next_token = res.next_token;
    out.rng_counter_after = res.rng_counter_after;
    return out;
}

spec::Stats Model::run_spec_decode(const SpecRequest& req,
                                   FunctionRef<bool(std::span<const int32_t>)> on_tokens) {
    SEPPIA_CHECK(req.drafter != nullptr || req.suffix != nullptr,
                 "deepseek::run_spec_decode: null drafter and suffix");
    if (req.max_new_tokens <= 0 || req.first_logits_dev == nullptr) {
        return spec::Stats{.finish = FinishReason::length};
    }
    ensure_state();
    ensure_spec_buffers();
    sampler_.ensure_spec_rows(weights_->cfg.vocab_size, std::max(1, state_->max_slots),
                              k_step_batch_tokens, stream_.get(), 0.0f, 0,
                              [this] { step_graphs_.clear(stream_.get()); });

    const std::vector<int32_t>* slot0_pages =
        (state_ && !state_->slots.host_slot_pages.empty()) ? &state_->slots.host_slot_pages[0]
                                                           : nullptr;
    const spec::VerifyConfig cfg{
        .sampler = &sampler_,
        .budget = req.budget,
        .taps_dev = state_ ? reinterpret_cast<const uint16_t*>(state_->taps_dev.data()) : nullptr,
        .stream = stream_.get(),
        .vocab_size = weights_->cfg.vocab_size,
        .max_ctx_tokens = max_ctx_,
        .logits_stride_elems = weights_->cfg.vocab_size,
        .max_decode_m = 5,
        .has_taps = req.drafter != nullptr && req.drafter->caps().has_taps,
        .has_offloaded_experts = weights_->has_offloaded_experts,
        .use_decode_logits_for_m1 = true,
    };
    struct SessionScope {
        Model& rt;
        explicit SessionScope(Model& m) noexcept : rt(m) {}
        ~SessionScope() noexcept {
            if (rt.state_ && !rt.state_->draft_ckpts.empty()) {
                rt.state_->draft_ckpts[0].active = false;
            }
        }
    } session(*this);

    DeepseekVerify vm(*this, slot0_pages);
    return spec::run_verify(vm, cfg, req.first_logits_dev, req.start_pos, req.max_new_tokens,
                            req.sampling, req.stop_ids, spec::Sources{req.drafter, req.suffix},
                            on_tokens, req.cancel, req.prompt_ids, req.sink, &draft_host_io_);
}

}  // namespace seppia::models::deepseek
