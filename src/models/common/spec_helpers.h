#pragma once

#include "core/host/math.h"
#include "kernels/head/head.h"
#include "models/common/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    return p;
}

constexpr FinishReason finish_reason_of(bool cancel, bool stop, bool len) noexcept {
    return cancel ? FinishReason::cancelled
           : stop ? FinishReason::stop
           : len  ? FinishReason::length
                  : FinishReason::ctx_limit;
}

template <class Inner, class Base = draft::Drafter>
class SuffixHybridMixin : public Base {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return inner_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return inner_.max_tokens(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    void reset(Stream stream) override {
        inner_.reset(stream);
        suffix_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        if (!tokens.empty()) suffix_.append(start_token_pos, tokens);
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
        inner_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        inner_.save_checkpoint(stream);
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        inner_.restore_checkpoint(stream);
        suffix_.restore_checkpoint();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_.checkpoint_read_spans();
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_.checkpoint_write_spans();
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_.context_tokens();
    }

    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        inner_.adopt_checkpoint(ctx_tokens, stream);
        suffix_.reset();
        suffix_.save_checkpoint();
    }

  protected:
    template <class... Args>
    SuffixHybridMixin(std::string_view fp_tag, const draft::Settings& settings, int max_ctx_tokens,
                      int32_t placeholder_id, Args&&... inner_args)
        : inner_(std::forward<Args>(inner_args)...),
          suffix_(std::max(max_ctx_tokens, draft::k_suffix_hist_cap), placeholder_id),
          placeholder_id_(placeholder_id) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp = math::fnv1a64(fp_tag);
        fp = math::hash_combine(fp, inner_.fingerprint_hash());
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept {
        if (temperature > 0.0f) return std::nullopt;
        const draft::SuffixMatch m = suffix_.lookup(std::min(inner_.max_tokens(),
                                                             draft::k_suffix_max_tokens));
        if (m.is_strong()) return m;
        return std::nullopt;
    }

    Inner inner_;
    draft::SuffixIndex suffix_;
    int32_t placeholder_id_ = 0;
    uint64_t fingerprint_hash_ = 0;
};

}
