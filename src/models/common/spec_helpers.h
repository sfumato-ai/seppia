#pragma once

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>
#include "models/common/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

inline int clip_constrained_draft(TokenConstraint* constraint,
                                  std::span<const int32_t> draft_tokens) {
    if (constraint == nullptr || draft_tokens.empty()) return static_cast<int>(draft_tokens.size());
    const int mark = constraint->checkpoint();
    int valid = 0;
    for (int32_t tok : draft_tokens) {
        if (!constraint->try_accept(tok)) break;
        ++valid;
    }
    constraint->rollback_to(mark);
    return valid;
}

struct BitmaskBuf {
    uint32_t* host_words = nullptr;
    uint32_t* dev_words = nullptr;
    int words = 0;
    int stride_words = 0;
};

inline bool fill_constrained_bitmasks(TokenConstraint* constraint,
                                      std::span<const int32_t> draft_tokens, uint32_t* host_dst,
                                      int words, int stride_words) {
    if (constraint == nullptr) return false;
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    SEPPIA_CHECK(rows <= 32, "fill_constrained_bitmasks: rows exceed 32");
    const int mark = constraint->checkpoint();
    bool any_masked = false;
    uint32_t unmasked_bits = 0u;
    for (int r = 0; r < rows; ++r) {
        uint32_t* row_dst = host_dst + static_cast<std::size_t>(r) * stride_words;
        if (constraint->is_active() && constraint->fill_bitmask(row_dst, words)) {
            any_masked = true;
        } else {
            unmasked_bits |= (uint32_t{1} << r);
        }
        if (r < static_cast<int>(draft_tokens.size())) {
            constraint->accept(draft_tokens[static_cast<std::size_t>(r)]);
        }
    }
    constraint->rollback_to(mark);
    if (!any_masked) return false;
    for (int r = 0; r < rows; ++r) {
        if ((unmasked_bits & (uint32_t{1} << r)) != 0u) {
            std::memset(host_dst + static_cast<std::size_t>(r) * stride_words, 0xFF,
                        static_cast<std::size_t>(words) * sizeof(uint32_t));
        }
    }
    return true;
}

inline const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                         float* dst_logits_dev, int vocab,
                                         int64_t logits_stride_elems,
                                         TokenConstraint* constraint, Stream stream) {
    if (constraint == nullptr || !constraint->is_active()) return logits_dev;
    if (!constraint->fill_bitmask(bm.host_words, bm.words)) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words,
                               static_cast<std::size_t>(bm.words) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(dst_logits_dev, bm.dev_words, 1, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
    return dst_logits_dev;
}

inline void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                                int64_t logits_stride_elems,
                                std::span<const int32_t> draft_tokens,
                                TokenConstraint* constraint, Stream stream) {
    if (!fill_constrained_bitmasks(constraint, draft_tokens, bm.host_words, bm.words,
                                   bm.stride_words)) {
        return;
    }
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(bm.stride_words) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words, bytes, cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(logits_dev, bm.dev_words, rows, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
}

inline int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream) {
    if (max_tokens <= 0 || prop.tokens_dev == nullptr) return 0;
    if (prop.host_count >= 0) {
        const int k = std::min(prop.host_count, max_tokens);
        if (k > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                                       static_cast<std::size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
        }
        return k;
    }
    if (prop.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_count_pinned, prop.count_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                               static_cast<std::size_t>(max_tokens) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int dev_k = prop.count_dev != nullptr ? *host_count_pinned : max_tokens;
    return std::clamp(dev_k, 0, max_tokens);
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
