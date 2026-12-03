#include "draft/cuda/dspark.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "draft/host/shared.h"
#include "draft/host/suffix.h"
#include "seppia/draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace seppia::draft {
namespace {

namespace kd = kernels::draft;

class SuffixDrafter final : public Drafter {
  public:
    SuffixDrafter(const Settings& settings, int max_ctx_tokens, Stream stream)
        : max_tokens_(std::clamp(settings.max_tokens, 1, kd::k_gamma)),
          suffix_(std::max(max_ctx_tokens, k_suffix_hist_cap)),
          buf_dev_(static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t)),
          upload_done_(cuda::Event::create(cudaEventDisableTiming)),
          last_stream_(stream) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        const std::size_t stage_bytes = static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t);
        stage_pinned_ = cuda::try_pin(stage_bytes);
        if (!stage_pinned_.has_value()) {
            stage_fallback_.resize(static_cast<std::size_t>(max_tokens_ + 1), 0);
            perf::state().note("suffix_pageable_stage",
                               "host RAM tight; suffix staging fell back to pageable RAM");
        }
        buf_dev_.zero_async(stream);

        uint64_t fp = math::fnv1a64("seppia.draft.suffix.v1");
        fp = math::hash_combine(fp, static_cast<uint64_t>(Kind::suffix));
        fp = math::hash_combine(fp, static_cast<uint64_t>(max_tokens_));
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    ~SuffixDrafter() noexcept override {
        if (upload_inflight_) upload_done_.sync_noexcept();
        cuda::drain_teardown(last_stream_);
    }

    Kind kind() const noexcept override { return Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    Proposal proposal_buffers() const noexcept override { return make_proposal(-1); }

    void reset(Stream stream) override {
        last_stream_ = stream;
        suffix_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        (void)taps_bf16_dev;
        last_stream_ = stream;
        suffix_.append(start_token_pos, tokens);
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        const int32_t safe = sanitize_token_id(anchor_token);
        suffix_.append(token_pos, std::span<const int32_t>(&safe, 1));
        return match_and_upload(stream);
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        (void)verified_tokens_dev;
        (void)verified_taps_bf16_dev;
        (void)temperature;
        (void)seed;
        last_stream_ = stream;
        SEPPIA_CHECK(!verified_tokens.empty(), "draft::suffix::advance: verified_tokens is empty");
        suffix_.append(first_verified_pos, verified_tokens);
        return match_and_upload(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        (void)accepted_tokens_dev;
        (void)verified_taps_bf16_dev;
        last_stream_ = stream;
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
    }

    void save_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        last_stream_ = stream;
        suffix_.restore_checkpoint();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }

    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        (void)ctx_tokens;
        last_stream_ = stream;
        suffix_.reset();
        suffix_.save_checkpoint();
    }

  private:
    Proposal make_proposal(int host_count) const noexcept {
        const auto* base = static_cast<const int32_t*>(buf_dev_.data());
        return Proposal{
            .mode = Mode::greedy_only,
            .tokens_dev = base,
            .logits_dev = nullptr,
            .confidences_dev = nullptr,
            .count_dev = base + max_tokens_,
            .logits_stride_elems = 0,
            .max_tokens = max_tokens_,
            .host_count = host_count,
        };
    }

    int32_t* stage_ptr() {
        if (upload_inflight_) {
            upload_done_.sync();
            upload_inflight_ = false;
        }
        return stage_pinned_.has_value()
                   ? reinterpret_cast<int32_t*>(stage_pinned_->data())
                   : stage_fallback_.data();
    }

    Proposal match_and_upload(Stream stream) {
        const SuffixMatch m = suffix_.lookup(max_tokens_);
        const int min_ml = m.from_corpus ? 5 : 3;
        if (m.count <= 0 || m.match_len < min_ml) return make_proposal(0);

        const int w8_ml = m.from_corpus ? 7 : 5;
        const int width_cap = m.match_len >= w8_ml ? max_tokens_ : std::min(max_tokens_, 3);
        const int n = std::min(m.count, width_cap);
        int32_t* stage = stage_ptr();
        for (int i = 0; i < max_tokens_; ++i) {
            stage[i] = i < n ? m.tokens[i] : 0;
        }
        stage[max_tokens_] = n;
        CUDA_CHECK(cudaMemcpyAsync(buf_dev_.data(), stage,
                                   static_cast<std::size_t>(max_tokens_ + 1) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        upload_done_.record(stream);
        upload_inflight_ = true;
        return make_proposal(-1);
    }

    int max_tokens_ = kd::k_gamma;
    uint64_t fingerprint_hash_ = 0;
    SuffixIndex suffix_;
    cuda::DeviceBuffer buf_dev_;
    std::optional<cuda::PinnedHost> stage_pinned_;
    std::vector<int32_t> stage_fallback_;
    cuda::Event upload_done_;
    bool upload_inflight_ = false;
    Stream last_stream_ = nullptr;
};

class HybridDrafter final : public DeviceDrafter {
  public:
    HybridDrafter(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                  const std::filesystem::path& model_path, const SharedWeights& shared_weights,
                  int max_ctx_tokens, Stream stream)
        : dspark_(settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens,
                  stream, true),
          suffix_(std::max(max_ctx_tokens, k_suffix_hist_cap)) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp =
            math::hash_combine(dspark_.fingerprint_hash(), static_cast<uint64_t>(Kind::hybrid));
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    Kind kind() const noexcept override { return Kind::hybrid; }
    bool has_taps() const noexcept override { return dspark_.has_taps(); }
    int max_tokens() const noexcept override { return dspark_.max_tokens(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    Proposal proposal_buffers() const noexcept override { return dspark_.proposal_buffers(); }

    void reset(Stream stream) override {
        dspark_.reset(stream);
        suffix_.reset();
        last_grafted_ = false;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        suffix_.append(start_token_pos, tokens);
        dspark_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        last_temperature_ = temperature;
        const int32_t safe = sanitize_token_id(anchor_token);
        suffix_.append(token_pos, std::span<const int32_t>(&safe, 1));
        Proposal prop = dspark_.propose(anchor_token, token_pos, temperature, seed, stream);
        maybe_graft(stream);
        return prop;
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        last_temperature_ = temperature;
        suffix_.append(first_verified_pos, verified_tokens);
        Proposal prop = dspark_.advance(verified_tokens, verified_tokens_dev,
                                        verified_taps_bf16_dev, first_verified_pos, temperature,
                                        seed, stream);
        maybe_graft(stream);
        return prop;
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        last_grafted_ = false;
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
        dspark_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                             first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        dspark_.save_checkpoint(stream);
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        dspark_.restore_checkpoint(stream);
        suffix_.restore_checkpoint();
        last_grafted_ = false;
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return dspark_.checkpoint_read_spans();
    }
    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return dspark_.checkpoint_write_spans();
    }
    std::span<const int32_t> context_tokens() const noexcept override {
        return dspark_.context_tokens();
    }

    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        dspark_.adopt_checkpoint(ctx_tokens, stream);
        suffix_.reset();
        suffix_.save_checkpoint();
        last_grafted_ = false;
    }

    const kd::TreeProposal* tree_proposal_dev() const noexcept override {
        return dspark_.tree_proposal_dev();
    }
    bool tree_enabled_at(int pos) const noexcept override {
        return last_grafted_ || dspark_.tree_enabled_at(pos);
    }
    bool has_round_binding(const kd::RoundInputs& in) const noexcept override {
        return dspark_.has_round_binding(in);
    }
    void bind_round(const kd::RoundInputs& in, Stream stream) override {
        dspark_.bind_round(in, stream);
    }
    Proposal advance_device(int round_start_pos, Stream stream) override {
        return dspark_.advance_device(round_start_pos, stream);
    }
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                           Stream stream) override {
        const int first_pos = dspark_.length() + 1;
        dspark_.finish_overlapped(tokens, committed_rows, stream);
        last_grafted_ = false;
        if (!tokens.empty()) {
            suffix_.append(first_pos, tokens);
            if (static_cast<int>(tokens.size()) == committed_rows) maybe_graft(stream);
        }
    }

  private:
    void maybe_graft(Stream stream) {
        last_grafted_ = false;
        if (last_temperature_ > 0.0f) return;
        const SuffixMatch m = suffix_.lookup(dspark_.max_tokens());
        const bool strong = m.from_corpus ? (m.match_len >= 8) : (m.match_len >= 7);
        if (m.count <= 0 || !strong) return;

        kd::SuffixGraft sg{};
        sg.count = std::min(m.count, kd::k_gamma);
        sg.match_len = m.match_len;
        sg.strong_upgrade = 1;
        for (int i = 0; i < sg.count; ++i) sg.tokens[i] = m.tokens[i];
        last_grafted_ = true;
        kd::tree_graft_suffix(dspark_.mutable_tree_proposal_dev(), sg, stream,
                              dspark_.pdl_enabled());
    }

    Dspark dspark_;
    SuffixIndex suffix_;
    uint64_t fingerprint_hash_ = 0;
    float last_temperature_ = 0.0f;
    bool last_grafted_ = false;
};

}  // namespace

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: DSpark requires shared target weights");
            return std::make_unique<Dspark>(settings, facts, use_cuda_graphs, model_path,
                                            *shared_weights, max_ctx_tokens, stream);
        case Kind::suffix:
            return std::make_unique<SuffixDrafter>(settings, max_ctx_tokens, stream);
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: hybrid requires shared target weights");
            return std::make_unique<HybridDrafter>(settings, facts, use_cuda_graphs, model_path,
                                                   *shared_weights, max_ctx_tokens, stream);
    }
    throw std::invalid_argument("draft::make: unknown drafter kind");
}

}  // namespace seppia::draft
