#pragma once

#include "core/check.h"
#include "core/math.h"
#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/pinned_ring.h"
#include "cuda/stream.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "nn/logprob.h"
#include "seppia/sampling.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace seppia::nn {

struct BitmaskBuf {
    uint32_t* host_words = nullptr;
    uint32_t* dev_words = nullptr;
    int words = 0;
    int stride_words = 0;
};

bool fill_constrained_bitmasks(TokenConstraint* constraint, std::span<const int32_t> draft_tokens,
                               uint32_t* host_dst, int words, int stride_words);

const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                  float* dst_logits_dev, int vocab, int64_t logits_stride_elems,
                                  TokenConstraint* constraint, Stream stream);

void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                         int64_t logits_stride_elems, std::span<const int32_t> draft_tokens,
                         TokenConstraint* constraint, Stream stream);

struct SamplerGraphKey {
    HeadSamplePath head_path = HeadSamplePath::dense_logits;
    uint16_t pruned_top_k = 0;
    bool has_bitmask = false;
    bool has_modifiers = false;
    bool has_logprobs = false;
    bool has_gumbel = false;

    constexpr bool operator==(const SamplerGraphKey&) const noexcept = default;
};

constexpr StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == HeadSamplePath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == HeadSamplePath::pruned_topk) return StepHeadKind::pruned_topk;
    if (sk.head_path == HeadSamplePath::s8tc_q6k_topk ||
        sk.head_path == HeadSamplePath::exl3_gemv_topk ||
        sk.head_path == HeadSamplePath::gemv_topk) {
        return sk.pruned_top_k == 1 ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk;
    }
    return StepHeadKind::dense_logits;
}

class LogprobCapture {
  public:
    LogprobCapture() = default;
    ~LogprobCapture() noexcept = default;

    LogprobCapture(const LogprobCapture&) = delete;
    LogprobCapture& operator=(const LogprobCapture&) = delete;

    bool active() const noexcept { return active_; }

    bool init(int vocab, int k, int rows, int stride, std::string* error_out = nullptr);

    void capture(const float* logits_dev, cudaStream_t stream);

    std::span<const TokenLogprob> drain(std::span<const int32_t> tokens);

  private:
    int vocab_ = 0;
    int k_ = 0;
    int rows_ = 0;
    int stride_ = 0;
    bool active_ = false;
    cuda::PinnedRing<float> ring_;
    std::vector<std::size_t> pending_slots_;
    std::vector<TokenLogprob> stats_;
};

class SlotSampler {
  public:
    SlotSampler() = default;
    ~SlotSampler() noexcept;

    SlotSampler(const SlotSampler&) = delete;
    SlotSampler& operator=(const SlotSampler&) = delete;

    static std::size_t per_slot_state_bytes(int vocab_size) noexcept;
    static std::size_t per_verify_row_bytes(int vocab_size) noexcept;

    void init(int vocab_size, int max_slots, int max_rows, Stream stream,
              float default_softcap = 0.0f, int pruned_max_m = kernels::head::pruned::k_max_rows,
              int pruned_max_k = kernels::head::pruned::k_max_top_k);

    template <class ClearGraphsFn>
    bool ensure_spec_rows(int vocab_size, int max_slots, int needed_rows, Stream stream,
                          float default_softcap, int pruned_max_k, ClearGraphsFn&& clear_graphs) {
        const int want_slots = std::max(1, max_slots);
        const int want_rows = std::max(want_slots, needed_rows);
        if (is_initialized() && vocab_size_ == vocab_size && max_slots_ >= want_slots &&
            max_rows_ >= want_rows) {
            return false;
        }
        clear_graphs();
        grow_spec_rows(vocab_size, want_slots, want_rows, stream, default_softcap, pruned_max_k);
        return true;
    }

    bool is_initialized() const noexcept { return vocab_size_ > 0 && max_slots_ > 0; }
    int vocab_size() const noexcept { return vocab_size_; }
    int max_slots() const noexcept { return max_slots_; }
    int max_rows() const noexcept { return max_rows_; }
    int bitmask_words() const noexcept { return bitmask_words_; }
    int bitmask_stride_words() const noexcept { return bitmask_stride_words_; }

    const SlotInput* slot_inputs_dev() const noexcept { return dev_slot_inputs_; }
    int32_t* sampled_tokens_dev() const noexcept { return dev_sampled_tokens_; }
    int32_t* slot_accepted_tokens_dev() const noexcept { return dev_slot_accepted_tokens_; }
    SlotError* slot_errors_dev() const noexcept { return dev_slot_errors_; }
    kernels::SlotTreeCommit* slot_tree_commits_dev() const noexcept {
        return dev_slot_tree_commits_;
    }

    void reset_slot(int slot_id, Stream stream);
    void copy_slot(int dst_slot, int src_slot, Stream stream);
    void set_slot_modifiers(int slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_ids, Stream stream);
    bool slot_has_modifiers(int slot_id) const noexcept;

    SamplerGraphKey pick_graph_key(const BatchRequest& req, bool has_pruned,
                                   bool has_s8tc_q6k) const noexcept;

    void stage_request(const BatchRequest& req, Stream stream);
    void stage_prefill_slot(int32_t slot_id, int start_pos, int token_count, Stream stream);
    int32_t* draft_token_ids_dev_mut() const noexcept { return dev_draft_token_ids_; }
    const kernels::head::Workspace& head_workspace() const noexcept { return head_ws_; }

    void emit_apply_and_sample(float* logits_dev, int64_t logits_stride_elems,
                               const BatchRequest& req, Stream stream, bool has_modifiers = true,
                               const kernels::TreeSpec* slot_trees_dev = nullptr);

    void emit_sample_argmax(const int32_t* argmax_dev, const BatchRequest& req, Stream stream,
                            const kernels::TreeSpec* slot_trees_dev = nullptr);

    void emit_sample_topk(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                          const BatchRequest& req, Stream stream,
                          const kernels::TreeSpec* slot_trees_dev = nullptr);

    BatchOut download_and_commit(const BatchRequest& req, Stream stream,
                                 const float* logits_dev = nullptr,
                                 int64_t logits_stride_elems = 0);

    SlotSample sample_single_logits(int slot_id, const float* logits_dev,
                                    int64_t logits_stride_elems, const SlotSampling& sampling,
                                    const uint32_t* bitmask_host, int bitmask_stride_words,
                                    Stream stream);

    int32_t sample_solo_single(const float* logits_dev, int64_t logits_stride_elems,
                               const kernels::head::SamplingParams& sampling,
                               kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                               bool has_modifiers, Stream stream);

    struct SoloVerifyArgs {
        float* logits_dev = nullptr;
        int64_t logits_stride_elems = 0;
        int pos = 0;
        int rows = 1;
        std::span<const int32_t> tokens{};
        kernels::head::SamplingParams sampling{};
        kernels::head::SamplerRng rng{};
        bool has_modifiers = false;
        TokenConstraint* constraint = nullptr;
        BitmaskBuf bitmask{};
        Stream stream = nullptr;
    };

    struct SoloVerifyOut {
        int accepted = 0;
        int emitted_count = 1;
        int32_t next_token = 0;
        std::array<int32_t, k_max_spec_verify_rows> emitted{};
        uint64_t rng_counter_after = 0;
    };

    SoloVerifyOut verify_solo(const SoloVerifyArgs& args);

    struct SampleRowArgs {
        int32_t slot_id = 0;
        int max_slots = 0;
        const float* logits_dev = nullptr;
        const float* fallback_logits_dev = nullptr;
        int64_t logits_stride_elems = 0;
        int row_idx = -1;
        int batch_rows = 0;
        SlotSampling sampling{};
        const uint32_t* bitmask_host = nullptr;
        int bitmask_stride_words = 0;
        Stream stream = nullptr;
    };

    SlotSample sample_row(const SampleRowArgs& args);

    void commit_slot_tokens(int slot_id, std::span<const int32_t> tokens, Stream stream);

  private:
    struct SlotPenalty {
        bool active = false;
        bool has_penalties = false;
        int repeat_last_n = 0;
        int num_biases = 0;
        kernels::head::PenaltyParams params{};
        std::vector<int32_t> ring;
        std::size_t ring_head = 0;
    };

    void resize_head_workspace(int max_rows, Stream stream);
    void grow_spec_rows(int vocab_size, int want_slots, int want_rows, Stream stream,
                        float default_softcap, int pruned_max_k);
    bool slot_uses_modifiers(const BatchRequest& req, int slot_idx) const noexcept;
    uint32_t* slot_counts_dev(int slot_id) noexcept {
        return dev_penalty_counts_ + static_cast<std::size_t>(slot_id) *
                                         static_cast<std::size_t>(vocab_size_);
    }

    int vocab_size_ = 0;
    int max_slots_ = 0;
    int max_rows_ = 0;
    float default_softcap_ = 0.0f;
    int pruned_max_m_ = kernels::head::pruned::k_max_rows;
    int pruned_max_k_ = kernels::head::pruned::k_max_top_k;
    int bitmask_words_ = 0;
    int bitmask_stride_words_ = 0;

    cuda::Arena dev_arena_;
    cuda::Arena head_ws_arena_;
    cuda::PinnedHost host_pinned_;
    std::vector<std::byte> host_pageable_;
    std::byte* host_base_ = nullptr;

    SlotInput* dev_slot_inputs_ = nullptr;
    SlotSampling* dev_slot_sampling_ = nullptr;
    kernels::head::SlotModifierArgs* dev_slot_modifiers_ = nullptr;
    int32_t* dev_draft_token_ids_ = nullptr;
    int32_t* dev_sampled_tokens_ = nullptr;
    int32_t* dev_slot_accepted_tokens_ = nullptr;
    SlotError* dev_slot_errors_ = nullptr;
    kernels::SlotTreeCommit* dev_slot_tree_commits_ = nullptr;
    uint32_t* dev_bitmasks_ = nullptr;
    uint32_t* dev_penalty_counts_ = nullptr;
    int32_t* dev_penalty_tokens_ = nullptr;
    int32_t* dev_bias_ids_ = nullptr;
    float* dev_bias_vals_ = nullptr;
    float* dev_single_logits_scratch_ = nullptr;
    kernels::head::Workspace head_ws_{};

    SlotInput* host_slot_inputs_ = nullptr;
    SlotSampling* host_slot_sampling_ = nullptr;
    kernels::head::SlotModifierArgs* host_slot_modifiers_ = nullptr;
    int32_t* host_draft_token_ids_ = nullptr;
    int32_t* host_sampled_tokens_ = nullptr;
    int32_t* host_slot_accepted_tokens_ = nullptr;
    SlotError* host_slot_errors_ = nullptr;
    kernels::SlotTreeCommit* host_slot_tree_commits_ = nullptr;
    uint32_t* host_bitmasks_ = nullptr;
    int32_t* host_penalty_tokens_ = nullptr;
    int32_t* host_bias_ids_ = nullptr;
    float* host_bias_vals_ = nullptr;

    std::vector<SlotPenalty> slot_penalties_;
    std::vector<TokenLogprob> host_logprobs_;
    cuda::PinnedHost logprob_row_pinned_;
    std::vector<float> host_logprob_row_;
    cuda::Event stage_h2d_ev_{};
    cuda::Event bias_h2d_ev_{};
    bool stage_h2d_inflight_ = false;
    bool bias_h2d_inflight_ = false;
    int dev_modifiers_dirty_slots_ = 0;
};

}  // namespace seppia::nn
