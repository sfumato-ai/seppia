#pragma once

#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "moe/spill.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/sampler.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/sampling.h"
#include "seppia/spec.h"
#include "seppia/types.h"
#include "spec/plan/verify.h"
#include "spec/suffix.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::spec {

struct Sources {
    Drafter* neural = nullptr;
    SuffixPool* suffix = nullptr;

    constexpr bool empty() const noexcept { return neural == nullptr && suffix == nullptr; }
};

class DraftHostIo {
  public:
    DraftHostIo() noexcept = default;
    ~DraftHostIo() noexcept;
    DraftHostIo(const DraftHostIo&) = delete;
    DraftHostIo& operator=(const DraftHostIo&) = delete;
    DraftHostIo(DraftHostIo&& other) noexcept;
    DraftHostIo& operator=(DraftHostIo&& other) noexcept;

    int download_draft(const Proposal& prop, int max_tokens, std::span<int32_t> out_tokens,
                       Stream stream);
    void queue_tree_stats(const Proposal& prop, Stream stream);
    bool sync_and_read_tree_stats(TreeNodeStats& out, Stream stream);

  private:
    struct Block {
        int32_t count = 0;
        int32_t tokens[k_max_spec_step_rows]{};
        TreeNodeStats tree_stats{};
    };
    void ensure_pinned();
    void drain_tree_stats() noexcept;
    cuda::PinnedHost pinned_;
    Block* block_ = nullptr;
    const TreeNodeStats* last_tree_stats_dev_ = nullptr;
    bool tree_stats_queued_ = false;
    cuda::Event tree_stats_done_{};
    bool tree_stats_in_flight_ = false;
};

struct VerifyConfig {
    nn::SlotSampler* sampler = nullptr;
    DraftBudget* budget = nullptr;
    moe::Spill* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int* slot0_pos = nullptr;
    int* cur_pos = nullptr;
    const uint16_t* taps_dev = nullptr;
    Stream stream = nullptr;
    int vocab_size = 0;
    int max_ctx_tokens = 0;
    int64_t logits_stride_elems = 0;
    int max_decode_m = 8;
    int max_wide_rows = 0;
    int max_tree_nodes = 0;
    int evict_tree_nodes = 0;
    bool has_taps = false;
    bool seal_wide_ready = true;
    bool has_offloaded_experts = false;
    bool use_decode_logits_for_m1 = false;
    float tree_temp_greedy = 1.25f;
    float tree_temp_sampled = 1.60f;
    float tree_depth_decay = 0.95f;
    int tree_max_width = 4;
};

class VerifyModel {
  public:
    virtual ~VerifyModel() = default;

    virtual VerifyCaps caps(const Sampling& sampling, bool has_modifiers) const noexcept = 0;
    virtual bool allow_branching_tree(int /*pos*/) const noexcept { return true; }
    virtual void prepare_session(const Sampling& /*sampling*/, Drafter* /*drafter*/) {}
    virtual int prepare_wide(int /*want_rows*/) { return -1; }
    virtual VerifyStepOutcome verify_step(const VerifyStepRequest& req, Drafter* drafter) = 0;
    virtual void commit_and_overlap(const StateCommit& commit,
                                    FunctionRef<void()> overlap_fn) = 0;

    virtual int max_ctx_tokens() const noexcept { return 0; }
    virtual void sync_pending_draft_prompt() {}
    virtual bool prefill_forced(std::span<const int32_t> /*tokens*/, int /*start_pos*/,
                                bool /*record_taps*/, CancelToken /*cancel*/, Drafter* /*drafter*/,
                                const float** /*last_logits_dev_out*/ = nullptr) {
        return false;
    }
    virtual const float* decode_logits(int32_t /*token*/, int /*pos*/) { return nullptr; }
};

Stats run_verify(VerifyModel& vm, const VerifyConfig& cfg, const float* first_logits_dev,
                 int start_pos, int max_new_tokens, const Sampling& sampling,
                 std::span<const int32_t> stop_ids, Sources sources,
                 FunctionRef<bool(std::span<const int32_t>)> on_tokens, CancelToken cancel,
                 std::span<const int32_t> prompt_ids = {}, RoundSink* sink = nullptr,
                 DraftHostIo* host_io = nullptr);

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     FunctionRef<void(nn::Ctx&, int)> measure_fn,
                     FunctionRef<void(int, nn::Ctx&)> bind_fn);

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream);

}  // namespace seppia::spec
