#pragma once

#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/batch.h"
#include "models/common/model.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "spec/gate.h"
#include "spec/pending_commits.h"
#include "spec/round.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::models {
class Sampler;
class SpillMoe;
}  // namespace seppia::models

namespace seppia::spec {

class DraftHostIo {
  public:
    DraftHostIo() noexcept = default;
    ~DraftHostIo() noexcept;
    DraftHostIo(const DraftHostIo&) = delete;
    DraftHostIo& operator=(const DraftHostIo&) = delete;
    DraftHostIo(DraftHostIo&& other) noexcept;
    DraftHostIo& operator=(DraftHostIo&& other) noexcept;

    int download_draft(const draft::Proposal& prop, int max_tokens, std::span<int32_t> out_tokens,
                       Stream stream);
    void queue_tree_meta(const draft::Proposal& prop, Stream stream);
    bool sync_and_read_tree_meta(draft::TreeDraftMeta& out, Stream stream);

  private:
    struct Block {
        int32_t count = 0;
        int32_t tokens[k_max_spec_step_rows]{};
        draft::TreeDraftMeta tree_meta{};
    };
    void ensure_pinned();
    void drain_tree_meta() noexcept;
    cuda::PinnedHost pinned_;
    Block* block_ = nullptr;
    const draft::TreeDraftMeta* last_tree_meta_dev_ = nullptr;
    bool tree_meta_queued_ = false;
    cuda::Event tree_meta_done_{};
    bool tree_meta_in_flight_ = false;
};

struct VerifyConfig {
    models::Model* model = nullptr;
    models::Sampler* sampler = nullptr;
    DraftCostModel* solo_draft_cost = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int* slot0_pos = nullptr;
    int* cur_pos = nullptr;
    const uint16_t* taps_dev = nullptr;
    const std::vector<int32_t>* slot0_pages = nullptr;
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
    bool use_spec_gate = false;
    float tree_temp_greedy = 1.25f;
    float tree_temp_sampled = 1.60f;
    float tree_depth_decay = 0.95f;
    int tree_max_width = 4;
};

class VerifyModel {
  public:
    virtual ~VerifyModel() = default;

    virtual VerifyMode mode(const Sampling& sampling, bool has_modifiers,
                            const draft::Drafter& drafter, int pos, int want_wide_tokens) = 0;
    virtual VerifyStepOutcome verify_step(const VerifyStepRequest& req,
                                          draft::Drafter& drafter) = 0;
    virtual void commit_or_rollback(const StateCommit& commit) = 0;
};

models::SpecStats run_verify(VerifyModel& vm, const VerifyConfig& cfg,
                             const float* first_logits_dev, int start_pos, int max_new_tokens,
                             const Sampling& sampling, std::span<const int32_t> stop_ids,
                             draft::Drafter& drafter,
                             const std::function<bool(std::span<const int32_t>)>& on_tokens,
                             CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                             models::SpecRoundSink* sink = nullptr,
                             DraftHostIo* host_io = nullptr);

struct GqaCommitTarget {
    kv::Format format = kv::Format::int8;
    int num_full_layers = 0;
    kernels::attn::GqaShape shape{};
    void* const* kv_k = nullptr;
    void* const* kv_v = nullptr;
    void* const* kv_aux = nullptr;
    void* const* kv_k_sink = nullptr;
    void* const* kv_v_sink = nullptr;
    void* const* kv_k_win = nullptr;
    void* const* kv_v_win = nullptr;
    void* const* seal_kv_stash = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t sink_slot_stride_bytes = 0;
    int64_t win_slot_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<GqaCommitTarget>);

struct BatchStepStage {
    models::Sampler* sampler = nullptr;
    Stream stream = nullptr;
    int32_t* host_tokens_pinned = nullptr;
    int32_t* dev_tokens = nullptr;
    kernels::TreeSpec* host_trees_pinned = nullptr;
    kernels::TreeSpec* dev_trees = nullptr;
    const int32_t* const* dev_src_tokens_ptr = nullptr;
    const int32_t* dev_src_stride = nullptr;
    const kernels::TreeSpec* const* dev_src_trees_ptr = nullptr;
    const int8_t* dev_src_slot_idx = nullptr;
    int max_tree_nodes = kernels::k_max_tree_nodes;
};
static_assert(std::is_trivially_copyable_v<BatchStepStage>);

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream);

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream);

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     const std::function<void(nn::Ctx&, int)>& measure_fn,
                     const std::function<void(int, nn::Ctx&)>& bind_fn);

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage);

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage);

models::BatchResult finalize_batch_step(const BatchStepPlan& plan, models::Sampler& sampler,
                                        nn::HeadSamplePath head_path, const int32_t* argmax_dev,
                                        const int32_t* topk_ids_dev, const float* topk_vals_dev,
                                        int top_k, float* logits_dev, int64_t logits_stride_elems,
                                        bool has_modifiers,
                                        const kernels::TreeSpec* slot_trees_dev, Stream stream);

int32_t sample_slot0_single(models::Sampler& sampler, int vocab_size, int64_t logits_stride_elems,
                            const float* logits_dev, const kernels::head::SamplingParams& sp,
                            kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                            bool has_modifiers, Stream stream);

std::unique_ptr<draft::Drafter> make_suffix_drafter(const draft::Settings& settings,
                                                    int max_ctx_tokens, Stream stream,
                                                    int vocab_size = 0);

}  // namespace seppia::spec
