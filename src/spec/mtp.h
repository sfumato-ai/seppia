#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/graph_cache.h"
#include "cuda/stream.h"
#include "kernels/common/slot_input.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "moe/spill.h"
#include "nn/ctx.h"
#include "nn/pruned_head.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/spec.h"
#include "seppia/weights.h"
#include "spec/mtp_pool.h"
#include "spec/suffix.h"
#include "spec/window.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::spec {

class DraftCostModel;
class MtpDrafter;

struct MtpConfig {
    int hidden_row_elems = 0;
    int max_steps = 4;
    int kv_chunk_tokens = 64;
    int max_decode_m = 8;
    int32_t sanitize_placeholder_id = -1;
    int32_t vocab_size = 0;
    bool zero_kv_on_reset = false;
    bool embed_on_host = false;
    bool graphs_enabled = true;
    bool has_taps = true;
    bool enable_calibrated_chain = false;
    bool max_tokens_explicit = false;
    bool min_confidence_explicit = false;
    float min_confidence = 0.0f;
    float default_confidence = 0.75f;
    std::string_view display_name{};
    std::string_view family_tag{};
    uint64_t fingerprint_hash = 0;
    std::span<const int> requested_tap_layers{};
};

struct MtpKvArgs {
    int32_t slot_id = 0;
    int tokens = 0;
    int bucket_slots = 1;
    const int32_t* tok_dev = nullptr;
    std::span<const int32_t> host_tokens{};
    nn::Tensor<const nn::TapScalar> h_in{};
    int cell0 = 0;
    int rope_pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    const int64_t* rope_off_dev = nullptr;
};

struct MtpStepArgs {
    int exec_slots = 1;
    int step_idx = 0;
    const int32_t* tok_dev = nullptr;
    const nn::TapScalar* host_embed_dev = nullptr;
    nn::Tensor<const nn::TapScalar> h_in{};
    const int64_t* solo_pos_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    const int64_t* rope_off_dev = nullptr;
    int draft_vocab = 0;
    bool stochastic = false;
    uint64_t graph_flags = 0;
    nn::TapScalar* h_out_dev = nullptr;
    int32_t* solo_tok_out_dev = nullptr;
    float* solo_prob_out_dev = nullptr;
};

struct MtpBuffers {
    MtpConfig cfg{};
    std::size_t vram_floor_bytes = 0;
    std::size_t extra_workspace_bytes = 0;
    std::span<const int64_t> slot_rope_deltas{};
    int32_t* dev_draft_tokens = nullptr;
    const float* dev_logits = nullptr;
    const int32_t* dev_sparse_ids = nullptr;
    const float* dev_sparse_probs = nullptr;
    int sparse_stride_elems = 0;
    nn::TapScalar* dev_h_cur = nullptr;
    nn::TapScalar* dev_embed_stage = nullptr;
    const void* stable_taps_ptr = nullptr;
    void* scratch_base = nullptr;
    std::size_t scratch_bytes = 0;
    void* q8_workspace = nullptr;
    std::size_t q8_workspace_bytes = 0;
    const uint16_t* prev_chunk_last_h = nullptr;
    std::span<const int> prev_chunk_last_pos{};
    moe::Spill* spill_moe = nullptr;
    bool can_batch_observe = true;
    bool has_pruned_head = false;
};

class MtpBackend {
  public:
    virtual ~MtpBackend() = default;

    virtual MtpSlotPoolSpec configure_pool(int ctx_tokens, std::size_t usable_vram_bytes,
                                           int target_slots, const MtpSlotPool* rebuilt) = 0;
    virtual void emit_kv_only(nn::Ctx& c, const MtpKvArgs& args) = 0;
    virtual void emit_step(nn::Ctx& c, const MtpStepArgs& args) = 0;

    virtual MtpGraphPlan plan_graph(int /*steps*/, bool /*stochastic*/, int /*max_end_cell*/) {
        return {.flags = 0, .draft_vocab = buffers_.cfg.vocab_size, .extra_bucket = 0};
    }
    virtual std::size_t plan_warm_graphs(int steps, bool stochastic, std::span<MtpGraphPlan> out) {
        if (out.empty()) return 0;
        out[0] = plan_graph(steps, stochastic, steps);
        return 1;
    }
    virtual void observe_tokens(std::span<const int32_t> /*tokens*/) noexcept {}
    virtual void stage_host_embed(nn::Ctx& /*c*/, std::span<const int32_t> /*toks*/,
                                  nn::TapScalar* /*dst_dev*/) {}
    virtual void stage_solo_sampling(float /*temperature*/, uint64_t /*seed*/, int /*steps*/,
                                     int32_t /*top_k*/, float /*top_p*/, Stream /*s*/) {}
    virtual void on_reset(Stream /*s*/) noexcept {}
    virtual void on_clear_caches() noexcept {}

    virtual MtpBuffers buffers() const noexcept { return buffers_; }
    void bind_drafter(const MtpDrafter* d) noexcept { drafter_ = d; }

  protected:
    MtpBuffers buffers_{};
    const MtpDrafter* drafter_ = nullptr;
};

struct MtpStepOut {
    int32_t tok = 0;
    float prob = 0.0f;
};
static_assert(std::is_trivially_copyable_v<MtpStepOut>);

struct MtpSoloStage {
    int32_t anchor_tok = 0;
    int32_t kv_toks[k_mtp_max_batch_observe_rows]{};
    int64_t kv_pos[2]{};
    int64_t step_pos[k_mtp_staging_max_steps * 2]{};
    int32_t override_toks[k_suffix_max_tokens]{};
};
static_assert(std::is_trivially_copyable_v<MtpSoloStage>);

class MtpDrafter final : public spec::Drafter {
  public:
    MtpDrafter(std::unique_ptr<MtpBackend> backend, int max_ctx_tokens, Stream stream);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    spec::Kind kind() const noexcept override { return spec::Kind::mtp; }
    std::string_view display_name() const noexcept override;
    bool has_taps() const noexcept override;
    std::span<const int> requested_tap_layers() const noexcept override;
    int max_tokens() const noexcept override;
    std::size_t workspace_bytes() const noexcept override;
    uint64_t fingerprint_hash() const noexcept override;
    spec::Proposal proposal_buffers() const noexcept override;

    void set_sampling(int32_t top_k, float top_p) noexcept override;
    void reset(Stream stream) override;
    void clear_caches() override;

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    spec::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override;
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    spec::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const spec::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    spec::BatchProposeHandle propose_slots_begin(spec::Source source,
                                                  std::span<const spec::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override;
    void propose_slots_end(const spec::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override;
    void consume_pending_device_draft(const spec::BatchProposeHandle& handle,
                                      Stream stream) override;
    void propose_slots(spec::Source source, std::span<const spec::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override;

    void commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream) override;
    void commit_verified_kv(std::span<const int32_t> verified_tokens,
                            const uint16_t* verified_taps_bf16_dev, int abs_pos0,
                            Stream stream) override;
    spec::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream) override;

    const MtpSlotPool& slot_pool() const noexcept { return slot_pool_; }
    const MtpBatchStaging& batch_staging() const noexcept { return batch_staging_; }
    MtpBackend& backend() noexcept { return *backend_; }
    const MtpBackend& backend() const noexcept { return *backend_; }

    void set_chain_cost_model(const DraftCostModel* cost, bool deterministic) noexcept {
        chain_cost_model_ = cost;
        chain_deterministic_ = deterministic;
    }
    std::span<const float> last_step_probs() const noexcept {
        return std::span<const float>(last_step_probs_.data(),
                                      static_cast<std::size_t>(last_step_prob_count_));
    }
    double last_draft_step_ms() const noexcept { return last_draft_step_ms_; }

  private:
    MtpBuffers buf() const noexcept { return backend_->buffers(); }
    MtpConfig cfg() const noexcept { return backend_->buffers().cfg; }
    nn::Ctx scratch_ctx(Stream s) const noexcept;
    int32_t maybe_sanitize(int32_t tok, const MtpConfig& c) const noexcept;
    int64_t rope_delta_for(int32_t slot_id) const noexcept;
    void wait_tok_stage();
    void init_pool(int ctx_tokens, int target_slots, Stream stream);
    void stage_solo_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens, int kv_pos0,
                           int chain_pos0, int steps, float temperature, uint64_t seed,
                           Stream stream);
    void run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                           const uint16_t* h_rows_dev, int abs_pos0, Stream stream);
    void note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                          const uint16_t* taps_bf16_dev, int start_token_pos, Stream stream);
    void finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream);
    void emit_chain(nn::Ctx& c, int start_step, int end_step,
                    nn::Tensor<const nn::TapScalar> first_h, int draft_vocab, bool stochastic,
                    uint64_t graph_flags);
    void emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab, bool stochastic,
                            uint64_t graph_flags);
    spec::Proposal run_chain(int32_t anchor_token, int abs_pos0,
                              nn::Tensor<const nn::TapScalar> first_h, float temperature,
                              uint64_t seed, Stream stream);
    spec::Proposal run_calibrated_chain(int32_t anchor_token, int abs_pos0,
                                        nn::Tensor<const nn::TapScalar> first_h, int steps,
                                        Stream stream);
    bool should_run_calibrated_chain(bool stochastic, int steps) const noexcept;
    spec::Proposal make_proposal(int count, bool stochastic, int draft_vocab) const noexcept;

    std::unique_ptr<MtpBackend> backend_;
    int max_ctx_tokens_ = 4096;
    Stream init_stream_ = nullptr;
    bool slots_initialized_ = false;
    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;
    MtpSlotPool slot_pool_{};
    MtpBatchStaging batch_staging_{};
    cuda::GraphCache<MtpGraphKey> draft_graphs_{128};

    cuda::Arena solo_dev_arena_;
    cuda::PinnedHost solo_host_pinned_;
    MtpSoloStage* host_solo_stage_ = nullptr;
    MtpSoloStage* dev_solo_stage_ = nullptr;
    int32_t* host_tok_stage_ = nullptr;
    int32_t* dev_tok_in_ = nullptr;
    int32_t* host_step_tok_ = nullptr;
    MtpStepOut* dev_step_out_ = nullptr;
    MtpStepOut* host_step_out_ = nullptr;
    uint16_t* dev_ckpt_h_ = nullptr;
    std::size_t ckpt_row_bytes_ = 0;
    cuda::Event tok_stage_done_;
    bool tok_stage_in_flight_ = false;

    const DraftCostModel* chain_cost_model_ = nullptr;
    bool chain_deterministic_ = true;
    std::array<float, k_mtp_staging_max_steps> last_step_probs_{};
    int last_step_prob_count_ = 0;
    double last_draft_step_ms_ = 0.0;

    int ckpt_h_pos_ = -1;
    int ckpt_pos_base_ = 0;
    bool has_checkpoint_ = false;
    std::vector<int32_t> ckpt_ctx_meta_;
};

struct MtpHeadArgs {
    int rows = 1;
    int hidden = 0;
    int step_idx = 0;
    int draft_vocab = 0;
    int max_sparse_k = kernels::head::k_max_sparse_topk;
    int pruned_vocab_limit = 0;
    int pruned_max_top_k = 0;
    float softcap = 0.0f;
    bool stochastic = false;
    bool batched = false;
    bool allow_pruned_argmax = true;
    bool allow_pruned_topk = false;
    nn::Tensor<const __nv_bfloat16> final_h{};
    weights::Dense lm_head{};
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    const nn::PrunedHead* pruned = nullptr;
    const kernels::head::Workspace* argmax_ws = nullptr;
    int32_t* solo_tokens_dev = nullptr;
    int32_t* solo_tok_out_dev = nullptr;
    float* solo_prob_out_dev = nullptr;
    int32_t* solo_sparse_ids_dev = nullptr;
    float* solo_sparse_probs_dev = nullptr;
    const float* solo_temp_dev = nullptr;
    const int32_t* solo_top_k_dev = nullptr;
    const float* solo_top_p_dev = nullptr;
    const uint64_t* solo_seed_dev = nullptr;
    const MtpDrafter* drafter = nullptr;
};

void emit_mtp_head(nn::Ctx& c, const MtpHeadArgs& args);

}  // namespace seppia::spec
