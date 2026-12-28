#pragma once

#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "models/common/graph.h"
#include "models/common/spec/mtp_ops.h"
#include "models/common/spec/mtp_pool.h"
#include "models/common/spec/suffix.h"
#include "seppia/draft.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::spec {

struct MtpSoloStage {
    int32_t anchor_tok = 0;
    int32_t kv_toks[k_mtp_max_batch_observe_rows]{};
    int64_t kv_pos[2]{};
    int64_t step_pos[k_mtp_staging_max_steps * 2]{};
    int32_t override_toks[draft::k_suffix_max_tokens]{};
};
static_assert(std::is_trivially_copyable_v<MtpSoloStage>);
static_assert(!std::is_polymorphic_v<MtpSoloStage>);

class MtpHost final : public draft::Drafter {
  public:
    MtpHost(MtpOps ops, int max_ctx_tokens, Stream stream);
    ~MtpHost() noexcept override;

    MtpHost(const MtpHost&) = delete;
    MtpHost& operator=(const MtpHost&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override;
    bool has_taps() const noexcept override;
    std::span<const int> requested_tap_layers() const noexcept override;
    int max_tokens() const noexcept override;
    std::size_t workspace_bytes() const noexcept override;
    uint64_t fingerprint_hash() const noexcept override;
    draft::Proposal proposal_buffers() const noexcept override;

    void set_sampling(int32_t top_k, float top_p) noexcept override;
    void reset(Stream stream) override;
    void clear_caches() override;

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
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

    draft::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override;
    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override;
    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override;
    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override;

    void commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream);
    void commit_verified_kv(std::span<const int32_t> verified_tokens,
                            const uint16_t* verified_taps_bf16_dev, int abs_pos0, Stream stream);
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);

    bool has_pending_h(int abs_pos0) const noexcept;
    bool in_window(int abs_pos0) const noexcept;
    int active_steps() const noexcept { return max_tokens(); }
    const MtpSlotPool& slot_pool() const noexcept { return slot_pool_; }
    const MtpBatchStaging& batch_staging() const noexcept { return batch_staging_; }
    MtpOps& ops() noexcept { return ops_; }
    const MtpOps& ops() const noexcept { return ops_; }

  private:
    MtpConfig cfg() const noexcept { return ops_.config(ops_.self); }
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
    draft::Proposal run_chain(int32_t anchor_token, int abs_pos0,
                              nn::Tensor<const nn::TapScalar> first_h, float temperature,
                              uint64_t seed, Stream stream);
    draft::Proposal build_proposal(int count, bool stochastic, int draft_vocab) const noexcept;

    MtpOps ops_{};
    int max_ctx_tokens_ = 4096;
    Stream init_stream_ = nullptr;
    bool slots_initialized_ = false;
    MtpSlotPool slot_pool_{};
    MtpBatchStaging batch_staging_{};
    model::GraphCache<MtpGraphKey, std::monostate, 64> draft_graphs_{};

    cuda::Arena solo_dev_arena_;
    cuda::PinnedHost solo_host_pinned_;
    MtpSoloStage* host_solo_stage_ = nullptr;
    MtpSoloStage* dev_solo_stage_ = nullptr;
    int32_t* host_tok_stage_ = nullptr;
    int32_t* dev_tok_in_ = nullptr;
    int32_t* host_step_tok_ = nullptr;
    uint16_t* dev_ckpt_h_ = nullptr;
    std::size_t ckpt_row_bytes_ = 0;
    cuda::Event tok_stage_done_;
    bool tok_stage_in_flight_ = false;

    int ckpt_h_pos_ = -1;
    int ckpt_pos_base_ = 0;
    bool has_checkpoint_ = false;
    std::vector<int32_t> ckpt_ctx_meta_;
};

}  // namespace seppia::models::spec
