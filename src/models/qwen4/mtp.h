#pragma once

#include "cuda/arena.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "models/common/spec/mtp.h"
#include "models/common/spec/mtp_ops.h"
#include "models/common/spec/mtp_pool.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/qwen4/internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace seppia::models::qwen4 {

inline constexpr int k_default_mtp_steps = 2;
inline constexpr int k_max_mtp_steps = k_max_decode_m - 1;
inline constexpr int k_mtp_kv_chunk = 128;
inline constexpr int k_mtp_sparse_k = kernels::head::k_max_sparse_topk;
inline constexpr int k_default_mtp_vocab = 65536;
inline constexpr int k_mtp_vocab_tier1 = 98304;
inline constexpr int k_mtp_vocab_tier2 = 151648;
inline constexpr int k_mtp_vocab_min = 1024;
static_assert(k_mtp_max_batch_slots == draft::k_max_handle_slots);
static_assert(k_max_mtp_steps <= MtpBatchStaging::k_max_steps);

struct MtpWeights {
    cuda::Heap heap;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    weights::Dense fc_embedding{};
    weights::Dense fc_hidden{};
    LayerWeights layer{};
    HcWeights hc_head{};
    uint64_t hash = 0;

    bool has_fused_eh() const noexcept { return eh_proj.data != nullptr; }
};

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream);

struct MtpSoloSampleParams {
    int32_t top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 0;
};
static_assert(std::is_trivially_copyable_v<MtpSoloSampleParams>);
static_assert(!std::is_polymorphic_v<MtpSoloSampleParams>);

struct MtpState {
    MtpState(Model& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpState() noexcept;

    MtpState(const MtpState&) = delete;
    MtpState& operator=(const MtpState&) = delete;

    void bind_host(const spec::MtpHost* host) noexcept { host_ = host; }
    int hc_dim() const noexcept;
    int32_t image_token_id() const noexcept;
    std::size_t vram_floor_bytes() const noexcept;
    std::span<const int64_t> slot_rope_deltas() const noexcept;
    const void* stable_taps_ptr() const noexcept;
    spec::MtpConfig config() const noexcept;
    MtpSlotPoolSpec make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                   int requested_slots) const noexcept;
    void on_pool_rebuilt(const MtpSlotPool& pool);
    void allocate_fixed_buffers();
    void allocate_scratch(const MtpSlotPool& pool);
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    int active_draft_vocab() const noexcept;
    void stage_host_embed(nn::Ctx& c, std::span<const int32_t> toks,
                          __nv_bfloat16* dst_dev) const;
    void stage_solo_sampling(float temperature, uint64_t seed, int steps, Stream stream);
    void emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                         std::span<const int32_t> host_tokens, const __nv_bfloat16* host_emb_dev,
                         nn::Tensor<const __nv_bfloat16> hc_in,
                         nn::Tensor<__nv_bfloat16> hc_out) const;
    void emit_head(nn::Ctx& c, int rows, int step_idx, nn::Tensor<const __nv_bfloat16> final_h,
                   int draft_vocab, bool stochastic, bool batched) const;
    void emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                   const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                   const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                   const int64_t* batch_rope_off_dev, int draft_vocab, bool stochastic,
                   bool batched) const;
    void emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                           std::span<const int32_t> host_tokens,
                           nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0,
                           const int64_t* pos_dev) const;
    void emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots, const int32_t* tok_dev,
                            nn::Tensor<const __nv_bfloat16> hc_in,
                            const kernels::SlotInput* slots_dev,
                            const int64_t* rope_off_dev) const;
    draft::Proposal make_proposal(int produced, bool stochastic, int draft_vocab) const noexcept;
    void wait_sample_stage();
    nn::Ctx scratch_ctx(Stream s) const noexcept {
        const weights::Q8WorkspaceView q8_ws =
            rt_.state_ != nullptr ? weights::Q8WorkspaceView{rt_.state_->q8_workspace.data(),
                                                             rt_.state_->q8_workspace.bytes()}
                                  : weights::Q8WorkspaceView{};
        return nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(),
                             static_cast<cudaStream_t>(s), {}, q8_ws);
    }

    Model& rt_;
    std::unique_ptr<MtpWeights> weights_;
    const spec::MtpHost* host_ = nullptr;
    const MtpSlotPool* pool_ = nullptr;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int fitted_ctx_tokens_ = 16;
    int max_ctx_tokens_ = 16;
    int max_steps_ = k_default_mtp_steps;
    int vocab_override_ = 0;
    bool graphs_enabled_ = true;
    uint64_t fingerprint_hash_ = 0;

    uint64_t obs_total_ = 0;
    uint64_t obs_gt_t0_ = 0;
    uint64_t obs_gt_t1_ = 0;
    uint64_t obs_gt_t2_ = 0;

    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;

    cuda::Arena fixed_arena_;
    cuda::Arena scratch_arena_;
    cuda::PinnedHost sample_pinned_;
    cuda::Event sample_h2d_done_;
    bool sample_h2d_in_flight_ = false;

    __nv_bfloat16* dev_hc_cur_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_draft_tokens_ = nullptr;
    int32_t* dev_sparse_ids_ = nullptr;
    float* dev_sparse_probs_ = nullptr;
    MtpSoloSampleParams* dev_solo_sampling_ = nullptr;
    MtpSoloSampleParams* host_solo_sampling_ = nullptr;
};
static_assert(!std::is_polymorphic_v<MtpState>);

struct MtpState;

class MtpDrafter final : public draft::Drafter {
  public:
    MtpDrafter(Model& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpDrafter() noexcept override = default;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return host_.kind(); }
    std::string_view display_name() const noexcept override { return host_.display_name(); }
    bool has_taps() const noexcept override { return host_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return host_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return host_.max_tokens(); }
    std::size_t workspace_bytes() const noexcept override { return host_.workspace_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return host_.fingerprint_hash(); }
    draft::Proposal proposal_buffers() const noexcept override { return host_.proposal_buffers(); }
    void set_sampling(int32_t top_k, float top_p) noexcept override {
        host_.set_sampling(top_k, top_p);
    }
    void reset(Stream stream) override { host_.reset(stream); }
    void clear_caches() override { host_.clear_caches(); }
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        host_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        return host_.propose(anchor_token, token_pos, temperature, seed, stream);
    }
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        return host_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                             first_verified_pos, temperature, seed, stream);
    }
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        host_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                           first_accepted_pos, stream);
    }
    void save_checkpoint(Stream stream) override { host_.save_checkpoint(stream); }
    void restore_checkpoint(Stream stream) override { host_.restore_checkpoint(stream); }
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return host_.checkpoint_read_spans();
    }
    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return host_.checkpoint_write_spans();
    }
    std::span<const int32_t> context_tokens() const noexcept override {
        return host_.context_tokens();
    }
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return host_.can_adopt_checkpoint(ctx_tokens);
    }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        return host_.adopt_checkpoint(ctx_tokens, stream);
    }
    draft::SlotCaps slot_caps() const noexcept override { return host_.slot_caps(); }
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override {
        host_.init_slots(neural_slots, suffix_slots, stream);
    }
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override {
        host_.warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes);
    }
    void reset_slot(int32_t slot_id, Stream stream) override { host_.reset_slot(slot_id, stream); }
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override {
        host_.retain_slot_prefix(slot_id, prefix_tokens, stream);
    }
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override {
        host_.observe_slot(slot_id, start_token_pos, tokens, taps_bf16_dev, stream);
    }
    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override {
        host_.observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems,
                            stream);
    }
    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override {
        return host_.propose_slots_begin(source, slots, verify_row_cap, stream);
    }
    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        host_.propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                stream);
    }
    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override {
        host_.consume_pending_device_draft(handle, stream);
    }
    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override {
        host_.propose_slots(source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens,
                            stream);
    }

    int max_ctx() const noexcept;
    void resize_ctx(int fitted_ctx_tokens);
    spec::MtpHost& host() noexcept { return host_; }

  private:
    MtpDrafter(std::unique_ptr<MtpState> state, int max_ctx_tokens, Stream stream);

    spec::MtpHost host_;
};

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens);

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens);

}  // namespace seppia::models::qwen4
