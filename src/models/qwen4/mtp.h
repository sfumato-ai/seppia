#pragma once

#include "core/cuda/arena.h"
#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "models/common/graph.h"
#include "models/common/suffix.h"
#include "models/qwen4/qwen4_internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_default_mtp_steps = 3;
inline constexpr int k_max_mtp_steps = k_max_decode_m - 1;
inline constexpr int k_mtp_kv_chunk = 128;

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

class MtpDrafter final : public draft::Drafter {
  public:
    MtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "Qwen4 MTP drafter"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override { return max_steps_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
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
    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    void resize_ctx(int fitted_ctx_tokens);
    void commit_pending_kv(int32_t token, int cell, Stream stream);
    void commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                            int cell0, Stream stream);
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);

  private:
    void ensure_allocated(int ctx_tokens);
    void allocate_fixed_buffers();
    void allocate_scratch();
    void stage_single_host_embed(int32_t token, Stream stream);
    void emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                         std::span<const int32_t> host_tokens, const __nv_bfloat16* host_emb_dev,
                         nn::Tensor<const __nv_bfloat16> hc_in,
                         nn::Tensor<__nv_bfloat16> hc_out) const;
    void emit_kv_only(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                      std::span<const int32_t> host_tokens,
                      nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0) const;
    void emit_draft_step(nn::Ctx& c, int step_idx, const int32_t* tok_dev,
                         const __nv_bfloat16* host_emb_dev, const int64_t* pos_dev,
                         bool stochastic, float temperature,
                         kernels::head::SamplerRng& rng) const;
    void emit_greedy_chain(nn::Ctx& c, int steps) const;
    draft::Proposal run_chain(int32_t anchor_token, int cell0, float temperature, uint64_t seed,
                              Stream stream);
    void run_kv_pairs(std::span<const int32_t> tokens, const __nv_bfloat16* hc_rows_dev, int cell0,
                      Stream stream);

    Qwen4Runtime& rt_;
    std::unique_ptr<MtpWeights> weights_;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int max_ctx_ = 0;
    int max_steps_ = k_default_mtp_steps;
    bool graphs_enabled_ = true;
    uint64_t fingerprint_hash_ = 0;

    cuda::Arena kv_arena_;
    void* kv_k_ = nullptr;
    void* kv_v_ = nullptr;
    std::size_t kv_k_bytes_ = 0;
    std::size_t kv_v_bytes_ = 0;

    cuda::Arena fixed_arena_;
    __nv_bfloat16* dev_hc_cur_ = nullptr;
    __nv_bfloat16* dev_pending_hc_ = nullptr;
    __nv_bfloat16* dev_ckpt_hc_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_tok_in_ = nullptr;
    int32_t* dev_draft_tokens_ = nullptr;
    int32_t* dev_override_tokens_ = nullptr;
    int64_t* dev_pos_steps_ = nullptr;
    float* dev_draft_logits_ = nullptr;

    cuda::Arena scratch_arena_;

    cuda::PinnedHost io_pinned_;
    int32_t* host_tok_stage_ = nullptr;
    int64_t* host_pos_stage_ = nullptr;
    int32_t* host_override_stage_ = nullptr;
    int32_t* host_step_tok_ = nullptr;

    model::GraphCache<int, std::monostate, 8> draft_graphs_;

    int pending_hc_pos_ = -1;
    int ckpt_hc_pos_ = -1;
    bool has_checkpoint_ = false;
    std::vector<int32_t> ckpt_ctx_meta_;
};

class HybridMtpDrafter final : public draft::Drafter {
  public:
    HybridMtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~HybridMtpDrafter() noexcept override = default;

    HybridMtpDrafter(const HybridMtpDrafter&) = delete;
    HybridMtpDrafter& operator=(const HybridMtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    std::string_view display_name() const noexcept override {
        return "Qwen4 MTP + Suffix drafter";
    }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override {
        return std::max(mtp_.max_tokens(), draft::k_suffix_max_tokens);
    }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return mtp_.proposal_buffers(); }

    void reset(Stream stream) override;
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
    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    void resize_ctx(int fitted_ctx_tokens) { mtp_.resize_ctx(fitted_ctx_tokens); }

  private:
    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept;

    MtpDrafter mtp_;
    draft::SuffixIndex suffix_;
    uint64_t fingerprint_hash_ = 0;
};

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen4Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens);

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens);

}  // namespace seppia::models::qwen4
