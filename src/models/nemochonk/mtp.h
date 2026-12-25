#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/memory.h"
#include "models/common/graph.h"
#include "models/common/spec/mtp_pool.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/common/spec/window.h"
#include "models/nemochonk/internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::nemochonk {

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path);

struct MtpWeights {
    cuda::Heap heap;
    MtpConfig cfg{};
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_pre_exp_norm = nullptr;
    const float* out_norm = nullptr;
    DsaWeights dsa{};
    bool has_indexer = false;
    DenseFfnWeights dense_ffn{};
    LatentMoeWeights moe{};
    uint64_t hash = 0;
};

std::unique_ptr<MtpWeights> load_mtp_weights(const NemochonkRuntime& rt,
                                             const draft::Settings& settings, Stream stream);

class MtpDrafter final : public draft::Drafter {
  public:
    MtpDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "NemoChonk MTP drafter"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override { return max_steps_; }
    std::size_t workspace_bytes() const noexcept override {
        return slot_pool_.pool_bytes() + batch_staging_.workspace_bytes() +
               batch_scratch_arena_.capacity_bytes() + draft_head_q4_bytes_ +
               io_arena_.capacity_bytes();
    }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    draft::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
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
    std::span<const int32_t> context_tokens() const noexcept override { return ctx_tokens_; }
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;
    void clear_caches() override;

    void bind_policy(draft::DraftCostModel* policy) noexcept { policy_ = policy; }
    void set_deterministic_policy(bool deterministic) noexcept {
        deterministic_policy_ = deterministic;
    }
    std::span<const float> last_step_probs() const noexcept {
        return std::span<const float>(last_step_probs_.data(),
                                      static_cast<std::size_t>(last_step_prob_count_));
    }
    std::span<const int32_t> last_proposed_tokens() const noexcept {
        return std::span<const int32_t>(host_prop_tokens_.data(),
                                        static_cast<std::size_t>(last_step_prob_count_));
    }
    double last_draft_step_ms() const noexcept { return last_draft_step_ms_; }
    void set_active_steps(int steps) noexcept;
    int active_steps() const noexcept { return active_steps_; }
    int initial_steps() const noexcept { return initial_steps_; }
    bool max_tokens_explicit() const noexcept { return max_tokens_explicit_; }
    int kv_pos() const noexcept { return kv_pos_; }
    bool shortlist_escalated_128k() const noexcept { return shortlist_escalated_128k_; }
    void observe_shortlist_tokens(std::span<const int32_t> tokens) noexcept;
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);
    void sync_last_hidden(const uint16_t* h_dev, int token_pos, int32_t token_id, Stream stream);

    void emit_single_step(nn::Ctx& c, const int32_t* tok_dev, const __nv_bfloat16* h_in_dev,
                          int rows, int pos0, const int64_t* pos_dev, bool is_prefill,
                          bool sparse_dsa, __nv_bfloat16* h_out_dev, float* logits_out,
                          int32_t* argmax_out, bool use_pruned_argmax,
                          const weights::Dense* lm_head_override = nullptr,
                          int dsa_horizon_blocks = 0, float* max_prob_out = nullptr,
                          int32_t slot_id = 0);

  private:
    struct HostStepSlot {
        int32_t tok[k_max_decode_m];
        int64_t pos[k_max_decode_m * 2];
        int32_t prop_count;
    };
    struct StepOutHost {
        int32_t tok = 0;
        float prob = 0.0f;
    };
    static_assert(sizeof(StepOutHost) == 8 && std::is_trivially_copyable_v<StepOutHost>);
    static constexpr int k_host_stage_slots = 16;

    struct BatchHeads {
        const weights::Dense* d0 = nullptr;
        const weights::Dense* d1 = nullptr;
        bool use_pruned_d0 = false;
        bool use_pruned_d1 = false;
        uint16_t flags = 0;
    };

    MtpSlotPoolSpec make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                   int requested_slots = 1) const noexcept;
    BatchHeads select_batch_heads(int steps, bool greedy, bool sparse,
                                  bool allow_128k_escalation, Stream stream);
    void bind_slot0_pointers() noexcept;
    void allocate_batch_scratch();
    HostStepSlot& next_host_stage() noexcept;
    void upload_step_tokens(std::span<const int32_t> tokens, Stream stream);
    void upload_step_pos_pair(int64_t pos, Stream stream);
    void upload_prop_count(int count, Stream stream);
    void alloc_kv_and_buffers(int max_ctx_tokens, Stream stream);
    void ensure_prompt_tok_cap(int tokens);
    const weights::Dense& ensure_draft_lm_head(Stream stream);
    void feed_pairs_slot(int32_t slot_id, const int32_t* tok_dev, const __nv_bfloat16* h_dev,
                         int count, int start_kv_pos, bool is_prefill, Stream stream);
    void feed_pairs(const int32_t* tok_dev, const __nv_bfloat16* h_dev, int count, int start_kv_pos,
                    bool is_prefill, Stream stream);
    void note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                          const uint16_t* taps_bf16_dev, int start_token_pos, Stream stream);
    void finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream);
    void emit_batch_head(nn::Ctx& c, int exec_slots, int step_idx,
                         nn::Tensor<const __nv_bfloat16> h_final, bool stochastic,
                         bool use_pruned_argmax, const weights::Dense* lm_head_override,
                         int pruned_vocab_limit = 0) const;
    void emit_batch_step(nn::Ctx& c, int rows, int bucket_slots, int step_idx,
                         const int32_t* tok_dev, const __nv_bfloat16* host_emb_dev,
                         const __nv_bfloat16* h_in_dev, const kernels::SlotInput* slots_dev,
                         bool keys_only, bool sparse_dsa, int dsa_horizon_blocks,
                         __nv_bfloat16* h_out_dev, bool stochastic, bool use_pruned_argmax,
                         const weights::Dense* lm_head_override) const;
    void emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, bool sparse_dsa,
                            int dsa_horizon_blocks, bool stochastic, bool use_pruned_d0,
                            bool use_pruned_d1, const weights::Dense* head_d0,
                            const weights::Dense* head_d1) const;
    int run_propose_chain(int32_t anchor_token, int base_kv_pos, int steps, float temperature,
                          uint64_t seed, Stream stream);

    NemochonkRuntime& rt_;
    std::unique_ptr<MtpWeights> weights_;
    int max_ctx_ = 0;
    int max_steps_ = k_mtp_default_depth;
    int active_steps_ = k_mtp_default_depth;
    int initial_steps_ = k_mtp_default_depth;
    bool max_tokens_explicit_ = false;
    float min_confidence_ = 0.0f;
    bool min_confidence_explicit_ = false;
    int kv_pos_ = 0;
    int ckpt_kv_pos_ = 0;
    kv::Format kv_fmt_ = kv::Format::fp8;
    std::size_t draft_head_q4_bytes_ = 0;
    uint64_t fingerprint_hash_ = 0;

    MtpSlotPool slot_pool_;
    MtpBatchStaging batch_staging_;
    bool slots_initialized_ = false;
    cuda::Arena batch_scratch_arena_;
    model::GraphCache<MtpGraphKey, std::monostate, 32> batch_graphs_;

    void* kv_k_ = nullptr;
    void* kv_v_ = nullptr;
    void* kv_aux_ = nullptr;
    uint8_t* idx_k_pool_ = nullptr;

    cuda::Arena draft_head_q4_arena_;
    weights::Dense draft_lm_head_128k_{};
    weights::Dense draft_lm_head_64k_{};
    bool draft_head_q4_attempted_ = false;
    uint64_t shortlist_high_mask_ = 0;
    int shortlist_obs_ = 0;
    int shortlist_win_pos_ = 0;
    bool shortlist_escalated_128k_ = false;

    cuda::Arena io_arena_;
    cuda::Arena prompt_tok_arena_;
    int32_t* dev_prompt_toks_ = nullptr;
    int prompt_tok_cap_ = 0;
    cuda::PinnedHost host_io_pinned_;
    HostStepSlot* host_stage_ = nullptr;
    uint32_t host_stage_idx_ = 0;
    StepOutHost* host_step_out_ = nullptr;
    int32_t* host_batch_tok_stage_ = nullptr;
    cuda::Event batch_tok_done_;
    bool batch_tok_in_flight_ = false;
    int32_t* dev_prop_tokens_ = nullptr;
    int32_t* dev_prop_count_ = nullptr;
    StepOutHost* dev_step_out_ = nullptr;
    int32_t* dev_step_tok_out_ = nullptr;
    float* dev_step_prob_ = nullptr;
    __nv_bfloat16* dev_last_h_ = nullptr;
    __nv_bfloat16* dev_ckpt_last_h_ = nullptr;
    __nv_bfloat16* dev_step_h_[2]{};
    int32_t* dev_step_tok_ = nullptr;
    int64_t* dev_step_pos_ = nullptr;
    float* dev_logits_ = nullptr;

    draft::DraftCostModel* policy_ = nullptr;
    bool deterministic_policy_ = false;
    std::array<int32_t, k_max_decode_m> host_prop_tokens_{};
    std::array<float, k_max_decode_m> last_step_probs_{};
    int last_step_prob_count_ = 0;
    double last_draft_step_ms_ = 0.0;

    std::vector<int32_t> ctx_tokens_;
    std::vector<int32_t> ckpt_tokens_;
    bool has_last_h_ = false;
    bool ckpt_has_last_h_ = false;
    bool has_checkpoint_ = false;
    int last_propose_kv_pos_ = -1;
    int32_t last_propose_anchor_ = -1;
};

static_assert(std::is_same_v<decltype(&MtpDrafter::clear_caches), void (MtpDrafter::*)()>);

class MtpHybridDrafter final : public SuffixHybridMixin<MtpDrafter> {
  public:
    MtpHybridDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens)
        : SuffixHybridMixin<MtpDrafter>("nemochonk_mtp_hybrid", settings, max_ctx_tokens, 0, rt,
                                        settings, max_ctx_tokens) {}

    std::string_view display_name() const noexcept override {
        return "NemoChonk MTP+Suffix hybrid drafter";
    }

    int max_tokens() const noexcept override { return k_max_decode_m - 1; }

    void reset(Stream stream) override {
        SuffixHybridMixin<MtpDrafter>::reset(stream);
        last_used_suffix_bypass_ = false;
        t_suf_ms_ = 0.0;
        t_neural_ms_ = 0.0;
        p_neural_ema_ = 0.55;
    }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        last_used_suffix_bypass_ = false;
        if (token_pos > 0) {
            solo_suffix().append(token_pos - 1, std::span<const int32_t>(&anchor_token, 1));
        }
        if (temperature <= 0.0f) {
            const draft::SuffixMatch sm =
                solo_suffix().lookup(std::min(k_max_decode_m - 1, draft::k_suffix_max_tokens));
            const bool bypass =
                sm.is_strong() ||
                (sm.count >= 2 &&
                 should_bypass_with_suffix(sm, p_neural_ema_, inner_.active_steps(),
                                           t_suf_ms_ > 0.0 ? t_suf_ms_ : 1.0,
                                           t_neural_ms_ > 0.0 ? t_neural_ms_ : 1.35));
            if (bypass && sm.count > 0) {
                last_used_suffix_bypass_ = true;
                return inner_.override_proposal(
                    std::span<const int32_t>(sm.tokens, static_cast<std::size_t>(sm.count)),
                    stream);
            }
        }
        return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        if (!verified_tokens.empty()) {
            solo_suffix().append(first_verified_pos, verified_tokens);
        }
        return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                              first_verified_pos, temperature, seed, stream);
    }

    bool last_used_suffix_bypass() const noexcept { return last_used_suffix_bypass_; }

    int extend_draft_with_suffix(std::span<const int32_t> neural_draft, int max_add,
                                 std::span<int32_t> out_extra) const noexcept {
        const double t_base = t_neural_ms_ > 0.0 ? t_neural_ms_ : 1.35;
        const double t_ext = t_base * 1.05;
        return extend_neural_draft(neural_draft, max_add, p_neural_ema_, t_base, t_ext, out_extra);
    }

    void observe_round_timing(bool used_suffix_bypass, double p_neural, double round_ms) noexcept {
        p_neural_ema_ = std::clamp(p_neural, 0.0, 1.0);
        if (!(round_ms > 0.0)) return;
        if (used_suffix_bypass) {
            t_suf_ms_ = t_suf_ms_ > 0.0 ? (0.8 * t_suf_ms_ + 0.2 * round_ms) : round_ms;
        } else {
            t_neural_ms_ = t_neural_ms_ > 0.0 ? (0.8 * t_neural_ms_ + 0.2 * round_ms) : round_ms;
        }
    }

    MtpDrafter& mtp() noexcept { return inner_; }
    const MtpDrafter& mtp() const noexcept { return inner_; }

  private:
    bool last_used_suffix_bypass_ = false;
    double t_suf_ms_ = 0.0;
    double t_neural_ms_ = 0.0;
    double p_neural_ema_ = 0.55;
};

}  // namespace seppia::models::nemochonk
