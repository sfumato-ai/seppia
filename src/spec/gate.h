#pragma once

#include "nn/batch.h"
#include "seppia/spec.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

namespace seppia::spec {

inline constexpr int k_spec_min_draft_tokens = 2;
inline constexpr int k_batch_max_verify_rows = nn::k_max_spec_verify_rows;
inline constexpr int k_offloaded_max_verify_rows = 32;

constexpr int offloaded_slot_block_size(int active_slots) noexcept {
    return active_slots >= 9 ? 3
         : active_slots >= 5 ? 4
         : active_slots == 4 ? 5
         : active_slots == 3 ? 6
                             : 7;
}

constexpr int batch_tree_nodes(int active_slots, int verify_row_cap, int max_draft_tokens,
                               bool has_offloaded_experts = false) noexcept {
    if (active_slots < 2 || active_slots > kernels::k_max_batch_tree_slots ||
        max_draft_tokens < 3) {
        return 0;
    }
    const int eff_cap =
        (verify_row_cap > 0) ? std::min(verify_row_cap, nn::k_max_spec_verify_rows) : 32;
    int nodes = eff_cap / active_slots;
    if (has_offloaded_experts) {
        const int off_cap = (active_slots == 4) ? 5 : 6;
        if (nodes > off_cap) nodes = off_cap;
    }
    const int max_nodes = std::min(kernels::k_max_tree_nodes, max_draft_tokens + 1);
    if (nodes > max_nodes) nodes = max_nodes;
    return nodes >= 4 ? nodes : 0;
}

struct CanonicalBatchTreeWidths {
    std::array<int, 4> widths{};
    std::array<int, 4> buckets{};
    int count = 0;

    constexpr int floor_width(int cap) const noexcept {
        int best = 0;
        for (int i = 0; i < count; ++i) {
            const int w = widths[static_cast<std::size_t>(i)];
            if (w <= cap) best = w;
        }
        return best;
    }
};
static_assert(std::is_trivially_copyable_v<CanonicalBatchTreeWidths>);

constexpr CanonicalBatchTreeWidths canonical_batch_tree_widths(int active_slots, int verify_row_cap,
                                                               int max_nodes = 8) noexcept {
    CanonicalBatchTreeWidths out{};
    if (active_slots < 2 || verify_row_cap <= 0 || max_nodes < 4) return out;
    for (const int k : {4, 5, 6, 8}) {
        if (k > max_nodes || active_slots * k > verify_row_cap) continue;
        const int b = mem::pick_verify_bucket_rows(active_slots * k);
        if (out.count > 0 && out.buckets[static_cast<std::size_t>(out.count - 1)] == b) {
            out.widths[static_cast<std::size_t>(out.count - 1)] = k;
        } else if (out.count == 0 || out.widths[static_cast<std::size_t>(out.count - 1)] != k) {
            out.widths[static_cast<std::size_t>(out.count)] = k;
            out.buckets[static_cast<std::size_t>(out.count)] = b;
            ++out.count;
        }
    }
    return out;
}

constexpr int effective_verify_row_cap(int active_slots, int max_verify_rows,
                                       bool has_offloaded_experts) noexcept {
    if (active_slots <= 0 || max_verify_rows <= active_slots) {
        return std::max(0, active_slots);
    }
    int capped_rows = std::min(max_verify_rows, nn::k_max_spec_verify_rows);
    if (active_slots > 1) {
        capped_rows = std::min(capped_rows, k_batch_max_verify_rows);
    }
    if (has_offloaded_experts && active_slots > 1) {
        const int offloaded_cap =
            std::min(k_offloaded_max_verify_rows,
                     active_slots * offloaded_slot_block_size(active_slots));
        capped_rows = std::min(capped_rows, offloaded_cap);
    }
    return mem::floor_verify_bucket_rows(capped_rows);
}

struct WarmVerifyCaps {
    int solo_rows = 0;
    int batch_rows = 0;
};
static_assert(std::is_trivially_copyable_v<WarmVerifyCaps>);

inline constexpr int k_batch_suffix_burst_tokens = 12;

constexpr WarmVerifyCaps plan_warm_verify_caps(int max_slots, int max_verify_rows,
                                               bool has_offloaded_experts) noexcept {
    const int clamped = mem::floor_verify_bucket_rows(max_verify_rows);
    const int solo = std::min(clamped, effective_verify_row_cap(1, clamped, has_offloaded_experts));
    const int upper_slots = std::min(std::max(1, max_slots), nn::k_max_active_slots);
    int batch = std::min(clamped, effective_verify_row_cap(1, clamped, has_offloaded_experts));
    if (upper_slots >= 2) {
        batch = 0;
        for (int s = 2; s <= upper_slots; ++s) {
            batch = std::max(
                batch,
                std::min(clamped, effective_verify_row_cap(s, clamped, has_offloaded_experts)));
        }
    }
    return {solo, batch};
}

struct SlotDraftCandidate {
    int32_t slot_id = -1;
    int32_t max_allowed_drafts = 0;
    int32_t proposed_count = 0;
    bool has_neural = false;
    bool has_suffix = false;
    const float* step_probs = nullptr;
};
static_assert(std::is_trivially_copyable_v<SlotDraftCandidate>);

struct BatchWindowPlan {
    std::array<int32_t, nn::k_max_active_slots> chosen_drafts{};
    int total_rows = 0;
    int verify_bucket_rows = 0;
    bool use_spec = false;
};
static_assert(std::is_trivially_copyable_v<BatchWindowPlan>);

class DraftCostModel {
  public:
    static constexpr int k_max_rows = nn::k_max_spec_verify_rows;
    static constexpr int k_chance_bins = 9;
    static constexpr int k_evict_tree_rows = 5;
    static constexpr int k_full_tree_rows = 8;
    static constexpr int k_cascade_bucket_rows = 16;
    static constexpr int k_min_batch_tree_nodes = 4;
    static constexpr int k_max_batch_tree_nodes = 8;
    static constexpr int k_batch_tree_slots = k_max_batch_tree_nodes - k_min_batch_tree_nodes + 1;
    static constexpr double k_batch_breakeven_margin = 1.02;
    static constexpr int k_batch_breakeven_streak = 4;
    static constexpr int k_batch_breakeven_cooldown = 32;
    static constexpr double k_prior_chain_step_frac = 0.15;

    explicit DraftCostModel(bool has_offloaded_experts = false) noexcept;

    void configure(bool has_offloaded_experts) noexcept;
    void reset() noexcept;

    double cost_ms(int rows) const noexcept;
    double chain_chance_rate(int depth, float prob) const noexcept;
    double best_chained_rate() const noexcept;
    bool is_unmeasured(int rows) const noexcept;
    bool is_configured() const noexcept { return is_configured_; }
    bool has_offloaded_experts() const noexcept { return has_offloaded_experts_; }

    int pick_solo_tree_rows(float exp_tokens_5, float exp_tokens_8,
                            bool deterministic = false) const noexcept;
    [[maybe_unused]] int pick_solo_verify_width(int pos_tokens, int max_verify_nodes,
                                                std::span<const float> step_probs = {},
                                                float exp_tokens_5 = 0.0f,
                                                float exp_tokens_8 = 0.0f) const noexcept;
    int pick_batch_tree_nodes(int active_slots, int max_nodes,
                              bool deterministic = false) const noexcept;
    bool should_try_solo_cascade(float depth7_prob, float exp_tokens_8,
                                 bool deterministic = false) const noexcept;
    bool should_commit_solo_cascade(float exp_tokens_8, float exp_tokens_cascade,
                                    int cascade_bucket_rows,
                                    bool deterministic = false) const noexcept;
    bool should_continue_chain(int cur_depth, int max_depth, int cur_verify_rows,
                               int next_verify_rows, double exp_tokens, double run_prob,
                               double spent_draft_ms, bool deterministic = false) const noexcept;

    void observe_cost(int rows, double round_ms) noexcept;
    void observe_chain(std::span<const float> step_probs, int accepted_drafts,
                       double draft_step_ms) noexcept;
    void observe_batch_tree_accept(int tree_nodes, double mean_accepted_drafts_per_slot) noexcept;
    void observe_batch_spec_round(int active_slots, int committed_tokens, double round_ms) noexcept;
    void observe_batch_plain_round(int active_slots, double round_ms) noexcept;
    bool is_batch_spec_paused() const noexcept { return batch_plain_cooldown_rounds_ > 0; }
    int batch_plain_cooldown_rounds() const noexcept { return batch_plain_cooldown_rounds_; }
    int batch_low_breakeven_streak() const noexcept { return batch_low_breakeven_streak_; }
    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }

  private:
    static int chance_bin(float prob) noexcept;
    bool is_recent(int rows) const noexcept;
    double scaled_prior_shape(int rows) const noexcept;
    double base_cost(int rows) const noexcept;
    double base_cost_from(int rows, bool recent_only) const noexcept;

    bool has_offloaded_experts_ = false;
    bool is_configured_ = false;
    double scale_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
    int64_t round_count_ = 0;
    std::array<double, k_max_rows + 1> prior_shape_{};
    std::array<double, k_max_rows + 1> base_cost_{};
    std::array<double, k_max_rows + 1> base_samples_{};
    std::array<int64_t, k_max_rows + 1> seen_round_{};
    std::array<uint8_t, k_max_rows + 1> cold_skips_{};
    std::array<std::array<double, k_chance_bins>, 2> chance_ok_{};
    std::array<std::array<double, k_chance_bins>, 2> chance_trials_{};
    double chain_step_ms_ = 0.0;
    std::array<double, k_batch_tree_slots> tree_accept_ema_{};
    std::array<double, k_batch_tree_slots> tree_accept_samples_{};
    int batch_low_breakeven_streak_ = 0;
    int batch_plain_cooldown_rounds_ = 0;
};
static_assert(std::is_trivially_copyable_v<DraftCostModel>);

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots, int max_verify_rows,
                                  bool has_offloaded_experts = false, float min_cum_prob = 0.15f,
                                  int max_slots = nn::k_max_active_slots,
                                  const DraftCostModel* policy = nullptr) noexcept;

inline constexpr int k_spec_min_warm_rounds = 8;
inline constexpr int k_spec_default_plain_probe_rounds = 4;
inline constexpr int k_spec_default_confirm_rounds = 4;
inline constexpr int k_spec_default_paused_retry_rounds = 64;
inline constexpr int k_spec_default_low_accept_streak = 4;

enum class SpecGateMode : uint8_t {
    active = 0,
    plain_probe = 1,
    confirming = 2,
    paused = 3,
};

struct SpecGateConfig {
    int min_warm_rounds = k_spec_min_warm_rounds;
    int plain_probe_rounds = k_spec_default_plain_probe_rounds;
    int confirm_spec_rounds = k_spec_default_confirm_rounds;
    int paused_retry_rounds = k_spec_default_paused_retry_rounds;
    int min_low_accept_streak = k_spec_default_low_accept_streak;
    double min_accept_tokens = 0.15;
    double plain_lead_margin = 1.05;
    double plain_far_margin = 1.20;
    float min_confidence = 0.0f;
    float min_cum_confidence = 0.0f;
    float spill_min_miss_rate = 0.05f;
    float spill_max_miss_rate = 0.45f;
    bool adaptive_depth_enabled = false;
};
static_assert(std::is_trivially_copyable_v<SpecGateConfig>);

class SpecGate {
  public:
    SpecGate() noexcept = default;
    explicit SpecGate(SpecGateConfig cfg) noexcept;

    void configure(SpecGateConfig cfg) noexcept;
    const SpecGateConfig& config() const noexcept { return cfg_; }

    void reset_request() noexcept;
    void renew_lone_request(double anchor_plain_tok_s = 0.0) noexcept;

    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }

    void observe_spec_round(int proposed_draft_tokens, int accepted_draft_tokens,
                            double round_ms = 0.0) noexcept;
    void observe_plain_round(int emitted_tokens = 1, double round_ms = 0.0) noexcept;

    SpecGateMode mode() const noexcept { return mode_; }
    bool is_paused() const noexcept { return mode_ == SpecGateMode::paused; }
    bool is_probing_plain() const noexcept { return mode_ == SpecGateMode::plain_probe; }
    bool is_confirming() const noexcept { return mode_ == SpecGateMode::confirming; }
    bool is_warming() const noexcept {
        return mode_ == SpecGateMode::active && spec_rounds_ < cfg_.min_warm_rounds;
    }
    bool should_speculate() const noexcept {
        return mode_ == SpecGateMode::active || mode_ == SpecGateMode::confirming;
    }

    int spec_rounds() const noexcept { return spec_rounds_; }
    int paused_rounds() const noexcept { return paused_rounds_; }
    int low_accept_streak() const noexcept { return low_accept_streak_; }
    double accept_ema_tokens() const noexcept { return accept_ema_tokens_; }
    double spec_tok_s() const noexcept { return spec_tok_s_; }
    double plain_tok_s() const noexcept { return plain_tok_s_; }

    bool has_confidence_early_stop() const noexcept {
        return cfg_.min_confidence > 0.0f || cfg_.min_cum_confidence > 0.0f;
    }
    bool should_early_stop(float step_prob, float cumulative_prob) const noexcept;
    int trim_draft_by_confidence(std::span<const float> step_probs,
                                 int max_draft_tokens) const noexcept;

    int pick_draft_depth(int max_draft_tokens, bool max_tokens_explicit = false) const noexcept;

  private:
    void clear_request_state() noexcept;
    void evaluate_active_gate() noexcept;
    void finish_confirm_window() noexcept;
    void finish_plain_probe() noexcept;

    SpecGateConfig cfg_{};
    SpecGateMode mode_ = SpecGateMode::active;
    int spec_rounds_ = 0;
    int low_accept_streak_ = 0;
    int probe_rounds_ = 0;
    int confirm_rounds_ = 0;
    int paused_rounds_ = 0;
    int rounds_since_probe_ = 0;
    double accept_ema_tokens_ = 1.0;
    double spec_tok_s_ = 0.0;
    double plain_tok_s_ = 0.0;
    double probe_tokens_ = 0.0;
    double probe_ms_ = 0.0;
    double confirm_tokens_ = 0.0;
    double confirm_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};
static_assert(std::is_trivially_copyable_v<SpecGate>);

class BatchSpecGate {
  public:
    BatchSpecGate() noexcept = default;
    explicit BatchSpecGate(SpecGateConfig cfg) noexcept;

    void configure(SpecGateConfig cfg) noexcept;
    const SpecGateConfig& config() const noexcept { return cfg_; }

    void reset_all() noexcept;
    void bind_slot(int32_t slot_id, uint64_t request_id) noexcept;
    void release_slot(int32_t slot_id) noexcept;

    SpecGate& lone(int32_t slot_id, uint64_t request_id) noexcept;
    SpecGate& slot(int32_t slot_id, uint64_t request_id) noexcept;
    const SpecGate& slot_policy(int32_t slot_id) const noexcept;

    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }
    double lone_plain_anchor_tok_s() const noexcept { return lone_plain_anchor_tok_s_; }
    uint64_t lone_request_id() const noexcept { return lone_req_id_; }

  private:
    static std::size_t slot_index(int32_t slot_id) noexcept;
    void capture_lone_anchor(int32_t slot_id) noexcept;

    SpecGateConfig cfg_{};
    std::array<SpecGate, nn::k_max_active_slots> slots_{};
    std::array<uint64_t, nn::k_max_active_slots> slot_req_ids_{};
    uint64_t lone_req_id_ = 0;
    int32_t lone_slot_id_ = -1;
    double lone_plain_anchor_tok_s_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};
static_assert(std::is_trivially_copyable_v<BatchSpecGate>);

class MleDepthEstimator {
  public:
    void reset() noexcept {
        acc_num_ema_ = 0.0;
        acc_den_ema_ = 0.0;
        rounds_ = 0;
        bypass_rounds_ = 0;
    }

    void observe(int proposed_kd, int accepted_drafts) noexcept {
        if (proposed_kd <= 0) return;
        const int acc = std::clamp(accepted_drafts, 0, proposed_kd);
        acc_num_ema_ = 0.85 * acc_num_ema_ + static_cast<double>(acc);
        acc_den_ema_ = 0.85 * acc_den_ema_ + static_cast<double>(std::min(acc + 1, proposed_kd));
        ++rounds_;
    }

    double p_hat() const noexcept {
        if (acc_den_ema_ <= 1e-6) return 0.55;
        return std::clamp(acc_num_ema_ / acc_den_ema_, 0.0, 1.0);
    }

    void set_initial_depth(int depth) noexcept {
        initial_depth_ = std::clamp(depth, 1, 16);
    }

    [[maybe_unused]] int pick_depth(int base_max_kd, int active_slots, int64_t ctx_tokens,
                                    bool explicit_override) noexcept {
        if (base_max_kd <= 0) return 0;
        if (explicit_override) return base_max_kd;
        const double ctx_scale =
            (ctx_tokens > 131072)
                ? (1.0 / (1.0 + 0.35 * static_cast<double>(ctx_tokens - 131072) / 1048576.0))
                : 1.0;
        const int high_cap = std::max(
            1, static_cast<int>(std::floor(static_cast<double>(base_max_kd) * ctx_scale + 1e-9)));
        if (rounds_ < 2) {
            const int cold = active_slots <= 1 ? initial_depth_ : 1;
            return std::clamp(cold, 1, high_cap);
        }
        const double p = p_hat();
        int want = 0;
        if (active_slots <= 1) {
            if (p >= 0.72) {
                const double frac = std::clamp((p - 0.72) / 0.18, 0.0, 1.0);
                const int lo_hi = std::min(high_cap, 3);
                want = lo_hi +
                       static_cast<int>(std::lround(frac * static_cast<double>(high_cap - lo_hi)));
            } else if (p >= 0.48) {
                want = std::min(high_cap, 2);
            } else if (p >= 0.26) {
                want = 1;
            }
        } else if (active_slots <= 4) {
            if (p >= 0.78) {
                const double frac = std::clamp((p - 0.78) / 0.16, 0.0, 1.0);
                const int lo_hi = std::min(high_cap, 3);
                want = lo_hi +
                       static_cast<int>(std::lround(frac * static_cast<double>(high_cap - lo_hi)));
            } else if (p >= 0.54) {
                want = std::min(high_cap, 2);
            } else if (p >= 0.30) {
                want = 1;
            }
        } else {
            if (p >= 0.82) want = std::min(high_cap, 2);
            else if (p >= 0.26) want = 1;
        }
        if (want == 0) {
            ++bypass_rounds_;
            if ((bypass_rounds_ & 7) == 0) return std::min(high_cap, 1);
            return 0;
        }
        bypass_rounds_ = 0;
        return std::min(high_cap, want);
    }

    int rounds() const noexcept { return rounds_; }
    int bypass_rounds() const noexcept { return bypass_rounds_; }

  private:
    double acc_num_ema_ = 0.0;
    double acc_den_ema_ = 0.0;
    int rounds_ = 0;
    int bypass_rounds_ = 0;
    int initial_depth_ = 2;
};
static_assert(std::is_trivially_copyable_v<MleDepthEstimator>);

struct AutoSpecInput {
    spec::Kind drafter_kind = spec::Kind::none;
    bool has_dflash2_checkpoint = false;
    int checkpoint_block_size = 8;
    int max_dflash2_cascade_passes = 1;
    int model_max_verify_nodes = 16;
    int model_max_mtp_depth = 3;
    weights::QuantFormat drafter_format = weights::QuantFormat::bf16;

    bool drafter_kind_explicit = false;
    bool weight_format_explicit = false;
    bool max_tokens_explicit = false;
    int explicit_max_tokens = 0;
    std::string off_reason;
};

struct AutoSpecPlan {
    int max_verify_nodes = 8;
    int initial_mtp_depth = 2;
    weights::QuantFormat drafter_format = weights::QuantFormat::bf16;
    bool is_auto = true;
    std::string summary_label;
};

std::span<const weights::QuantFormat> dflash2_formats(weights::QuantFormat preferred,
                                                      bool explicit_format) noexcept;
std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan);
AutoSpecPlan plan_auto_spec_budget(const AutoSpecInput& in);

}  // namespace seppia::spec
