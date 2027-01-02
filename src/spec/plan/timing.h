#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "mem/pool.h"
#include "seppia/spec.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::spec {

inline constexpr int k_spec_min_draft_tokens = 2;
inline constexpr int k_batch_max_verify_rows = kernels::k_max_spec_verify_rows;
inline constexpr int k_offloaded_max_verify_rows = 32;
inline constexpr float k_cascade_pass2_discount = 0.78f;
inline constexpr double k_min_gate_timing_ms = 0.05;
inline constexpr int k_min_wide_draft_tokens = 15;
inline constexpr int k_max_spec_step_rows = 128;
inline constexpr int k_batch_suffix_burst_tokens = 12;

enum class SpecMode : uint8_t {
    auto_pick = 0,
    loopy = 1,
    fixed = 2,
};

std::optional<SpecMode> parse_spec_mode(std::string_view text) noexcept;

float cold_verify_ratio(bool is_moe, bool offloaded, int rows,
                        float spill_miss_rate = 0.0f) noexcept;

struct LatencyKey {
    int slots = 1;
    int rows = 1;
    bool is_tree = false;
    bool offloaded = false;

    constexpr bool operator==(const LatencyKey&) const noexcept = default;
};

struct LatencyTable {
    static constexpr int k_max_entries = 64;
    static constexpr int64_t k_stale_rounds = 64;
    static constexpr float k_offload_spill_shift = 0.08f;

    struct Entry {
        LatencyKey key{};
        float ema_ms = 0.0f;
        float samples = 0.0f;
        float spill_miss_rate = -1.0f;
        int64_t seen_round = 0;
        bool occupied = false;
    };

    std::array<Entry, k_max_entries> entries{};
    int count = 0;
    int64_t round_count = 0;

    void reset() noexcept;
    bool observe(LatencyKey key, float ms, bool was_graph_capture = false,
                 float spill_miss_rate = -1.0f) noexcept;
    float lookup(LatencyKey key, float spill_miss_rate = -1.0f) const noexcept;
    bool is_measured(LatencyKey key, float spill_miss_rate = -1.0f) const noexcept;
    float estimate_rows(LatencyKey key, bool is_moe, float spill_miss_rate) const noexcept;
};

struct RoundState {
    int slots = 1;
    int width = 1;
    float exp_tokens = 1.0f;
    float draft_ms = 0.0f;
    bool is_tree = false;
};

struct NextStep {
    int add_rows = 1;
    float marginal_prob = 0.0f;
    float step_prob = 0.0f;
    float extra_draft_ms = 0.0f;
    bool is_tree = false;
};

struct Timing {
    static constexpr int k_max_rows = kernels::k_max_spec_verify_rows;
    static constexpr int k_chance_bins = 9;
    static constexpr int k_evict_tree_rows = 5;
    static constexpr int k_cascade_bucket_rows = 16;
    static constexpr int k_min_batch_tree_nodes = 4;
    static constexpr int k_max_batch_tree_nodes = 8;
    static constexpr int k_batch_tree_slots = k_max_batch_tree_nodes - k_min_batch_tree_nodes + 1;

    bool is_moe = false;
    bool offloaded_experts = false;
    LatencyTable latency{};
    float scale_ms = 1.0f;
    float draft_pass_ms = 0.0f;
    float chain_step_ms = 0.0f;
    float extra_overhead_ms = 0.0f;
    std::array<std::array<std::array<float, k_chance_bins>, 2>, 2> chance_ok{};
    std::array<std::array<std::array<float, k_chance_bins>, 2>, 2> chance_trials{};
    std::array<std::array<float, k_batch_tree_slots>, 2> tree_accept_ema{};
    std::array<std::array<float, k_batch_tree_slots>, 2> tree_accept_samples{};
    std::array<float, 2> cascade_gain_sum{};
    std::array<float, 2> cascade_trials{};
    float batch_rate_ratio_num = 0.0f;
    float batch_rate_ratio_den = 0.0f;
    int batch_rate_slots = 0;
    int batch_plain_cooldown_rounds = 0;
    bool batch_reprobe = false;
    bool configured = false;

    void configure(bool is_moe_model = false, bool has_offloaded = false) noexcept;
    void reset() noexcept;

    bool is_configured() const noexcept { return configured; }
    bool has_offloaded_experts() const noexcept { return offloaded_experts; }
    bool is_batch_spec_paused() const noexcept { return batch_plain_cooldown_rounds > 0; }

    float verify_ms(int slots, int rows, bool is_tree,
                    float spill_miss_rate = 0.0f) const noexcept;
    float chain_step_cost_ms() const noexcept;
    float draft_pass_cost_ms() const noexcept;
    float extra_ms(const RoundState& cur, const NextStep& next,
                   float spill_miss_rate = 0.0f) const noexcept;

    float chain_chance_rate(int depth, float prob, bool stochastic = false) const noexcept;
    float best_chained_rate(bool stochastic = false) const noexcept;
    float cascade_expected_gain(float exp_tokens_base, bool stochastic = false) const noexcept;

    int pick_solo_tree_rows(float exp_tokens_alt, float exp_tokens_full, int alt_nodes,
                            int full_nodes, float spill_miss_rate = 0.0f) const noexcept;
    int pick_batch_tree_nodes(int active_slots, int max_nodes,
                              bool stochastic = false) const noexcept;

    void observe_latency(int slots, int rows, bool is_tree, float ms,
                         bool was_graph_capture = false, float spill_miss_rate = 0.0f) noexcept;
    void observe_draft_ms(int rows, bool is_tree, float draft_ms) noexcept;
    void observe_chain(std::span<const float> step_probs, int accepted_drafts, float draft_step_ms,
                       bool stochastic = false) noexcept;
    void observe_cascade_gain(int extra_accepted, bool stochastic = false) noexcept;
    void observe_batch_tree_accept(int tree_nodes, float mean_accepted_drafts_per_slot,
                                   bool stochastic = false) noexcept;
    void observe_batch_round(int active_slots, int committed_tokens, bool used_spec,
                             float round_ms) noexcept;
};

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
        (verify_row_cap > 0) ? std::min(verify_row_cap, kernels::k_max_spec_verify_rows) : 32;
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
    const int min_bucket = mem::pick_slot_bucket(active_slots) * 4;
    for (const int k : {4, 5, 6, 8}) {
        if (k > max_nodes || active_slots * k > verify_row_cap) continue;
        const int b = mem::pick_verify_bucket_rows(active_slots * k);
        if (b < min_bucket) continue;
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
    int capped_rows = std::min(max_verify_rows, kernels::k_max_spec_verify_rows);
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

constexpr WarmVerifyCaps plan_warm_verify_caps(int max_slots, int max_verify_rows,
                                               bool has_offloaded_experts) noexcept {
    const int clamped = mem::floor_verify_bucket_rows(max_verify_rows);
    const int solo = std::min(clamped, effective_verify_row_cap(1, clamped, has_offloaded_experts));
    const int upper_slots = std::min(std::max(1, max_slots), kernels::k_max_active_slots);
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
