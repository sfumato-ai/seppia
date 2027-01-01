#pragma once

#include "core/math.h"
#include "core/scope.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "mem/pool.h"
#include "nn/dispatch.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/sampling.h"
#include "seppia/spec.h"
#include "seppia/weights.h"
#include "spec/suffix.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::spec {

inline constexpr int k_spec_min_draft_tokens = 2;
inline constexpr int k_batch_max_verify_rows = kernels::k_max_spec_verify_rows;
inline constexpr int k_offloaded_max_verify_rows = 32;
inline constexpr float k_cascade_pass2_discount = 0.78f;
inline constexpr double k_min_gate_timing_ms = 0.05;
inline constexpr int k_min_wide_draft_tokens = 15;
inline constexpr int k_max_spec_step_rows = 128;

inline constexpr int k_mtp_max_batch_slots = 64;
inline constexpr int k_mtp_max_neural_slots = 64;
inline constexpr int k_mtp_max_batch_observe_rows = 128;
inline constexpr std::size_t k_mtp_pool_align_bytes = 256;

enum class SpecMode : uint8_t {
    auto_pick = 0,
    loopy = 1,
    fixed = 2,
};

std::optional<SpecMode> parse_spec_mode(std::string_view text) noexcept;

struct ArchPrior {
    int num_experts = 1;
    int top_k_experts = 1;
    float offloaded_expert_frac = 0.0f;
    bool has_recurrent_state = false;
    int ridge_rows = 32;
};
static_assert(std::is_trivially_copyable_v<ArchPrior>);

ArchPrior make_arch_prior(const ModelConfig& model, const gpu::Facts& facts,
                          float offloaded_expert_frac = 0.0f) noexcept;
float prior_verify_ratio(const ArchPrior& prior, int rows, float spill_miss_rate = 0.0f) noexcept;

struct LatencyKey {
    int slots = 1;
    int rows = 1;
    bool is_tree = false;
    bool offloaded = false;

    constexpr bool operator==(const LatencyKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<LatencyKey>);

struct LatencyTable {
    static constexpr int k_max_entries = 64;
    static constexpr int64_t k_stale_rounds = 64;
    static constexpr uint8_t k_cold_capture_skips = 2;

    struct Entry {
        LatencyKey key{};
        float ema_ms = 0.0f;
        float samples = 0.0f;
        int64_t seen_round = 0;
        uint8_t cold_skips = 0;
        bool occupied = false;
    };

    std::array<Entry, k_max_entries> entries{};
    int count = 0;
    int64_t round_count = 0;

    void reset() noexcept;
    bool observe(LatencyKey key, float ms, bool was_graph_capture = false) noexcept;
    float lookup(LatencyKey key) const noexcept;
    bool is_measured(LatencyKey key) const noexcept;
    float estimate_rows(int slots, int rows, bool is_tree, bool offloaded,
                        const ArchPrior& prior, float spill_miss_rate) const noexcept;
};
static_assert(std::is_trivially_copyable_v<LatencyTable>);

struct RoundState {
    int slots = 1;
    int width = 1;
    float exp_tokens = 1.0f;
    float draft_ms = 0.0f;
    bool is_tree = false;
};
static_assert(std::is_trivially_copyable_v<RoundState>);

struct NextStep {
    int add_rows = 1;
    float marginal_prob = 0.0f;
    float step_prob = 0.0f;
    float extra_draft_ms = 0.0f;
    bool is_tree = false;
};
static_assert(std::is_trivially_copyable_v<NextStep>);

struct Timing {
    static constexpr int k_max_rows = kernels::k_max_spec_verify_rows;
    static constexpr int k_chance_bins = 9;
    static constexpr int k_evict_tree_rows = 5;
    static constexpr int k_cascade_bucket_rows = 16;
    static constexpr int k_min_batch_tree_nodes = 4;
    static constexpr int k_max_batch_tree_nodes = 8;
    static constexpr int k_batch_tree_slots = k_max_batch_tree_nodes - k_min_batch_tree_nodes + 1;

    ArchPrior prior{};
    LatencyTable latency{};
    float scale_ms = 1.0f;
    float draft_pass_ms = 0.0f;
    float draft_tree64_extra_ms = 0.0f;
    float chain_step_ms = 0.0f;
    std::array<std::array<float, k_chance_bins>, 2> chance_ok{};
    std::array<std::array<float, k_chance_bins>, 2> chance_trials{};
    std::array<float, k_batch_tree_slots> tree_accept_ema{};
    std::array<float, k_batch_tree_slots> tree_accept_samples{};
    int batch_low_breakeven_streak = 0;
    int batch_plain_cooldown_rounds = 0;
    bool configured = false;

    void configure(const ArchPrior& p) noexcept;
    void reset() noexcept;

    bool is_configured() const noexcept { return configured; }
    bool has_offloaded_experts() const noexcept { return prior.offloaded_expert_frac > 0.0f; }
    bool is_batch_spec_paused() const noexcept { return batch_plain_cooldown_rounds > 0; }

    float verify_ms(int slots, int rows, bool is_tree, bool deterministic,
                    float spill_miss_rate = 0.0f) const noexcept;
    float draft_cost_ms(int rows, bool is_tree, bool deterministic) const noexcept;
    float extra_ms(const RoundState& cur, const NextStep& next, bool deterministic,
                   float spill_miss_rate = 0.0f) const noexcept;

    float chain_chance_rate(int depth, float prob) const noexcept;
    float best_chained_rate() const noexcept;

    int pick_solo_tree_rows(float exp_tokens_alt, float exp_tokens_full, int alt_nodes,
                            int full_nodes, bool deterministic = false,
                            float spill_miss_rate = 0.0f) const noexcept;
    int pick_batch_tree_nodes(int active_slots, int max_nodes,
                              bool deterministic = false) const noexcept;
    bool should_try_solo_cascade(float depth_prob, float exp_tokens_base, int base_nodes,
                                 int cascade_nodes, bool deterministic = false,
                                 float spill_miss_rate = 0.0f) const noexcept;
    bool should_commit_solo_cascade(float exp_tokens_base, float exp_tokens_cascade,
                                    int base_nodes, int cascade_nodes,
                                    bool deterministic = false,
                                    float spill_miss_rate = 0.0f) const noexcept;

    void observe_latency(int slots, int rows, bool is_tree, float ms,
                         bool was_graph_capture = false, float spill_miss_rate = 0.0f) noexcept;
    void observe_draft_ms(int rows, bool is_tree, float draft_ms) noexcept;
    void observe_chain(std::span<const float> step_probs, int accepted_drafts,
                       float draft_step_ms) noexcept;
    void observe_batch_tree_accept(int tree_nodes, float mean_accepted_drafts_per_slot) noexcept;
    void observe_batch_round(int active_slots, int committed_tokens, bool used_spec,
                             float round_ms) noexcept;
};
static_assert(std::is_trivially_copyable_v<Timing>);

struct MaxWidthStop {
    int max_width = 16;
};

struct MinProbStop {
    float min_prob = 0.05f;
};

struct ThroughputStop {
    float margin = 1.05f;
};

using StopRule = std::variant<MaxWidthStop, MinProbStop, ThroughputStop>;

struct StopList {
    static constexpr std::size_t k_max_rules = std::variant_size_v<StopRule>;
    std::array<StopRule, k_max_rules> items{};
    uint8_t count = 0;

    void set(StopRule rule) noexcept;
    void clear() noexcept { count = 0; }
    std::span<const StopRule> span() const noexcept { return {items.data(), count}; }

    template <class T>
    const T* find() const noexcept {
        for (uint8_t i = 0; i < count && i < k_max_rules; ++i) {
            if (const auto* p = std::get_if<T>(&items[i])) return p;
        }
        return nullptr;
    }
};
static_assert(std::is_trivially_copyable_v<StopList>);

StopList make_default_stops(SpecMode mode, int max_width = k_max_spec_step_rows,
                            float min_prob = 0.05f, float margin = 1.05f) noexcept;

struct DraftBudget {
    StopList stops{};
    Timing* timing = nullptr;
    float accept_scale = 1.0f;
    float spill_miss_rate = 0.0f;
    bool deterministic = false;
    int wide_suffix_cap = k_suffix_wide_max_tokens;
    int low_accept_streak = 0;
    int cooldown_rounds = 0;
    int spec_rounds = 0;

    void reset_slot(SpecMode mode = SpecMode::auto_pick, int max_width = k_max_spec_step_rows,
                    float min_prob = 0.05f) noexcept;
    float effective_accept_scale() const noexcept;
};
static_assert(std::is_trivially_copyable_v<DraftBudget>);

enum class VerifyCaps : uint32_t {
    none = 0,
    tree_greedy = 1u << 0,
    tree_topk = 1u << 1,
    tree_dense = 1u << 2,
    solo_mega_graph = 1u << 3,
    wide_linear_verify = 1u << 4,
    device_draft_handoff = 1u << 5,
    device_overlap = 1u << 6,
    cascade_two_pass = 1u << 7,
    sealed_kv_wide = 1u << 8,
    wide_sampled = 1u << 9,
};

constexpr VerifyCaps operator|(VerifyCaps a, VerifyCaps b) noexcept {
    return static_cast<VerifyCaps>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

constexpr VerifyCaps operator&(VerifyCaps a, VerifyCaps b) noexcept {
    return static_cast<VerifyCaps>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

constexpr bool has_cap(VerifyCaps caps, VerifyCaps bit) noexcept {
    return (static_cast<uint32_t>(caps) & static_cast<uint32_t>(bit)) != 0u;
}

enum class RoundChoice : uint8_t {
    plain = 0,
    neural = 1,
    suffix_short = 2,
    suffix_wide = 3,
};

struct RoundInput {
    bool has_neural = false;
    bool neural_supports_tree = false;
    bool neural_allows_stochastic_suffix = false;
    bool can_wide_verify = false;
    bool stochastic = false;
    int max_decode_m = 8;
    int max_wide_rows = 0;
    int rem_ctx_tokens = 0;
    int rem_gen_tokens = 0;
    int min_stochastic_suffix_len = 8;
    float neural_exp_tokens = 2.5f;
    SuffixWideMatch suffix_match{};
};
static_assert(std::is_trivially_copyable_v<RoundInput>);

struct RoundPlan {
    RoundChoice choice = RoundChoice::plain;
    int draft_tokens = 0;
    int verify_rows = 1;
    bool commit_neural_only = false;
    bool pass_suffix_hint = false;
};
static_assert(std::is_trivially_copyable_v<RoundPlan>);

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
    std::array<int32_t, kernels::k_max_active_slots> chosen_drafts{};
    int total_rows = 0;
    int verify_bucket_rows = 0;
    bool use_spec = false;
};
static_assert(std::is_trivially_copyable_v<BatchWindowPlan>);

struct RoundObs {
    int slots = 1;
    int verify_rows = 1;
    int draft_tokens = 0;
    int accepted_tokens = 0;
    float expected_accepted = 0.0f;
    float round_ms = 0.0f;
    float verify_ms = 0.0f;
    float draft_ms = 0.0f;
    float draft_step_ms = 0.0f;
    float spill_miss_rate = -1.0f;
    bool is_tree = false;
    bool is_wide_suffix = false;
    bool was_graph_capture = false;
    std::span<const float> chain_step_probs{};
};

bool allow_step(const StopRule& rule, const DraftBudget& budget, const NextStep& next,
                const RoundState& cur) noexcept;
bool should_continue(const DraftBudget& budget, const NextStep& next,
                     const RoundState& cur) noexcept;
TreeCut pick_tree_cut(const DraftBudget& budget, const VerifyCaps& caps, bool greedy,
                      int max_tree_nodes = 16, int alt_tree_nodes = 0, int max_width = 4,
                      float tree_temp_greedy = 1.25f, float tree_temp_sampled = 1.60f,
                      float depth_decay = 0.95f) noexcept;
RoundPlan pick_round(const DraftBudget& budget, const RoundInput& in) noexcept;
BatchWindowPlan pick_batch_window(const DraftBudget& budget,
                                  std::span<const SlotDraftCandidate> slots, int row_cap,
                                  int max_slots = kernels::k_max_active_slots) noexcept;
void observe_round(DraftBudget& budget, const RoundObs& obs) noexcept;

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

inline constexpr int k_batch_suffix_burst_tokens = 12;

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

struct RoundSink {
    virtual ~RoundSink() = default;
    virtual bool before_round(int /*pos_tokens*/, int /*max_verify_tokens*/) { return true; }
    virtual bool after_round(int /*new_pos_tokens*/,
                             std::span<const int32_t> /*committed_tokens*/,
                             int /*round_draft_tokens*/ = 0) {
        return true;
    }
    virtual std::chrono::steady_clock::time_point now() {
        return std::chrono::steady_clock::now();
    }
};

enum class VerifyPath : uint8_t {
    linear = 0,
    tree,
    mega,
    wide,
    cascade,
    forced,
};

constexpr bool is_tree_path(VerifyPath path) noexcept {
    return path == VerifyPath::tree || path == VerifyPath::mega;
}

constexpr float tree_exp_tokens(const spec::TreeNodeStats& stats, int max_nodes) noexcept {
    if (stats.actual_nodes <= 0) return 0.0f;
    const int n = std::min({stats.actual_nodes, max_nodes, spec::k_max_tree_nodes});
    if (n <= 0) return 0.0f;
    float sum = 1.0f;
    for (int i = 1; i < n; ++i) sum += stats.node_true_prob[i];
    return sum;
}

constexpr float tree_deep_prob(const spec::TreeNodeStats& stats) noexcept {
    const int n = std::min(stats.actual_nodes, spec::k_max_tree_nodes);
    if (n <= 1 || stats.spine_len <= 1) return 0.0f;
    const int target_depth = stats.spine_len - 1;
    float best = 0.0f;
    for (int i = 1; i < n; ++i) {
        if (static_cast<int>(stats.node_depth[i]) == target_depth &&
            stats.node_true_prob[i] > best) {
            best = stats.node_true_prob[i];
        }
    }
    return best;
}

constexpr float tree_exp_spine(const spec::TreeNodeStats& stats) noexcept {
    const int n = std::min(stats.actual_nodes, spec::k_max_tree_nodes);
    if (n <= 0 || stats.spine_len <= 0) return 0.0f;
    float sum = 1.0f;
    for (int d = 1; d < stats.spine_len; ++d) {
        float best = 0.0f;
        for (int i = 1; i < n; ++i) {
            if (static_cast<int>(stats.node_depth[i]) == d && stats.node_true_prob[i] > best) {
                best = stats.node_true_prob[i];
            }
        }
        sum += best;
    }
    return sum;
}

struct TreeMetaEma {
    spec::TreeNodeStats last{};
    float ema_exp_alt = 0.0f;
    float ema_exp_full = 0.0f;
    float ema_deep_prob = 0.0f;
    bool has_meta = false;

    static constexpr float k_alpha = 0.35f;

    static constexpr float meta_evict_exp(const spec::TreeNodeStats& stats,
                                          int evict_nodes = 5) noexcept {
        if (stats.actual_nodes <= 0) return 0.0f;
        const int p0 = (evict_nodes >= 4 && evict_nodes < stats.actual_nodes)
                           ? evict_nodes
                           : std::max(4, (stats.actual_nodes * 5) / 8);
        return tree_exp_tokens(stats, std::min(p0, stats.actual_nodes));
    }

    static constexpr float meta_full_exp(const spec::TreeNodeStats& stats) noexcept {
        return tree_exp_tokens(stats, stats.actual_nodes);
    }

    void reset() noexcept { *this = {}; }

    void harvest(const spec::TreeNodeStats& stats, int evict_nodes = 5) noexcept {
        const float exp_evict = meta_evict_exp(stats, evict_nodes);
        const float exp_full = meta_full_exp(stats);
        if (exp_evict <= 0.0f || exp_full <= 0.0f) return;
        last = stats;
        const float dp = tree_deep_prob(stats);
        if (!has_meta) {
            ema_exp_alt = exp_evict;
            ema_exp_full = exp_full;
            ema_deep_prob = dp;
            has_meta = true;
        } else {
            ema_exp_alt += k_alpha * (exp_evict - ema_exp_alt);
            ema_exp_full += k_alpha * (exp_full - ema_exp_full);
            ema_deep_prob += k_alpha * (dp - ema_deep_prob);
        }
    }
};
static_assert(std::is_trivially_copyable_v<TreeMetaEma>);

struct StateCommit {
    int round_pos = 0;
    int verified_rows = 1;
    int raw_accepted_rows = 1;
    int keep_rows = 1;
    int keep_emitted = 1;
    VerifyPath path = VerifyPath::linear;
    bool is_terminal = false;
    bool record_taps = false;
    bool truncated = false;
    bool used_device_overlap = false;
    kernels::TreeCommit tree_commit{};
    std::span<const int32_t> batch_tokens{};
    std::span<const int32_t> committed_tokens{};
};

struct VerifyStepRequest {
    int pos = 0;
    int m = 1;
    int exec_rows = 1;
    int generated_tokens = 0;
    std::span<const int32_t> tokens{};
    const int32_t* dev_draft_tokens = nullptr;
    const void* tree_spec_dev = nullptr;
    const spec::Proposal* proposal = nullptr;
    VerifyPath path = VerifyPath::linear;
    bool is_device_handoff = false;
    bool is_device_overlap = false;
    bool record_taps = false;
    bool allow_bg_ctx_proj = false;
    bool snap_mega_rollback = false;
    bool constrain_round = false;
    bool has_modifiers = false;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    kernels::head::SamplingParams sampling{};
    kernels::head::SamplerRng rng{};
    TokenConstraint* constraint = nullptr;
    std::span<const int32_t> forced_tokens{};
};

struct VerifyStepOutcome {
    int accepted = 0;
    int verified_rows = 0;
    int32_t next_token = 0;
    std::array<int32_t, k_max_spec_step_rows + 1> emitted{};
    bool emitted_filled = false;
    kernels::TreeCommit commit{};
    const uint16_t* taps_dev = nullptr;
    uint64_t rng_counter_after = 0;
    bool was_graph_capture = false;
    bool used_device_overlap = false;
    bool is_tree_actual = false;
    bool tree_stats_ready = false;
    spec::TreeNodeStats tree_stats{};
    spec::Proposal overlapped_prop{};
};

inline bool match_forced_draft(std::span<const int32_t> tokens, int k_draft,
                               std::span<const int32_t> forced_tokens, int generated_tokens,
                               VerifyStepOutcome& out) noexcept {
    int acc = 0;
    const int base = std::max(0, generated_tokens);
    const int lim =
        std::min(std::max(0, k_draft), std::max(0, static_cast<int>(tokens.size()) - 1));
    while (acc < lim && static_cast<std::size_t>(base + acc) < forced_tokens.size() &&
           tokens[static_cast<std::size_t>(acc + 1)] ==
               forced_tokens[static_cast<std::size_t>(base + acc)]) {
        out.emitted[static_cast<std::size_t>(acc)] = tokens[static_cast<std::size_t>(acc + 1)];
        ++acc;
    }
    out.accepted = acc;
    if (static_cast<std::size_t>(base + acc) < forced_tokens.size()) {
        out.next_token = forced_tokens[static_cast<std::size_t>(base + acc)];
        out.emitted[static_cast<std::size_t>(acc)] = out.next_token;
        out.emitted_filled = true;
        return true;
    }
    return false;
}

struct WideVerifyPlan {
    int chunk_cap = 128;
    std::size_t vram_floor_bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t align_bytes = 256;
    const char* oom_note_detail = "insufficient free VRAM for wide suffix verify buffers";
};
static_assert(std::is_trivially_copyable_v<WideVerifyPlan>);

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline void validate_sampled_token(int32_t token_id, int vocab_size) {
    if (token_id < 0 || token_id >= vocab_size) {
        throw std::runtime_error("invalid_logits");
    }
}

inline void validate_sampled_tokens(std::span<const int32_t> tokens, int vocab_size) {
    for (int32_t token_id : tokens) validate_sampled_token(token_id, vocab_size);
}

inline kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

inline int clip_constrained_draft(TokenConstraint* constraint,
                                  std::span<const int32_t> draft_tokens) {
    if (constraint == nullptr || draft_tokens.empty()) return static_cast<int>(draft_tokens.size());
    const int mark = constraint->checkpoint();
    const core::ScopeExit rollback{[constraint, mark] { constraint->rollback_to(mark); }};
    const bool was_active = constraint->is_active();
    int valid_tokens = 0;
    for (int32_t token_id : draft_tokens) {
        if (!constraint->try_accept(token_id)) break;
        if (!was_active && constraint->is_active()) break;
        ++valid_tokens;
    }
    return valid_tokens;
}

constexpr int bucket_wide_draft_tokens(int draft_tokens,
                                       int max_wide_rows = k_max_spec_step_rows) noexcept {
    const int max_draft = std::min(max_wide_rows - 1, k_suffix_wide_max_tokens);
    if (draft_tokens < k_min_wide_draft_tokens || max_draft < k_min_wide_draft_tokens) return 0;
    const int clamped = std::min(draft_tokens, max_draft);
    if (clamped >= 127) return 127;
    if (clamped >= 63) return 63;
    if (clamped >= 31) return 31;
    return 15;
}

struct SoloConstraintGate {
    bool constrain_round = false;
    bool has_pending_forced = false;
    bool may_activate_wide = false;
    bool may_activate_cascade = false;
    bool may_activate_mega = false;
    bool allow_wide = false;
    bool allow_cascade = false;
    bool allow_mega = false;
    int rem_force = -1;
    int rem_spec = 0;
};
static_assert(std::is_trivially_copyable_v<SoloConstraintGate>);

inline SoloConstraintGate eval_solo_constraint_gate(const TokenConstraint* constraint, int rem_gen,
                                                    int tree_m, int min_wide_draft_tokens,
                                                    int cascade_bucket_rows) noexcept {
    SoloConstraintGate g{};
    g.rem_force = constraint != nullptr ? constraint->remaining_before_forced_close() : -1;
    g.rem_spec = (g.rem_force >= 0) ? std::min(rem_gen, g.rem_force) : rem_gen;
    g.has_pending_forced = (constraint != nullptr && !constraint->pending_forced_tokens().empty());
    g.constrain_round = (constraint != nullptr && constraint->is_active());
    if (g.constrain_round || g.has_pending_forced) return g;
    g.may_activate_wide =
        constraint != nullptr && constraint->may_activate_within(min_wide_draft_tokens);
    g.may_activate_cascade =
        constraint != nullptr &&
        constraint->may_activate_within(std::max(1, cascade_bucket_rows - 1));
    g.may_activate_mega =
        constraint != nullptr && constraint->may_activate_within(std::max(1, tree_m - 1));
    g.allow_wide = !g.may_activate_wide && g.rem_spec > min_wide_draft_tokens;
    g.allow_cascade = !g.may_activate_cascade && g.rem_spec >= cascade_bucket_rows;
    g.allow_mega = !g.may_activate_mega && g.rem_spec >= tree_m;
    return g;
}

struct SpecRoundCommit {
    int emit_tokens = 0;
    int round_tokens = 0;
    bool hit_stop = false;
    bool constraint_truncated = false;
};
static_assert(std::is_trivially_copyable_v<SpecRoundCommit>);

inline SpecRoundCommit commit_spec_round_tokens(std::span<const int32_t> committed,
                                                int remaining_gen_tokens,
                                                std::span<const int32_t> stop_ids,
                                                TokenConstraint* constraint,
                                                bool all_rows_masked) {
    const int raw_acc = static_cast<int>(committed.size());
    const bool was_active = (constraint != nullptr && constraint->is_active());
    SpecRoundCommit out{};
    out.round_tokens = raw_acc;
    for (int i = 0; i < raw_acc; ++i) {
        if (out.emit_tokens >= remaining_gen_tokens) break;
        const int32_t tok = committed[static_cast<std::size_t>(i)];
        if (constraint != nullptr) {
            if (i == 0 || all_rows_masked) {
                constraint->accept(tok);
                constraint->commit();
            } else {
                const int mark = constraint->checkpoint();
                if (constraint->try_accept(tok)) {
                    constraint->commit();
                } else {
                    constraint->rollback_to(mark);
                    out.round_tokens = out.emit_tokens;
                    out.constraint_truncated = true;
                    break;
                }
            }
        }
        ++out.emit_tokens;
        if (is_stop_token(tok, stop_ids)) {
            out.hit_stop = true;
            break;
        }
        if (!all_rows_masked && !was_active && constraint != nullptr &&
            (constraint->is_active() || !constraint->pending_forced_tokens().empty()) &&
            i + 1 < raw_acc) {
            out.round_tokens = out.emit_tokens;
            out.constraint_truncated = true;
            break;
        }
    }
    return out;
}

struct PendingForcedStep {
    std::vector<int32_t> emitted;
    std::vector<int32_t> feed;
    bool hit_stop = false;
};

inline PendingForcedStep take_pending_forced_tokens(TokenConstraint* constraint, int32_t anchor,
                                                    int rem_gen, int rem_ctx,
                                                    std::span<const int32_t> stop_ids) {
    PendingForcedStep out{};
    if (constraint == nullptr || rem_gen <= 0 || rem_ctx <= 0) return out;
    const std::span<const int32_t> view = constraint->pending_forced_tokens();
    const int take = std::min({static_cast<int>(view.size()), rem_gen, rem_ctx});
    if (take <= 0) return out;
    const std::vector<int32_t> snapshot(view.begin(), view.begin() + take);
    out.emitted.reserve(static_cast<std::size_t>(take));
    for (int32_t ft : snapshot) {
        constraint->accept(ft);
        constraint->commit();
        out.emitted.push_back(ft);
        if (is_stop_token(ft, stop_ids)) {
            out.hit_stop = true;
            break;
        }
    }
    const std::size_t n = out.emitted.size();
    out.feed.reserve(n);
    out.feed.push_back(anchor);
    for (std::size_t i = 0; i + 1 < n; ++i) out.feed.push_back(out.emitted[i]);
    return out;
}

inline bool match_wide_slice(std::span<const int32_t> target_tokens,
                             std::span<const int32_t> batch_tokens, int off, int& acc_out,
                             int32_t& next_tok_out) noexcept {
    const int k_draft = static_cast<int>(batch_tokens.size()) - 1;
    const int slice_m = static_cast<int>(target_tokens.size());
    for (int j = 0; j < slice_m; ++j) {
        const int r = off + j;
        const int32_t tok = target_tokens[static_cast<std::size_t>(j)];
        if (r < k_draft) {
            if (tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                acc_out = r + 1;
            } else {
                next_tok_out = tok;
                return true;
            }
        } else {
            next_tok_out = tok;
        }
    }
    return false;
}

inline spec::Proposal make_greedy_proposal(const int32_t* tokens_dev, int count) noexcept {
    spec::Proposal p{};
    p.mode = spec::Mode::greedy_only;
    p.tokens_dev = tokens_dev;
    p.max_tokens = count;
    p.host_count = count;
    return p;
}

enum class MtpGraphMode : uint8_t {
    advance_full = 0,
    propose_full = 1,
    commit_kv = 2,
    batch_propose = 3,
    step_calibrated = 4,
};

struct MtpGraphPlan {
    uint64_t flags = 0;
    int draft_vocab = 0;
    uint8_t extra_bucket = 0;
};

struct MtpGraphKey {
    MtpGraphMode mode = MtpGraphMode::advance_full;
    int accepted = 0;
    int steps = 0;
    int draft_vocab = 0;
    const void* taps_ptr = nullptr;
    int exec_slots = 1;
    bool stochastic = false;
    uint16_t flags = 0;
    uint8_t extra_bucket = 0;
    const void* anchor_taps_ptr = nullptr;
    bool operator==(const MtpGraphKey&) const noexcept = default;
};

inline constexpr std::size_t k_mtp_max_warm_graph_plans = 16;

constexpr MtpGraphKey make_mtp_batch_graph_key(int steps, int exec_slots, bool stochastic,
                                               const MtpGraphPlan& plan) noexcept {
    return MtpGraphKey{
        MtpGraphMode::batch_propose,
        0,
        steps,
        plan.draft_vocab,
        nullptr,
        exec_slots,
        stochastic,
        static_cast<uint16_t>(plan.flags & 0xFFFFu),
        plan.extra_bucket,
        nullptr,
    };
}

inline std::size_t dedup_mtp_warm_plans(std::span<const MtpGraphPlan> plans, int steps,
                                        bool stochastic,
                                        std::span<MtpGraphPlan> out) noexcept {
    std::size_t written = 0;
    for (const MtpGraphPlan& plan : plans) {
        const MtpGraphKey key = make_mtp_batch_graph_key(steps, 1, stochastic, plan);
        bool seen = false;
        for (std::size_t j = 0; j < written; ++j) {
            if (make_mtp_batch_graph_key(steps, 1, stochastic, out[j]) == key) {
                seen = true;
                break;
            }
        }
        if (!seen && written < out.size()) {
            out[written++] = plan;
        }
    }
    return written;
}

inline constexpr std::array<int, 10> k_mtp_batch_slot_buckets = {
    1, 2, 4, 8, 12, 16, 24, 32, 48, k_mtp_max_batch_slots,
};

constexpr int bucket_mtp_batch_slots(int active) noexcept {
    if (active <= 1) return 1;
    if (active <= 2) return 2;
    if (active <= 4) return 4;
    if (active <= 8) return 8;
    if (active <= 12) return 12;
    if (active <= 16) return 16;
    if (active <= 24) return 24;
    if (active <= 32) return 32;
    if (active <= 48) return 48;
    return k_mtp_max_batch_slots;
}

struct MtpPlaneBytes {
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    std::size_t aux_bytes = 0;
    std::size_t extra_plane_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpPlaneBytes>);

struct MtpRingSizing {
    int slot0_ctx_tokens = 0;
    int extra_slot_ctx_tokens = 0;
    std::size_t extra_vram_budget_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpRingSizing>);

constexpr MtpRingSizing plan_mtp_ring_ctx(int fitted_ctx_tokens, int min_ctx_tokens,
                                          int page_tokens, std::size_t bytes_per_page,
                                          std::size_t usable_vram_bytes,
                                          std::size_t total_vram_bytes,
                                          int target_extra_slots = 15,
                                          std::size_t fixed_extra_slot_bytes = 0,
                                          std::size_t page_table_entry_bytes = 0) noexcept {
    const int eff_page = page_tokens > 0 ? page_tokens : 16;
    const int eff_min = math::align_up(std::max(min_ctx_tokens, eff_page), eff_page);
    const int eff_max = math::align_up(std::max(fitted_ctx_tokens, eff_min), eff_page);
    const int min_pages = std::max(1, eff_min / eff_page);
    const int max_pages = std::max(min_pages, eff_max / eff_page);

    if (bytes_per_page == 0 || (usable_vram_bytes == 0 && total_vram_bytes == 0)) {
        return MtpRingSizing{
            .slot0_ctx_tokens = max_pages * eff_page,
            .extra_slot_ctx_tokens = max_pages * eff_page,
            .extra_vram_budget_bytes = 0,
        };
    }

    const std::size_t slot0_budget = usable_vram_bytes / 4u;
    const std::size_t fit0 = slot0_budget / bytes_per_page;
    const int slot0_pages = static_cast<int>(
        std::clamp<std::size_t>(fit0, static_cast<std::size_t>(min_pages),
                                static_cast<std::size_t>(max_pages)));
    const std::size_t slot0_bytes = static_cast<std::size_t>(slot0_pages) * bytes_per_page;
    const std::size_t rem_vram =
        (usable_vram_bytes > slot0_bytes) ? (usable_vram_bytes - slot0_bytes) : 0u;
    const std::size_t extra_budget = rem_vram / 3u;

    const int eff_extra_slots = std::max(1, target_extra_slots);
    const std::size_t per_slot_budget = extra_budget / static_cast<std::size_t>(eff_extra_slots);
    const std::size_t fixed_aligned =
        fixed_extra_slot_bytes > 0
            ? math::align_up(fixed_extra_slot_bytes, k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t block_table_bytes =
        page_table_entry_bytes > 0
            ? math::align_up(static_cast<std::size_t>(slot0_pages) * page_table_entry_bytes,
                             k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t plane_align_slack = 4u * k_mtp_pool_align_bytes;
    const std::size_t per_slot_fixed = fixed_aligned + block_table_bytes + plane_align_slack;
    const std::size_t per_slot_kv_budget =
        (per_slot_budget > per_slot_fixed) ? (per_slot_budget - per_slot_fixed) : 0u;
    const std::size_t fit_extra = per_slot_kv_budget / bytes_per_page;
    const int extra_pages = static_cast<int>(
        std::clamp<std::size_t>(fit_extra, static_cast<std::size_t>(min_pages),
                                static_cast<std::size_t>(slot0_pages)));
    return MtpRingSizing{
        .slot0_ctx_tokens = slot0_pages * eff_page,
        .extra_slot_ctx_tokens = extra_pages * eff_page,
        .extra_vram_budget_bytes = extra_budget,
    };
}

struct MtpFootprintSpec {
    int fitted_ctx_tokens = 0;
    int min_ctx_tokens = 16;
    int page_tokens = 16;
    std::size_t bytes_per_page = 0;
    std::size_t fixed_extra_slot_bytes = 0;
    std::size_t page_table_entry_bytes = 0;
    int requested_slots = k_mtp_max_neural_slots;
    std::size_t usable_vram_bytes = 0;
    std::size_t total_vram_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MtpFootprintSpec>);

struct MtpFootprintPlan {
    MtpRingSizing ring{};
    std::size_t slot0_bytes = 0;
    std::size_t extra_slot_bytes = 0;
    int max_neural_slots = 1;
};
static_assert(std::is_trivially_copyable_v<MtpFootprintPlan>);

constexpr MtpFootprintPlan plan_mtp_footprint(const MtpFootprintSpec& in) noexcept {
    const int eff_req = std::clamp(in.requested_slots, 1, k_mtp_max_neural_slots);
    const int extra_slots = std::max(1, eff_req - 1);
    const MtpRingSizing ring = plan_mtp_ring_ctx(
        in.fitted_ctx_tokens, in.min_ctx_tokens, in.page_tokens, in.bytes_per_page,
        in.usable_vram_bytes, in.total_vram_bytes, extra_slots, in.fixed_extra_slot_bytes,
        in.page_table_entry_bytes);
    const int eff_page = in.page_tokens > 0 ? in.page_tokens : 16;
    const int slot0_pages = std::max(1, ring.slot0_ctx_tokens / eff_page);
    const int extra_pages = std::max(1, ring.extra_slot_ctx_tokens / eff_page);
    const std::size_t fixed_aligned =
        in.fixed_extra_slot_bytes > 0
            ? math::align_up(in.fixed_extra_slot_bytes, k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t bt_bytes =
        in.page_table_entry_bytes > 0
            ? math::align_up(static_cast<std::size_t>(slot0_pages) * in.page_table_entry_bytes,
                             k_mtp_pool_align_bytes)
            : std::size_t{0};
    const std::size_t slot0_bytes =
        static_cast<std::size_t>(slot0_pages) * in.bytes_per_page + fixed_aligned + bt_bytes +
        4u * k_mtp_pool_align_bytes;
    const std::size_t per_extra =
        static_cast<std::size_t>(extra_pages) * in.bytes_per_page + fixed_aligned + bt_bytes +
        4u * k_mtp_pool_align_bytes;
    return MtpFootprintPlan{
        .ring = ring,
        .slot0_bytes = slot0_bytes,
        .extra_slot_bytes = per_extra,
        .max_neural_slots = eff_req,
    };
}

struct MtpSlotPoolSpec {
    int max_slots = k_mtp_max_neural_slots;
    int min_slots = 2;
    int slot0_ctx_tokens = 4096;
    int extra_slot_ctx_tokens = 4096;
    MtpPlaneBytes slot0_planes{};
    MtpPlaneBytes extra_planes{};
    std::size_t pending_h_bytes = 0;
    std::size_t extra_vram_budget_bytes = 0;
    bool paged_kv = false;
    int kv_page_tokens = 16;
};
static_assert(std::is_trivially_copyable_v<MtpSlotPoolSpec>);

constexpr std::size_t mtp_plane_aligned_bytes(
    const MtpPlaneBytes& planes, std::size_t pending_h_bytes,
    std::size_t align_bytes = k_mtp_pool_align_bytes) noexcept {
    return (planes.k_bytes > 0 ? math::align_up(planes.k_bytes, align_bytes) : std::size_t{0}) +
           (planes.v_bytes > 0 ? math::align_up(planes.v_bytes, align_bytes) : std::size_t{0}) +
           (planes.aux_bytes > 0 ? math::align_up(planes.aux_bytes, align_bytes) : std::size_t{0}) +
           (planes.extra_plane_bytes > 0 ? math::align_up(planes.extra_plane_bytes, align_bytes)
                                         : std::size_t{0}) +
           (pending_h_bytes > 0 ? math::align_up(pending_h_bytes, align_bytes) : std::size_t{0});
}

constexpr std::size_t mtp_extra_slot_bytes(
    const MtpSlotPoolSpec& spec, std::size_t align_bytes = k_mtp_pool_align_bytes) noexcept {
    std::size_t bytes = mtp_plane_aligned_bytes(spec.extra_planes, spec.pending_h_bytes, align_bytes);
    if (spec.paged_kv && spec.kv_page_tokens > 0) {
        const int max_ctx = std::max(spec.slot0_ctx_tokens, spec.extra_slot_ctx_tokens);
        const int max_pages = std::max(1, math::ceil_div(std::max(1, max_ctx), spec.kv_page_tokens));
        bytes += math::align_up(static_cast<std::size_t>(max_pages) * sizeof(int32_t), align_bytes);
    }
    return bytes;
}

constexpr spec::SlotCaps plan_mtp_slot_caps(const MtpSlotPoolSpec& spec, int requested_slots,
                                             std::size_t usable_vram_bytes,
                                             int& out_slot_count) noexcept {
    const int max_slots = std::clamp(spec.max_slots, 1, k_mtp_max_neural_slots);
    const int min_slots = std::clamp(spec.min_slots, 1, max_slots);
    const int target_max =
        (requested_slots > 0) ? std::clamp(requested_slots, 1, max_slots) : max_slots;
    const int floor_slots = std::min(min_slots, target_max);

    const std::size_t per_extra = mtp_extra_slot_bytes(spec);
    int fitted = target_max;
    if (target_max > 1 && per_extra > 0) {
        const std::size_t budget =
            (spec.extra_vram_budget_bytes > 0)
                ? std::min(usable_vram_bytes, spec.extra_vram_budget_bytes)
                : usable_vram_bytes;
        const std::size_t extra_fit = budget / per_extra;
        const std::size_t clamped_extra =
            std::min(extra_fit, static_cast<std::size_t>(target_max - 1));
        fitted = 1 + static_cast<int>(clamped_extra);
    }
    out_slot_count = std::clamp(fitted, floor_slots, target_max);

    spec::SlotCaps caps{};
    caps.max_neural_slots = out_slot_count;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = per_extra;
    return caps;
}

struct MtpWindow {
    int max_ctx = 0;
    int pos_base = 0;

    int cell_of(int abs_pos) const noexcept { return abs_pos - pos_base; }

    bool contains(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return c >= 0 && c < max_ctx;
    }

    int remaining_from(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return (c >= 0 && c < max_ctx) ? (max_ctx - c) : 0;
    }

    void reset() noexcept { pos_base = 0; }

    int reanchor_for_prompt(int start_token_pos, int count) noexcept {
        if (max_ctx <= 0 || count <= 0) return 0;
        const int end_pos = start_token_pos + count - 1;
        if (start_token_pos >= pos_base && end_pos < pos_base + max_ctx) return 0;
        if (count <= max_ctx) {
            pos_base = std::max(0, start_token_pos);
            return 0;
        }
        const int keep = std::max(1, max_ctx / 2);
        const int skip = count - keep;
        pos_base = std::max(0, start_token_pos + skip);
        return skip;
    }

    void reanchor_at(int abs_pos) noexcept { pos_base = std::max(0, abs_pos); }

    std::array<int32_t, 2> encode_meta(int pending_hidden_pos) const noexcept {
        return {pending_hidden_pos, pos_base};
    }

    bool can_adopt_meta(std::span<const int32_t> meta) const noexcept {
        if (max_ctx <= 0 || meta.size() != 2) return false;
        const int pos = meta[0];
        const int base = meta[1];
        if (base < 0) return false;
        if (pos == -1) return base == 0;
        return pos >= base && (pos - base) < max_ctx;
    }

    bool decode_meta(std::span<const int32_t> meta, int& out_pos, int& out_base) const noexcept {
        if (!can_adopt_meta(meta)) return false;
        out_pos = meta[0];
        out_base = meta[1];
        return true;
    }
};

constexpr auto mtp_kv_scratch_probe_tokens(int chunk_cap) noexcept {
    return std::views::iota(1, std::max(0, chunk_cap) + 1);
}

}  // namespace seppia::spec
