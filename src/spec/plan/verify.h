#pragma once

#include "core/scope.h"
#include "kernels/head/head.h"
#include "nn/dispatch.h"
#include "seppia/sampling.h"
#include "spec/plan/timing.h"
#include "spec/suffix.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::spec {

struct StopConfig {
    SpecMode mode = SpecMode::auto_pick;
    int max_width = 0;
    float min_prob = 0.05f;
    float throughput_margin = 1.05f;

    constexpr bool valid() const noexcept {
        const bool mode_ok =
            mode == SpecMode::auto_pick || mode == SpecMode::loopy || mode == SpecMode::fixed;
        if (!mode_ok || max_width < 1 || max_width > k_max_spec_step_rows) return false;
        if (use_min_prob() && !(min_prob >= 0.0f && min_prob <= 1.0f)) return false;
        if (use_throughput_policy() &&
            !(throughput_margin >= 1.0f && throughput_margin < 1e9f)) {
            return false;
        }
        return true;
    }

    constexpr bool use_min_prob() const noexcept { return mode != SpecMode::fixed; }
    constexpr bool use_throughput_policy() const noexcept { return mode == SpecMode::auto_pick; }
    constexpr bool use_breakeven_guard() const noexcept { return mode != SpecMode::fixed; }
};
static_assert(std::is_trivially_copyable_v<StopConfig>);

StopConfig make_stop_config(SpecMode mode, int max_width = k_max_spec_step_rows,
                            float min_prob = 0.05f, float margin = 1.05f) noexcept;

struct DraftBudget {
    StopConfig stops{};
    Timing* timing = nullptr;
    float spill_miss_rate = 0.0f;
    float neural_accept_ema = 1.5f;
    int wide_suffix_cap = k_suffix_wide_max_tokens;
    int low_accept_streak = 0;
    int breakeven_low_streak = 0;
    int cooldown_rounds = 0;
    int cooldown_escalations = 0;
    int spec_rounds = 0;
    bool reprobe_neural = false;
    bool wide_suffix_warm = false;

    void reset_slot(SpecMode mode = SpecMode::auto_pick, int max_width = k_max_spec_step_rows,
                    float min_prob = 0.05f) noexcept;
};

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
    int max_suffix_k = 0;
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

enum class RoundKind : uint8_t {
    plain = 0,
    neural_linear = 1,
    neural_tree = 2,
    suffix_short = 3,
    suffix_wide = 4,
};

struct RoundObs {
    int slots = 1;
    int verify_rows = 1;
    int draft_tokens = 0;
    int accepted_tokens = 0;
    float round_ms = 0.0f;
    float verify_ms = 0.0f;
    float draft_ms = 0.0f;
    float draft_step_ms = 0.0f;
    float spill_miss_rate = -1.0f;
    RoundKind kind = RoundKind::plain;
    bool stochastic = false;
    bool was_graph_capture = false;
    std::span<const float> chain_step_probs{};
};

bool should_continue(const DraftBudget& budget, const NextStep& next,
                     const RoundState& cur) noexcept;
bool should_try_cascade(const DraftBudget& budget, float depth_prob, float exp_tokens_base,
                        int base_nodes, int cascade_nodes, bool stochastic = false) noexcept;
bool should_commit_cascade(const DraftBudget& budget, float exp_tokens_base,
                           float exp_tokens_cascade, int base_nodes, int cascade_nodes) noexcept;
TreeCut pick_tree_cut(const DraftBudget& budget, const VerifyCaps& caps, bool greedy,
                      int max_tree_nodes = 16, int alt_tree_nodes = 0, int max_width = 4,
                      float tree_temp_greedy = 1.25f, float tree_temp_sampled = 1.60f,
                      float depth_decay = 0.95f) noexcept;
RoundPlan pick_round(const DraftBudget& budget, const RoundInput& in) noexcept;
BatchWindowPlan pick_batch_window(const DraftBudget& budget,
                                  std::span<const SlotDraftCandidate> slots, int row_cap,
                                  int max_slots = kernels::k_max_active_slots) noexcept;
void observe_round(DraftBudget& budget, const RoundObs& obs) noexcept;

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

enum class DraftDelivery : uint8_t {
    host = 0,
    device_handoff = 1,
    device_overlap = 2,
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
    DraftDelivery delivery = DraftDelivery::host;
    bool record_taps = false;
    bool allow_bg_ctx_proj = false;
    bool snap_mega_rollback = false;
    bool has_modifiers = false;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    kernels::head::SamplingParams sampling{};
    kernels::head::SamplerRng rng{};
    TokenConstraint* constraint = nullptr;
    std::span<const int32_t> forced_tokens{};

    bool constrain_round() const noexcept {
        return constraint != nullptr && constraint->is_active();
    }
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
    const bool may_activate_wide =
        constraint != nullptr && constraint->may_activate_within(min_wide_draft_tokens);
    const bool may_activate_cascade =
        constraint != nullptr &&
        constraint->may_activate_within(std::max(1, cascade_bucket_rows - 1));
    const bool may_activate_mega =
        constraint != nullptr && constraint->may_activate_within(std::max(1, tree_m - 1));
    g.allow_wide = !may_activate_wide && g.rem_spec > min_wide_draft_tokens;
    g.allow_cascade = !may_activate_cascade && g.rem_spec >= cascade_bucket_rows;
    g.allow_mega = !may_activate_mega && g.rem_spec >= tree_m;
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

}  // namespace seppia::spec
