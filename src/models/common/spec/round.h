#pragma once

#include "kernels/head/head.h"
#include "models/common/spec/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::models {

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
    struct RollbackGuard {
        TokenConstraint* target;
        int mark;
        ~RollbackGuard() noexcept {
            try {
                target->rollback_to(mark);
            } catch (...) {
            }
        }
    };
    const int mark = constraint->checkpoint();
    const RollbackGuard rollback_guard{constraint, mark};
    const bool was_active = constraint->is_active();
    int valid_tokens = 0;
    for (int32_t token_id : draft_tokens) {
        if (!constraint->try_accept(token_id)) break;
        if (!was_active && constraint->is_active()) break;
        ++valid_tokens;
    }
    return valid_tokens;
}

struct WideVerifyPolicy {
    int max_decode_m = 8;
    int min_wide_draft_tokens = 15;
    int max_wide_draft_tokens = draft::k_suffix_wide_max_tokens;
    bool allow_sampled = true;

    constexpr int bucket_draft_tokens(int draft_tokens) const noexcept {
        if (draft_tokens < min_wide_draft_tokens) return 0;
        const int clamped = std::min(draft_tokens, max_wide_draft_tokens);
        if (clamped >= 127) return 127;
        if (clamped >= 63) return 63;
        if (clamped >= 31) return 31;
        return 15;
    }

    int plan(const draft::Drafter& drafter, std::span<int32_t> draft_out,
             int wide_chunk_cap_tokens, int rem_ctx_tokens, int rem_gen_tokens,
             float temperature, TokenConstraint* constraint,
             int* out_raw_tokens = nullptr) const {
        if (out_raw_tokens != nullptr) *out_raw_tokens = 0;
        if (!allow_sampled && temperature > 0.0f) return 0;
        const int cap = std::min({max_wide_draft_tokens, static_cast<int>(draft_out.size()),
                                  wide_chunk_cap_tokens - 1, rem_ctx_tokens - 1,
                                  rem_gen_tokens - 1});
        const int min_cap = out_raw_tokens != nullptr ? max_decode_m : min_wide_draft_tokens;
        if (cap < min_cap) return 0;
        int raw = drafter.wide_draft_tokens(draft_out.first(static_cast<std::size_t>(cap)),
                                            allow_sampled ? 0.0f : temperature);
        if (constraint != nullptr && raw > 0) {
            raw = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(draft_out.data(), static_cast<std::size_t>(raw)));
        }
        if (out_raw_tokens != nullptr) *out_raw_tokens = raw;
        return bucket_draft_tokens(raw);
    }
};

static_assert(std::is_trivially_copyable_v<WideVerifyPolicy>);
static_assert(!std::is_polymorphic_v<WideVerifyPolicy>);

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
static_assert(!std::is_polymorphic_v<SoloConstraintGate>);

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

struct TreeHwConfig {
    bool base_hw_ready = false;
    bool has_modifiers = false;
    bool has_forced = false;
    int min_tree_nodes = 8;
};

static_assert(std::is_trivially_copyable_v<TreeHwConfig>);
static_assert(!std::is_polymorphic_v<TreeHwConfig>);

constexpr bool eval_tree_hw_ready(const TreeHwConfig& cfg, const SoloConstraintGate& gate,
                                  int rem_ctx_tokens) noexcept {
    return cfg.base_hw_ready && !cfg.has_modifiers && !cfg.has_forced && !gate.constrain_round &&
           !gate.has_pending_forced && !gate.may_activate_mega &&
           gate.rem_spec >= cfg.min_tree_nodes && rem_ctx_tokens >= cfg.min_tree_nodes;
}

struct SpecRoundCommit {
    int emit_tokens = 0;
    int round_tokens = 0;
    bool hit_stop = false;
    bool constraint_truncated = false;
};

static_assert(std::is_trivially_copyable_v<SpecRoundCommit>);
static_assert(!std::is_polymorphic_v<SpecRoundCommit>);

struct ForcedClosePlan {
    int emit_tokens = 0;
    bool hit_stop = false;
    bool continue_after = false;
};

static_assert(std::is_trivially_copyable_v<ForcedClosePlan>);
static_assert(!std::is_polymorphic_v<ForcedClosePlan>);

inline ForcedClosePlan plan_forced_close(std::span<const int32_t> forced_tokens,
                                         int remaining_gen_tokens, int remaining_ctx_tokens,
                                         std::span<const int32_t> stop_ids,
                                         bool cancelled) noexcept {
    ForcedClosePlan plan{};
    const int cap = std::min({static_cast<int>(forced_tokens.size()), remaining_gen_tokens,
                              remaining_ctx_tokens});
    for (int i = 0; i < cap; ++i) {
        ++plan.emit_tokens;
        if (is_stop_token(forced_tokens[static_cast<std::size_t>(i)], stop_ids)) {
            plan.hit_stop = true;
            break;
        }
    }
    plan.continue_after = !plan.hit_stop &&
                          plan.emit_tokens == static_cast<int>(forced_tokens.size()) &&
                          remaining_gen_tokens > plan.emit_tokens &&
                          remaining_ctx_tokens > plan.emit_tokens && !cancelled;
    return plan;
}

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

struct TreeModeGuard {
    draft::Drafter& drafter;
    ~TreeModeGuard() noexcept { drafter.set_tree_config(draft::TreeConfig{.enabled = false}); }
};

}  // namespace seppia::models
