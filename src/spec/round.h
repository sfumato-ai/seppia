#pragma once

#include "core/scope.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "seppia/sampling.h"
#include "seppia/spec.h"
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

class SpecGate;

struct RoundSink {
    virtual ~RoundSink() = default;
    virtual bool before_round(int /*pos_tokens*/, int /*max_verify_tokens*/) { return true; }
    virtual bool after_round(int /*new_pos_tokens*/,
                             std::span<const int32_t> /*committed_tokens*/) {
        return true;
    }
    virtual std::chrono::steady_clock::time_point now() {
        return std::chrono::steady_clock::now();
    }
    virtual SpecGate* gate() noexcept { return nullptr; }
};

inline constexpr float k_cascade_pass2_discount = 0.78f;
inline constexpr double k_min_gate_timing_ms = 0.05;
inline constexpr int k_min_wide_draft_tokens = 15;
inline constexpr int k_max_spec_step_rows = 128;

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

struct TreeMetaEma {
    spec::TreeDraftMeta last{};
    float ema_exp_5 = 0.0f;
    float ema_exp_8 = 0.0f;
    float ema_depth7 = 0.0f;
    bool has_meta = false;

    static constexpr float k_alpha = 0.35f;

    static constexpr float meta_evict_exp(const spec::TreeDraftMeta& meta) noexcept {
        return meta.probe_count > 0 ? meta.probe_exp_tokens[0] : 0.0f;
    }

    static constexpr float meta_full_exp(const spec::TreeDraftMeta& meta) noexcept {
        return (meta.probe_count > 0 && meta.probe_count <= spec::k_max_tree_probes)
                   ? meta.probe_exp_tokens[meta.probe_count - 1]
                   : 0.0f;
    }

    void reset() noexcept { *this = {}; }

    void harvest(const spec::TreeDraftMeta& meta) noexcept {
        const float exp_evict = meta_evict_exp(meta);
        const float exp_full = meta_full_exp(meta);
        if (exp_evict <= 0.0f || exp_full <= 0.0f) return;
        last = meta;
        if (!has_meta) {
            ema_exp_5 = exp_evict;
            ema_exp_8 = exp_full;
            ema_depth7 = meta.deep_prob;
            has_meta = true;
        } else {
            ema_exp_5 += k_alpha * (exp_evict - ema_exp_5);
            ema_exp_8 += k_alpha * (exp_full - ema_exp_8);
            ema_depth7 += k_alpha * (meta.deep_prob - ema_depth7);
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
    bool tree_meta_ready = false;
    bool stream_synced = false;
    spec::TreeDraftMeta tree_meta{};
    spec::Proposal overlapped_prop{};
};

struct VerifyMode {
    VerifyCaps caps = VerifyCaps::none;
    bool allow_branching_tree = true;
    int prepared_wide_rows = -1;
};
static_assert(std::is_trivially_copyable_v<VerifyMode>);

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

struct BatchStepPlan {
    int exec_rows = 1;
    int capture_slots = 1;
    bool use_batch_tree = false;
    bool use_device_trees = false;
    bool use_device_drafts = false;
    nn::BatchRequest effective_req{};
};

BatchStepPlan plan_batch_step(const nn::BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets = {}) noexcept;

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept;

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

struct WideVerifyConfig {
    int max_decode_m = 8;
    int min_wide_draft_tokens = 15;
    int max_wide_draft_tokens = k_suffix_wide_max_tokens;
    bool allow_sampled = true;

    constexpr int bucket_draft_tokens(int draft_tokens) const noexcept {
        if (draft_tokens < min_wide_draft_tokens) return 0;
        const int clamped = std::min(draft_tokens, max_wide_draft_tokens);
        if (clamped >= 127) return 127;
        if (clamped >= 63) return 63;
        if (clamped >= 31) return 31;
        return 15;
    }

    int plan(const spec::Drafter& drafter, std::span<int32_t> draft_out,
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
                                            (allow_sampled && temperature > 0.0f)
                                                ? -temperature
                                                : (allow_sampled ? 0.0f : temperature));
        if (constraint != nullptr && raw > 0) {
            raw = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(draft_out.data(), static_cast<std::size_t>(raw)));
        }
        if (out_raw_tokens != nullptr) *out_raw_tokens = raw;
        return bucket_draft_tokens(raw);
    }
};

static_assert(std::is_trivially_copyable_v<WideVerifyConfig>);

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

struct TreeHwConfig {
    bool base_hw_ready = false;
    bool has_modifiers = false;
    bool has_forced = false;
    int min_tree_nodes = 8;
};

static_assert(std::is_trivially_copyable_v<TreeHwConfig>);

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

struct MtpCalibratedChainInput {
    bool stochastic = false;
    bool embed_on_host = false;
    bool enable_calibrated_chain = false;
    bool has_pruned_head = false;
    bool has_spill_moe = false;
    bool min_confidence_explicit = false;
    bool max_tokens_explicit = false;
    bool has_cost_model = false;
    float min_confidence = 0.0f;
    int steps = 0;
};
static_assert(std::is_trivially_copyable_v<MtpCalibratedChainInput>);

constexpr bool should_run_mtp_calibrated_chain(const MtpCalibratedChainInput& in) noexcept {
    if (in.stochastic || in.embed_on_host || !in.enable_calibrated_chain || in.steps <= 1 ||
        !in.has_pruned_head || in.has_spill_moe) {
        return false;
    }
    const bool explicit_min_conf = in.min_confidence_explicit && in.min_confidence > 0.0f;
    const bool calibrated = !explicit_min_conf && !in.max_tokens_explicit && in.has_cost_model;
    return explicit_min_conf || calibrated;
}

struct TreeModeScope {
    spec::Drafter& drafter;
    ~TreeModeScope() noexcept { drafter.set_tree_config(spec::TreeConfig{.enabled = false}); }
};

}  // namespace seppia::spec
