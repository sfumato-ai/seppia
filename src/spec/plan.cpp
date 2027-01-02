#include "spec/plan/verify.h"

#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::spec {
namespace {

constexpr int k_max_window_candidates = 512;
constexpr float k_latency_alpha = 0.25f;
constexpr float k_scale_alpha = 0.25f;
constexpr float k_chance_decay = 0.98f;
constexpr float k_chance_prior_trials = 8.0f;
constexpr float k_tree_accept_alpha = 0.20f;
constexpr float k_tree_probe_samples = 2.0f;
constexpr float k_batch_breakeven_margin = 0.95f;
constexpr float k_batch_rate_decay = 0.90f;
constexpr float k_batch_rate_prior_w = 3.0f;
constexpr float k_batch_min_evidence = 2.5f;
constexpr float k_batch_rate_ratio_max = 3.0f;
constexpr int k_batch_breakeven_cooldown = 32;
constexpr int k_solo_breakeven_warmup_rounds = 2;
constexpr int k_solo_stochastic_breakeven_warmup_rounds = 6;
constexpr int k_solo_breakeven_streak = 4;
constexpr int k_solo_stochastic_breakeven_streak = 6;
constexpr float k_solo_breakeven_deadband = 1.05f;
constexpr float k_solo_clear_plain_lead = 1.15f;
constexpr int k_solo_cooldown_rounds = 16;
constexpr int k_solo_reprobe_cooldown_rounds = 64;
constexpr int k_resident_probe_min_rounds = 4;
constexpr int k_suffix_wide_min_match_len = 12;
constexpr float k_overhead_spike_clamp = 1.75f;
constexpr float k_latency_spike_clamp = 1.35f;
constexpr float k_latency_drop_ratio = 0.5f;
constexpr float k_latency_drop_alpha = 0.75f;
constexpr float k_prior_chain_step_frac = 0.15f;
constexpr float k_prior_draft_pass_frac = 0.12f;
constexpr float k_suffix_lookup_ms = 0.02f;
constexpr float k_evict_hysteresis = 1.05f;
constexpr float k_cascade_gain_decay = 0.95f;
constexpr float k_cascade_prior_w = 2.0f;
constexpr float k_batch_probe_avg_prob = 0.20f;

constexpr std::array<float, Timing::k_chance_bins - 1> k_chance_edges = {
    0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f};

constexpr std::array<float, Timing::k_chance_bins> k_chance_bin_priors = {
    0.15f, 0.40f, 0.60f, 0.75f, 0.85f, 0.925f, 0.965f, 0.9875f, 0.9975f};

struct StepCandidate {
    int16_t slot_index = 0;
    int16_t step_index = 0;
    float joint_prob = 0.0f;
};

int chance_bin(float prob) noexcept {
    int bin = 0;
    while (bin < Timing::k_chance_bins - 1 &&
           prob >= k_chance_edges[static_cast<std::size_t>(bin)]) {
        ++bin;
    }
    return bin;
}

float suffix_step_prob(const SuffixWideMatch& m) noexcept {
    if (m.count <= 0 || m.match_len <= 0) return 0.0f;
    const float k = m.from_corpus ? 0.35f : 0.75f;
    const float eff_len = static_cast<float>(std::max(1, m.match_len));
    float base = 1.0f - 1.0f / (1.0f + k * eff_len);
    if (m.total_ties > 1 && m.support > 0 && m.support < m.total_ties) {
        const float tie_ratio =
            static_cast<float>(m.support) / static_cast<float>(m.total_ties);
        base *= (0.75f + 0.25f * std::clamp(tie_ratio, 0.0f, 1.0f));
    }
    return std::clamp(base, 0.0f, 0.96f);
}

float suffix_expected_tokens(const SuffixWideMatch& m, int draft_k) noexcept {
    if (draft_k <= 0) return 1.0f;
    const float p = suffix_step_prob(m);
    if (!(std::isfinite(p) && p > 0.0f)) return 1.0f;
    float sum = 1.0f;
    float surv = 1.0f;
    for (int i = 0; i < draft_k; ++i) {
        surv *= p;
        sum += surv;
    }
    return sum;
}

std::string_view short_format_name(weights::QuantFormat fmt, bool is_mtp) noexcept {
    if (is_mtp && (fmt == weights::QuantFormat::int4 || fmt == weights::QuantFormat::nvfp4)) {
        return "q4";
    }
    return weights::name_of(fmt);
}

constexpr bool is_persistent_baseline(const LatencyKey& key) noexcept {
    return !key.offloaded && !key.is_tree &&
           (key.rows == key.slots || key.rows == mem::pick_slot_bucket(key.slots));
}

float offload_spill_rate(bool offloaded, float spill_miss_rate) noexcept {
    return (offloaded && std::isfinite(spill_miss_rate) && spill_miss_rate >= 0.0f)
               ? spill_miss_rate
               : -1.0f;
}

bool is_entry_fresh(const LatencyTable::Entry& e, int64_t round_count,
                    float spill_miss_rate) noexcept {
    if (!is_persistent_baseline(e.key) &&
        (round_count - e.seen_round) > LatencyTable::k_stale_rounds) {
        return false;
    }
    if (e.key.offloaded && spill_miss_rate >= 0.0f && e.spill_miss_rate >= 0.0f &&
        std::fabs(spill_miss_rate - e.spill_miss_rate) >= LatencyTable::k_offload_spill_shift) {
        return false;
    }
    return true;
}

}  // namespace

std::optional<SpecMode> parse_spec_mode(std::string_view text) noexcept {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(text));
    if (lower.empty() || lower == "auto") return SpecMode::auto_pick;
    if (lower == "loopy") return SpecMode::loopy;
    if (lower == "fixed") return SpecMode::fixed;
    return std::nullopt;
}

float cold_verify_ratio(bool is_moe, bool offloaded, int rows, float spill_miss_rate) noexcept {
    const int w = std::clamp(rows, 1, k_max_spec_step_rows);
    if (w <= 1) return 1.0f;
    const float slope = offloaded ? 0.14f : (is_moe ? 0.04f : 0.015f);
    const float miss = (std::isfinite(spill_miss_rate) && spill_miss_rate > 0.0f)
                           ? std::min(spill_miss_rate, 1.0f)
                           : 0.0f;
    return 1.0f + (slope + 0.15f * miss) * static_cast<float>(w - 1);
}

void LatencyTable::reset() noexcept {
    entries = {};
    count = 0;
    round_count = 0;
}

bool LatencyTable::observe(LatencyKey key, float ms, bool was_graph_capture,
                           float spill_miss_rate) noexcept {
    if (was_graph_capture || !(std::isfinite(ms) && ms > 0.0f) || key.slots < 1 || key.rows < 1) {
        return false;
    }
    const float eff_spill = offload_spill_rate(key.offloaded, spill_miss_rate);
    int slot = -1;
    int oldest_idx = 0;
    int64_t oldest_round = std::numeric_limits<int64_t>::max();
    int oldest_non_base_idx = -1;
    int64_t oldest_non_base_round = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < count; ++i) {
        auto& e = entries[static_cast<std::size_t>(i)];
        if (e.occupied && e.key == key) {
            slot = i;
            break;
        }
        if (e.seen_round < oldest_round) {
            oldest_round = e.seen_round;
            oldest_idx = i;
        }
        if (!is_persistent_baseline(e.key) && e.seen_round < oldest_non_base_round) {
            oldest_non_base_round = e.seen_round;
            oldest_non_base_idx = i;
        }
    }
    if (slot < 0) {
        if (count < k_max_entries) {
            slot = count++;
        } else {
            slot = (oldest_non_base_idx >= 0) ? oldest_non_base_idx : oldest_idx;
        }
        entries[static_cast<std::size_t>(slot)] = Entry{.key = key, .occupied = true};
    }
    Entry& e = entries[static_cast<std::size_t>(slot)];
    ++round_count;
    const bool expired = !is_entry_fresh(e, round_count, eff_spill);
    if (e.samples <= 0.0f || expired) {
        e.ema_ms = ms;
        e.samples = 1.0f;
        e.spill_miss_rate = eff_spill;
    } else {
        const bool sharp_drop = (e.samples >= 2.0f) && (ms < e.ema_ms * k_latency_drop_ratio);
        const float w =
            sharp_drop ? k_latency_drop_alpha : std::max(k_latency_alpha, 1.0f / (e.samples + 1.0f));
        const float clamped_ms =
            (e.samples >= 2.0f) ? std::min(ms, e.ema_ms * k_latency_spike_clamp) : ms;
        e.ema_ms = (1.0f - w) * e.ema_ms + w * clamped_ms;
        if (eff_spill >= 0.0f) {
            e.spill_miss_rate = (e.spill_miss_rate >= 0.0f)
                                    ? ((1.0f - w) * e.spill_miss_rate + w * eff_spill)
                                    : eff_spill;
        }
        e.samples += 1.0f;
    }
    e.seen_round = round_count;
    return true;
}

float LatencyTable::lookup(LatencyKey key, float spill_miss_rate) const noexcept {
    const float eff_spill = offload_spill_rate(key.offloaded, spill_miss_rate);
    for (int i = 0; i < count; ++i) {
        const Entry& e = entries[static_cast<std::size_t>(i)];
        if (e.occupied && e.key == key && e.samples > 0.0f &&
            is_entry_fresh(e, round_count, eff_spill)) {
            return e.ema_ms;
        }
    }
    return 0.0f;
}

bool LatencyTable::is_measured(LatencyKey key, float spill_miss_rate) const noexcept {
    return lookup(key, spill_miss_rate) > 0.0f;
}

float LatencyTable::estimate_rows(LatencyKey key, bool is_moe,
                                  float spill_miss_rate) const noexcept {
    const int clamped_rows = std::clamp(key.rows, 1, k_max_spec_step_rows);
    const LatencyKey exact{key.slots, clamped_rows, key.is_tree, key.offloaded};
    const float eff_spill = offload_spill_rate(exact.offloaded, spill_miss_rate);
    if (const float direct = lookup(exact, eff_spill); direct > 0.0f) return direct;

    auto find_neighbors = [&](bool recent_only, bool match_tree) -> float {
        int lo_r = 0;
        int hi_r = 0;
        int below_r = 0;
        float lo_ms = 0.0f;
        float hi_ms = 0.0f;
        float below_ms = 0.0f;
        for (int i = 0; i < count; ++i) {
            const Entry& e = entries[static_cast<std::size_t>(i)];
            if (!e.occupied || e.samples <= 0.0f) continue;
            if (e.key.slots != exact.slots || e.key.offloaded != exact.offloaded) continue;
            if (match_tree && e.key.is_tree != exact.is_tree) continue;
            if (recent_only && !is_entry_fresh(e, round_count, eff_spill)) {
                continue;
            }
            const int r = e.key.rows;
            if (r == clamped_rows) return e.ema_ms;
            if (r < clamped_rows) {
                if (r > lo_r) {
                    below_r = lo_r;
                    below_ms = lo_ms;
                    lo_r = r;
                    lo_ms = e.ema_ms;
                } else if (r > below_r) {
                    below_r = r;
                    below_ms = e.ema_ms;
                }
            } else if (hi_r == 0 || r < hi_r) {
                hi_r = r;
                hi_ms = e.ema_ms;
            }
        }
        if (lo_r > 0 && hi_r > 0) {
            const float t =
                static_cast<float>(clamped_rows - lo_r) / static_cast<float>(hi_r - lo_r);
            return lo_ms + (hi_ms - lo_ms) * t;
        }
        if (lo_r > 0 && below_r > 0) {
            const float slope = std::max(
                0.0f, (lo_ms - below_ms) / static_cast<float>(lo_r - below_r));
            return lo_ms + slope * static_cast<float>(clamped_rows - lo_r);
        }
        if (lo_r > 0) {
            return lo_ms * cold_verify_ratio(is_moe, exact.offloaded, clamped_rows, spill_miss_rate) /
                   std::max(1e-6f, cold_verify_ratio(is_moe, exact.offloaded, lo_r, spill_miss_rate));
        }
        if (hi_r > 0) {
            return hi_ms * cold_verify_ratio(is_moe, exact.offloaded, clamped_rows, spill_miss_rate) /
                   std::max(1e-6f, cold_verify_ratio(is_moe, exact.offloaded, hi_r, spill_miss_rate));
        }
        return 0.0f;
    };

    for (const bool recent_only : {true, false}) {
        if (const float est = find_neighbors(recent_only, true); est > 0.0f) return est;
        if (const float est = find_neighbors(recent_only, false); est > 0.0f) return est;
    }
    return 0.0f;
}

void Timing::configure(bool is_moe_model, bool has_offloaded) noexcept {
    is_moe = is_moe_model;
    offloaded_experts = has_offloaded;
    configured = true;
    reset();
}

void Timing::reset() noexcept {
    latency.reset();
    scale_ms = 1.0f;
    draft_pass_ms = 0.0f;
    chain_step_ms = 0.0f;
    extra_overhead_ms = 0.0f;
    for (auto& regime : chance_ok) {
        for (auto& row : regime) row.fill(0.0f);
    }
    for (auto& regime : chance_trials) {
        for (auto& row : regime) row.fill(0.0f);
    }
    for (auto& row : tree_accept_ema) row.fill(0.0f);
    for (auto& row : tree_accept_samples) row.fill(0.0f);
    cascade_gain_sum.fill(0.0f);
    cascade_trials.fill(0.0f);
    batch_rate_ratio_num = 0.0f;
    batch_rate_ratio_den = 0.0f;
    batch_rate_slots = 0;
    batch_plain_cooldown_rounds = 0;
    batch_reprobe = false;
}

float Timing::verify_ms(int slots, int rows, bool is_tree,
                        float spill_miss_rate) const noexcept {
    const int eff_slots = std::max(1, slots);
    const int eff_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    if (const float est = latency.estimate_rows(
            {eff_slots, eff_rows, is_tree, offloaded_experts}, is_moe, spill_miss_rate);
        std::isfinite(est) && est > 0.0f) {
        return est;
    }
    const float sc = (std::isfinite(scale_ms) && scale_ms > 0.0f) ? scale_ms : 1.0f;
    return std::max(1e-6f, sc * cold_verify_ratio(is_moe, offloaded_experts, eff_rows,
                                                  spill_miss_rate));
}

float Timing::chain_step_cost_ms() const noexcept {
    if (std::isfinite(chain_step_ms) && chain_step_ms > 0.0f) return chain_step_ms;
    return k_prior_chain_step_frac * verify_ms(1, 1, false, 0.0f);
}

float Timing::draft_pass_cost_ms() const noexcept {
    if (std::isfinite(draft_pass_ms) && draft_pass_ms > 0.0f) return draft_pass_ms;
    return k_prior_draft_pass_frac * verify_ms(1, 1, false, 0.0f);
}

float Timing::extra_ms(const RoundState& cur, const NextStep& next,
                       float spill_miss_rate) const noexcept {
    if (cur.width < 1 || next.add_rows < 1 || next.add_rows > k_max_spec_step_rows - cur.width) {
        return 0.0f;
    }
    const int next_w = cur.width + next.add_rows;
    const float cur_v = verify_ms(cur.slots, cur.width, cur.is_tree, spill_miss_rate);
    const float next_v = verify_ms(cur.slots, next_w, next.is_tree, spill_miss_rate);
    const float delta_v = std::max(0.0f, next_v - cur_v);
    const float delta_d =
        (std::isfinite(next.extra_draft_ms) && next.extra_draft_ms > 0.0f)
            ? next.extra_draft_ms
            : 0.0f;
    return delta_v + delta_d;
}

float Timing::chain_chance_rate(int depth, float prob, bool stochastic) const noexcept {
    const float clamped_f =
        (std::isfinite(prob) && prob >= 0.0f) ? std::min(prob, 1.0f) : 0.0f;
    const std::size_t regime = stochastic ? 1u : 0u;
    const std::size_t bucket = (depth > 0) ? 1u : 0u;
    const auto bi = static_cast<std::size_t>(chance_bin(clamped_f));
    return (chance_ok[regime][bucket][bi] + k_chance_prior_trials * clamped_f) /
           (chance_trials[regime][bucket][bi] + k_chance_prior_trials);
}

float Timing::best_chained_rate(bool stochastic) const noexcept {
    const std::size_t regime = stochastic ? 1u : 0u;
    float total_trials = 0.0f;
    float best_obs = 0.0f;
    for (int b = 0; b < k_chance_bins; ++b) {
        const auto bi = static_cast<std::size_t>(b);
        if (chance_trials[regime][1][bi] > 0.0f) {
            total_trials += chance_trials[regime][1][bi];
            const float rate =
                (chance_ok[regime][1][bi] + k_chance_prior_trials * k_chance_bin_priors[bi]) /
                (chance_trials[regime][1][bi] + k_chance_prior_trials);
            best_obs = std::max(best_obs, rate);
        }
    }
    const float prior_rate = k_chance_bin_priors[k_chance_bins - 1];
    if (total_trials <= 0.0f) return prior_rate;
    const float prior_weight = std::max(0.0f, k_chance_prior_trials - total_trials);
    return (total_trials * best_obs + prior_weight * prior_rate) / (total_trials + prior_weight);
}

float Timing::cascade_expected_gain(float exp_tokens_base, bool stochastic) const noexcept {
    const std::size_t regime = stochastic ? 1u : 0u;
    const float prior =
        std::isfinite(exp_tokens_base) ? std::clamp(exp_tokens_base - 1.0f, 0.5f, 8.0f) : 0.5f;
    return (cascade_gain_sum[regime] + k_cascade_prior_w * prior) /
           (cascade_trials[regime] + k_cascade_prior_w);
}

void Timing::observe_cascade_gain(int extra_accepted, bool stochastic) noexcept {
    if (extra_accepted < 0) return;
    const std::size_t regime = stochastic ? 1u : 0u;
    const float clamped = static_cast<float>(std::min(extra_accepted, 16));
    cascade_gain_sum[regime] = k_cascade_gain_decay * cascade_gain_sum[regime] + clamped;
    cascade_trials[regime] = k_cascade_gain_decay * cascade_trials[regime] + 1.0f;
}

int Timing::pick_solo_tree_rows(float exp_tokens_alt, float exp_tokens_full, int alt_nodes,
                                int full_nodes, float spill_miss_rate) const noexcept {
    const int eff_full = std::clamp(full_nodes, 4, k_max_tree_nodes);
    const int eff_alt = (alt_nodes >= 4 && alt_nodes < eff_full) ? alt_nodes : 0;
    if (eff_alt == 0 || !(std::isfinite(exp_tokens_alt) && exp_tokens_alt > 0.0f) ||
        !(std::isfinite(exp_tokens_full) && exp_tokens_full > 0.0f)) {
        return eff_full;
    }
    const float e_alt = exp_tokens_alt;
    const float e_full = std::max(e_alt, exp_tokens_full);
    constexpr float k_evict_probe_delta = 0.15f;
    if (!latency.is_measured({1, eff_alt, true, offloaded_experts}) &&
        (e_full - e_alt) < k_evict_probe_delta) {
        return eff_alt;
    }
    if (!latency.is_measured({1, eff_full, true, offloaded_experts}) &&
        (e_full - e_alt) >= k_evict_probe_delta) {
        return eff_full;
    }
    const float c_alt = verify_ms(1, eff_alt, true, spill_miss_rate);
    const float c_full = verify_ms(1, eff_full, true, spill_miss_rate);
    return (e_alt * c_full > e_full * c_alt * k_evict_hysteresis) ? eff_alt : eff_full;
}

int Timing::pick_batch_tree_nodes(int active_slots, int max_nodes, bool stochastic) const noexcept {
    if (is_batch_spec_paused()) return 0;
    const int cap = std::min(max_nodes, k_max_batch_tree_nodes);
    if (active_slots < 2 || cap < k_min_batch_tree_nodes) return 0;

    const CanonicalBatchTreeWidths canon =
        canonical_batch_tree_widths(active_slots, k_max_rows, k_max_batch_tree_nodes);
    int min_k = 0;
    int min_b = 0;
    int cap_k = 0;
    int cap_b = 0;
    for (int i = 0; i < canon.count; ++i) {
        const int k = canon.widths[static_cast<std::size_t>(i)];
        if (k < k_min_batch_tree_nodes || k > cap) continue;
        if (min_k == 0) {
            min_k = k;
            min_b = canon.buckets[static_cast<std::size_t>(i)];
        }
        cap_k = k;
        cap_b = canon.buckets[static_cast<std::size_t>(i)];
    }
    if (cap_k == 0) return 0;
    if (min_k == cap_k) return cap_k;

    auto lookup_ever = [&](LatencyKey key) noexcept -> float {
        for (int idx = 0; idx < latency.count; ++idx) {
            const auto& e = latency.entries[static_cast<std::size_t>(idx)];
            if (e.occupied && e.key == key && e.samples > 0.0f) return e.ema_ms;
        }
        return 0.0f;
    };

    const std::size_t regime = stochastic ? 1u : 0u;
    const auto lo_i = static_cast<std::size_t>(min_k - k_min_batch_tree_nodes);
    const auto hi_i = static_cast<std::size_t>(cap_k - k_min_batch_tree_nodes);
    const float min_ms = lookup_ever({active_slots, min_b, true, offloaded_experts});
    const float cap_ms = lookup_ever({active_slots, cap_b, true, offloaded_experts});
    if (tree_accept_samples[regime][lo_i] < k_tree_probe_samples || !(min_ms > 0.0f)) return min_k;
    if (tree_accept_samples[regime][hi_i] < k_tree_probe_samples || !(cap_ms > 0.0f)) return cap_k;

    const float lo_acc = tree_accept_ema[regime][lo_i];
    const float hi_acc = std::max(lo_acc, tree_accept_ema[regime][hi_i]);
    const float lo_rate = (1.0f + lo_acc) / min_ms;
    const float hi_rate = (1.0f + hi_acc) / cap_ms;
    return hi_rate >= lo_rate ? cap_k : min_k;
}

void Timing::observe_latency(int slots, int rows, bool is_tree, float ms,
                             bool was_graph_capture, float spill_miss_rate) noexcept {
    if (was_graph_capture || !(std::isfinite(ms) && ms > 0.0f)) return;
    const int eff_slots = std::max(1, slots);
    const int eff_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    const float eff_spill = offload_spill_rate(offloaded_experts, spill_miss_rate);
    if (!latency.observe({eff_slots, eff_rows, is_tree, offloaded_experts}, ms, was_graph_capture,
                         eff_spill)) {
        return;
    }
    const float ratio =
        std::max(1e-6f, cold_verify_ratio(is_moe, offloaded_experts, eff_rows, spill_miss_rate));
    const float implied_scale = ms / ratio;
    if (eff_slots == 1 && std::isfinite(implied_scale) && implied_scale > 0.0f) {
        if (latency.round_count <= 1) {
            scale_ms = implied_scale;
        } else {
            scale_ms = std::max(1e-6f, scale_ms + k_scale_alpha * (implied_scale - scale_ms));
        }
    }
}

void Timing::observe_draft_ms(int /*rows*/, bool /*is_tree*/, float draft_ms) noexcept {
    if (!(std::isfinite(draft_ms) && draft_ms > 0.0f)) return;
    draft_pass_ms = (draft_pass_ms > 0.0f)
                        ? ((1.0f - k_latency_alpha) * draft_pass_ms + k_latency_alpha * draft_ms)
                        : draft_ms;
}

void Timing::observe_chain(std::span<const float> step_probs, int accepted_drafts,
                           float draft_step_ms, bool stochastic) noexcept {
    const int n = static_cast<int>(step_probs.size());
    if (n <= 0) return;
    const std::size_t regime = stochastic ? 1u : 0u;
    const int clamped_acc = std::clamp(accepted_drafts, 0, n);
    const int tested = std::min(n, clamped_acc + 1);
    for (int i = 0; i < tested; ++i) {
        const float p = step_probs[static_cast<std::size_t>(i)];
        if (!std::isfinite(p)) continue;
        const float clamped_p = std::clamp(p, 0.0f, 1.0f);
        const std::size_t bucket = (i > 0) ? 1u : 0u;
        const auto bi = static_cast<std::size_t>(chance_bin(clamped_p));
        chance_ok[regime][bucket][bi] =
            k_chance_decay * chance_ok[regime][bucket][bi] + (i < clamped_acc ? 1.0f : 0.0f);
        chance_trials[regime][bucket][bi] = k_chance_decay * chance_trials[regime][bucket][bi] + 1.0f;
    }
    if (std::isfinite(draft_step_ms) && draft_step_ms > 0.0f) {
        chain_step_ms =
            (chain_step_ms > 0.0f)
                ? ((1.0f - k_latency_alpha) * chain_step_ms + k_latency_alpha * draft_step_ms)
                : draft_step_ms;
    }
}

void Timing::observe_batch_tree_accept(int tree_nodes, float mean_accepted_drafts_per_slot,
                                       bool stochastic) noexcept {
    if (tree_nodes < k_min_batch_tree_nodes || tree_nodes > k_max_batch_tree_nodes ||
        !std::isfinite(mean_accepted_drafts_per_slot)) {
        return;
    }
    const std::size_t regime = stochastic ? 1u : 0u;
    const auto ti = static_cast<std::size_t>(tree_nodes - k_min_batch_tree_nodes);
    const float clamped =
        std::clamp(mean_accepted_drafts_per_slot, 0.0f, static_cast<float>(tree_nodes - 1));
    const float samples = tree_accept_samples[regime][ti];
    if (samples <= 0.0f) {
        tree_accept_ema[regime][ti] = clamped;
    } else {
        const float alpha = stochastic ? (0.5f * k_tree_accept_alpha) : k_tree_accept_alpha;
        const float weight = std::max(alpha, 1.0f / (samples + 1.0f));
        tree_accept_ema[regime][ti] =
            (1.0f - weight) * tree_accept_ema[regime][ti] + weight * clamped;
    }
    tree_accept_samples[regime][ti] = samples + 1.0f;
}

void Timing::observe_batch_round(int active_slots, int committed_tokens, bool used_spec,
                                 float round_ms) noexcept {
    if (active_slots < 2) return;
    if (batch_rate_slots >= 2 && active_slots != batch_rate_slots) {
        batch_rate_slots = active_slots;
        batch_rate_ratio_num = 0.0f;
        batch_rate_ratio_den = 0.0f;
        batch_plain_cooldown_rounds = 0;
        batch_reprobe = false;
    }
    if (!used_spec) {
        if (batch_plain_cooldown_rounds > 0) --batch_plain_cooldown_rounds;
        return;
    }
    if (committed_tokens < active_slots || !(std::isfinite(round_ms) && round_ms > 0.0f)) {
        return;
    }
    float plain_ms = latency.lookup({active_slots, active_slots, false, offloaded_experts});
    if (plain_ms <= 0.0f) {
        const int plain_bucket = mem::pick_slot_bucket(active_slots);
        if (plain_bucket != active_slots) {
            plain_ms = latency.lookup({active_slots, plain_bucket, false, offloaded_experts});
        }
    }
    if (!(std::isfinite(plain_ms) && plain_ms > 0.0f)) return;
    batch_rate_slots = active_slots;
    const float spec_rate = static_cast<float>(committed_tokens) / round_ms;
    const float plain_rate = static_cast<float>(active_slots) / plain_ms;
    const float sample_ratio = std::clamp(spec_rate / plain_rate, 0.0f, k_batch_rate_ratio_max);
    if (batch_reprobe) {
        batch_reprobe = false;
        if (sample_ratio < k_batch_breakeven_margin) {
            batch_plain_cooldown_rounds = k_batch_breakeven_cooldown;
            batch_reprobe = true;
            batch_rate_ratio_num = 0.0f;
            batch_rate_ratio_den = 0.0f;
        } else {
            batch_rate_ratio_num = sample_ratio;
            batch_rate_ratio_den = 1.0f;
        }
        return;
    }
    batch_rate_ratio_num = k_batch_rate_decay * batch_rate_ratio_num + sample_ratio;
    batch_rate_ratio_den = k_batch_rate_decay * batch_rate_ratio_den + 1.0f;
    const float posterior = (batch_rate_ratio_num + k_batch_rate_prior_w) /
                            (batch_rate_ratio_den + k_batch_rate_prior_w);
    if (batch_rate_ratio_den >= k_batch_min_evidence && posterior < k_batch_breakeven_margin) {
        batch_plain_cooldown_rounds = k_batch_breakeven_cooldown;
        batch_reprobe = true;
        batch_rate_ratio_num = 0.0f;
        batch_rate_ratio_den = 0.0f;
    }
}

StopConfig make_stop_config(SpecMode mode, int max_width, float min_prob, float margin) noexcept {
    const bool mode_ok =
        mode == SpecMode::auto_pick || mode == SpecMode::loopy || mode == SpecMode::fixed;
    const SpecMode eff_mode = mode_ok ? mode : SpecMode::auto_pick;
    const int eff_w = std::clamp(max_width, 1, k_max_spec_step_rows);
    const float eff_p =
        (std::isfinite(min_prob) && min_prob >= 0.0f && min_prob <= 1.0f) ? min_prob : 0.05f;
    const float eff_m =
        (std::isfinite(margin) && margin >= 1.0f && margin < 1e9f) ? margin : 1.05f;
    return StopConfig{
        .mode = eff_mode,
        .max_width = eff_w,
        .min_prob = eff_p,
        .throughput_margin = eff_m,
    };
}

void DraftBudget::reset_slot(SpecMode mode, int max_width, float min_prob) noexcept {
    stops = make_stop_config(mode, max_width, min_prob);
    neural_accept_ema = 1.5f;
    wide_suffix_cap = k_suffix_wide_max_tokens;
    low_accept_streak = 0;
    breakeven_low_streak = 0;
    cooldown_rounds = 0;
    cooldown_escalations = 0;
    spec_rounds = 0;
    reprobe_neural = false;
    wide_suffix_warm = false;
}

bool should_continue(const DraftBudget& budget, const NextStep& next,
                     const RoundState& cur) noexcept {
    const StopConfig& stops = budget.stops;
    if (!stops.valid()) return false;
    if (cur.width < 1 || cur.width >= k_max_spec_step_rows || next.add_rows < 1 ||
        next.add_rows > k_max_spec_step_rows - cur.width) {
        return false;
    }
    if (stops.max_width < 2 || (cur.width + next.add_rows) > stops.max_width) return false;
    if (stops.use_min_prob()) {
        if (!(std::isfinite(next.step_prob) && next.step_prob >= 0.0f && next.step_prob <= 1.0f)) {
            return false;
        }
        if (next.step_prob < stops.min_prob) return false;
    }
    if (stops.use_throughput_policy()) {
        if (budget.timing == nullptr) return false;
        if (!(std::isfinite(cur.exp_tokens) && cur.exp_tokens > 0.0f)) return false;
        if (!(std::isfinite(next.marginal_prob) && next.marginal_prob > 0.0f)) return false;
        const float spill = budget.spill_miss_rate;
        const float base_v = budget.timing->verify_ms(cur.slots, cur.width, cur.is_tree, spill);
        const float spent_d =
            (std::isfinite(cur.draft_ms) && cur.draft_ms >= 0.0f) ? cur.draft_ms : 0.0f;
        const float cur_ms = base_v + spent_d;
        const float delta_ms = budget.timing->extra_ms(cur, next, spill);
        const float next_ms = cur_ms + delta_ms;
        if (!(std::isfinite(cur_ms) && cur_ms > 0.0f && std::isfinite(delta_ms) &&
              delta_ms >= 0.0f && std::isfinite(next_ms) && next_ms > 0.0f)) {
            return false;
        }
        const double lhs =
            static_cast<double>(cur.exp_tokens + next.marginal_prob) * static_cast<double>(cur_ms);
        const double rhs = static_cast<double>(cur.exp_tokens) * static_cast<double>(next_ms) *
                           static_cast<double>(stops.throughput_margin);
        if (!(std::isfinite(lhs) && std::isfinite(rhs) && lhs >= rhs)) return false;
    }
    return true;
}

bool should_try_cascade(const DraftBudget& budget, float depth_prob, float exp_tokens_base,
                        int base_nodes, int cascade_nodes, bool stochastic) noexcept {
    if (budget.timing == nullptr ||
        !(std::isfinite(depth_prob) && depth_prob > 0.0f && depth_prob <= 1.0f) ||
        !(std::isfinite(exp_tokens_base) && exp_tokens_base > 1.0f) || base_nodes < 1 ||
        cascade_nodes <= base_nodes || cascade_nodes > k_max_spec_step_rows) {
        return false;
    }
    const StopConfig& stops = budget.stops;
    if (!stops.valid() || cascade_nodes > stops.max_width) return false;
    if (stops.use_min_prob() && depth_prob < stops.min_prob) return false;
    if (!budget.timing->latency.is_measured(
            {1, cascade_nodes, false, budget.timing->offloaded_experts})) {
        return true;
    }
    const float pass_ms = budget.timing->draft_pass_cost_ms();
    const RoundState cur{
        .slots = 1,
        .width = base_nodes,
        .exp_tokens = exp_tokens_base,
        .draft_ms = pass_ms,
        .is_tree = true,
    };
    const NextStep next{
        .add_rows = cascade_nodes - base_nodes,
        .marginal_prob =
            depth_prob * budget.timing->cascade_expected_gain(exp_tokens_base, stochastic),
        .step_prob = depth_prob,
        .extra_draft_ms = pass_ms,
        .is_tree = false,
    };
    return should_continue(budget, next, cur);
}

bool should_commit_cascade(const DraftBudget& budget, float exp_tokens_base,
                           float exp_tokens_cascade, int base_nodes, int cascade_nodes) noexcept {
    if (budget.timing == nullptr ||
        !(std::isfinite(exp_tokens_base) && exp_tokens_base > 0.0f) ||
        !(std::isfinite(exp_tokens_cascade) && exp_tokens_cascade > exp_tokens_base) ||
        base_nodes < 1 || cascade_nodes <= base_nodes || cascade_nodes > k_max_spec_step_rows) {
        return false;
    }
    const StopConfig& stops = budget.stops;
    if (!stops.valid() || cascade_nodes > stops.max_width) return false;
    if (!budget.timing->latency.is_measured(
            {1, cascade_nodes, false, budget.timing->offloaded_experts})) {
        return true;
    }
    const RoundState cur{
        .slots = 1,
        .width = base_nodes,
        .exp_tokens = exp_tokens_base,
        .draft_ms = budget.timing->draft_pass_cost_ms(),
        .is_tree = true,
    };
    const NextStep next{
        .add_rows = cascade_nodes - base_nodes,
        .marginal_prob = exp_tokens_cascade - exp_tokens_base,
        .step_prob = 1.0f,
        .extra_draft_ms = 0.0f,
        .is_tree = false,
    };
    return should_continue(budget, next, cur);
}

TreeCut pick_tree_cut(const DraftBudget& budget, const VerifyCaps& caps, bool greedy,
                      int max_tree_nodes, int alt_tree_nodes, int max_width,
                      float tree_temp_greedy, float tree_temp_sampled,
                      float depth_decay) noexcept {
    const StopConfig& stops = budget.stops;
    if (!stops.valid() || budget.cooldown_rounds > 0) return {};
    if (stops.use_throughput_policy() && budget.timing == nullptr) return {};

    float walk_step_cost = 0.0f;
    float walk_c0 = 0.0f;
    if (stops.use_throughput_policy() && budget.timing != nullptr) {
        const float spill = budget.spill_miss_rate;
        const float v1 = budget.timing->verify_ms(1, 1, false, spill);
        const float v2 = budget.timing->verify_ms(1, 2, false, spill);
        const float v8 = budget.timing->verify_ms(1, 8, false, spill);
        if (std::isfinite(v1) && v1 > 0.0f && std::isfinite(v8) && v8 > 0.0f) {
            const float raw_d = budget.timing->draft_pass_cost_ms();
            const float d_ms = (std::isfinite(raw_d) && raw_d > 0.0f) ? raw_d : 0.0f;
            const float safe_v2 = (std::isfinite(v2) && v2 > v1) ? v2 : v1;
            const float slope_num = (v8 > v1) ? (v8 - v1) : 0.0f;
            walk_step_cost = std::clamp(slope_num / (7.0f * (v1 + d_ms)), 0.01f, 0.50f);
            walk_c0 = std::clamp(v1 / (safe_v2 + d_ms), 0.10f, 0.99f);
        }
    }

    const bool has_tree_cap = has_cap(caps, VerifyCaps::tree_greedy) ||
                              has_cap(caps, VerifyCaps::tree_topk) ||
                              has_cap(caps, VerifyCaps::tree_dense);
    if (!has_tree_cap) {
        return TreeCut{
            .temperature = 0.0f,
            .walk_step_cost = walk_step_cost,
            .walk_c0 = walk_c0,
        };
    }

    const int cap_nodes = std::min({max_tree_nodes, k_max_tree_nodes, stops.max_width});
    if (cap_nodes < 4) return {};

    const float raw_temp = greedy ? tree_temp_greedy : tree_temp_sampled;
    const float eff_temp = (std::isfinite(raw_temp) && raw_temp > 0.0f) ? raw_temp : 1.25f;
    const float eff_decay =
        (std::isfinite(depth_decay) && depth_decay > 0.0f) ? std::clamp(depth_decay, 0.1f, 1.0f)
                                                           : 0.95f;
    const int eff_alt = (alt_tree_nodes >= 4 && alt_tree_nodes < cap_nodes) ? alt_tree_nodes : 0;

    return TreeCut{
        .target_nodes = cap_nodes,
        .alt_nodes = eff_alt,
        .max_width = std::clamp(max_width, 1, 16),
        .temperature = eff_temp,
        .depth_decay = eff_decay,
        .min_node_prob = 0.0f,
        .walk_min_cum_prob = 0.0f,
        .walk_step_cost = walk_step_cost,
        .walk_c0 = walk_c0,
    };
}

RoundPlan pick_round(const DraftBudget& budget, const RoundInput& in) noexcept {
    RoundPlan plain{.choice = RoundChoice::plain,
                    .draft_tokens = 0,
                    .verify_rows = 1,
                    .commit_neural_only = in.has_neural};
    const StopConfig& stops = budget.stops;
    if (!stops.valid()) return plain;
    if (in.rem_ctx_tokens <= 1 || in.rem_gen_tokens <= 1) return plain;
    if (budget.cooldown_rounds > 0) return plain;
    if (stops.use_throughput_policy() && budget.timing == nullptr) return plain;

    const int hard_max_rows =
        std::min({k_max_spec_step_rows, in.rem_ctx_tokens, in.rem_gen_tokens, stops.max_width});
    if (hard_max_rows < 2) return plain;

    const float spill = budget.spill_miss_rate;
    const float margin = stops.use_throughput_policy() ? stops.throughput_margin : 1.0f;

    auto verify_cost = [&](int rows, bool is_tree) noexcept -> float {
        if (budget.timing != nullptr) {
            return budget.timing->verify_ms(1, rows, is_tree, spill);
        }
        return static_cast<float>(rows);
    };

    const float plain_ms = verify_cost(1, false);
    if (!(std::isfinite(plain_ms) && plain_ms > 0.0f)) return plain;
    const float plain_rate = 1.0f / plain_ms;

    const int max_decode_k =
        std::clamp(std::min(in.max_decode_m, hard_max_rows) - 1, 0, k_max_spec_step_rows - 1);

    float neural_rate = 0.0f;
    if (in.has_neural && max_decode_k > 0) {
        const float n_exp =
            (std::isfinite(in.neural_exp_tokens) && in.neural_exp_tokens >= 1.0f)
                ? in.neural_exp_tokens
                : std::max(1.0f, 1.0f + budget.neural_accept_ema);
        const int neural_verify_rows = in.neural_supports_tree
                                           ? (1 + max_decode_k)
                                           : mem::pick_verify_bucket_rows(1 + max_decode_k);
        const float n_v = verify_cost(neural_verify_rows, in.neural_supports_tree);
        const float n_d = budget.timing != nullptr ? budget.timing->draft_pass_cost_ms() : 0.0f;
        const float n_total = n_v + n_d;
        if (std::isfinite(n_total) && n_total > 0.0f) {
            neural_rate = n_exp / n_total;
        }
    }

    const float incumbent_rate = in.has_neural ? std::max(plain_rate, neural_rate) : plain_rate;
    const SuffixWideMatch& sm = in.suffix_match;
    if (in.can_wide_verify && !in.stochastic && sm.count >= k_min_wide_draft_tokens &&
        in.max_wide_rows > in.max_decode_m) {
        const int dyn_cap = std::clamp(budget.wide_suffix_cap, k_min_wide_draft_tokens,
                                       k_suffix_wide_max_tokens);
        const int wide_cap_k = std::min({hard_max_rows - 1, in.max_wide_rows - 1, dyn_cap, sm.count});
        const bool strong_wide =
            (in.has_neural && in.neural_supports_tree)
                ? (budget.wide_suffix_warm ? (sm.match_len >= 6)
                                           : (sm.match_len >= k_suffix_wide_min_match_len))
                : (sm.from_corpus ? (sm.match_len >= 10)
                                  : (sm.match_len >= 10 || (sm.match_len >= 8 && sm.count >= 16) ||
                                     (sm.match_len >= 6 && sm.count >= 32)));
        if (strong_wide && wide_cap_k >= k_min_wide_draft_tokens) {
            const float p = suffix_step_prob(sm);
            if (!stops.use_min_prob() || p >= stops.min_prob) {
                int best_k = 0;
                float best_rate = incumbent_rate * margin;
                for (int k : {15, 31, 63, 127}) {
                    if (k > wide_cap_k) continue;
                    const float e_suf = suffix_expected_tokens(sm, k);
                    const float c_suf = verify_cost(1 + k, false) + k_suffix_lookup_ms;
                    if (!(std::isfinite(c_suf) && c_suf > 0.0f)) continue;
                    const float rate = e_suf / c_suf;
                    if (std::isfinite(rate) && rate >= best_rate) {
                        best_rate = rate;
                        best_k = k;
                    }
                }
                if (best_k >= k_min_wide_draft_tokens) {
                    return RoundPlan{
                        .choice = RoundChoice::suffix_wide,
                        .draft_tokens = best_k,
                        .verify_rows = 1 + best_k,
                        .commit_neural_only = in.has_neural,
                        .pass_suffix_hint = false,
                    };
                }
            }
        }
    }

    if (!in.has_neural) {
        const int min_ml = sm.from_corpus ? 5 : 3;
        if (sm.count > 0 && sm.match_len >= min_ml && max_decode_k > 0) {
            const int w_ml = sm.from_corpus ? 7 : 5;
            const int cap_k = std::min({sm.count, max_decode_k, sm.match_len >= w_ml ? max_decode_k : 3});
            const float p = suffix_step_prob(sm);
            int best_k = 0;
            float best_rate = plain_rate * margin;
            for (int k = 1; k <= cap_k; ++k) {
                if (stops.use_min_prob() && std::pow(p, static_cast<float>(k)) < stops.min_prob) {
                    break;
                }
                const float e_suf = suffix_expected_tokens(sm, k);
                const float c_suf = verify_cost(1 + k, false) + k_suffix_lookup_ms;
                if (!(std::isfinite(c_suf) && c_suf > 0.0f)) continue;
                const float rate = e_suf / c_suf;
                if (!stops.use_throughput_policy()) {
                    best_k = k;
                } else if (std::isfinite(rate) && rate >= best_rate) {
                    best_rate = rate;
                    best_k = k;
                }
            }
            if (best_k > 0) {
                return RoundPlan{
                    .choice = RoundChoice::suffix_short,
                    .draft_tokens = best_k,
                    .verify_rows = 1 + best_k,
                    .commit_neural_only = false,
                    .pass_suffix_hint = false,
                };
            }
        }
        return plain;
    }

    if (max_decode_k <= 0) return plain;

    if (stops.use_breakeven_guard() && budget.timing != nullptr) {
        const bool off = budget.timing->has_offloaded_experts();
        const float eff_spill = offload_spill_rate(off, spill);
        if (!budget.timing->latency.is_measured({1, 1, false, off}, eff_spill)) {
            const bool need_resident_probe =
                !off && budget.spec_rounds >= k_resident_probe_min_rounds &&
                budget.timing->latency.round_count > 0;
            if (off || need_resident_probe) return plain;
        }
    }

    const int max_suffix_k =
        std::clamp(in.max_suffix_k > 0 ? std::min(in.max_suffix_k, hard_max_rows - 1) : max_decode_k,
                   0, k_max_spec_step_rows - 1);
    const bool strong_short =
        !in.stochastic ? sm.is_strong()
                       : (in.neural_allows_stochastic_suffix && sm.count >= 2 &&
                          sm.match_len >= in.min_stochastic_suffix_len);
    if (strong_short && !in.neural_supports_tree && max_suffix_k > 0) {
        const int cap_k = std::min(sm.count, max_suffix_k);
        const float req_margin = sm.is_strong() ? 1.0f : margin;
        int best_k = 0;
        float best_rate = incumbent_rate * req_margin;
        const int start_k = cap_k >= 2 ? 2 : 1;
        for (int k = start_k; k <= cap_k; ++k) {
            const float e_suf = suffix_expected_tokens(sm, k);
            const float c_suf = verify_cost(1 + k, false) + k_suffix_lookup_ms;
            if (!(std::isfinite(c_suf) && c_suf > 0.0f)) continue;
            const float rate = e_suf / c_suf;
            if (std::isfinite(rate) && rate >= best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        if (best_k > 0) {
            return RoundPlan{
                .choice = RoundChoice::suffix_short,
                .draft_tokens = best_k,
                .verify_rows = 1 + best_k,
                .commit_neural_only = true,
                .pass_suffix_hint = false,
            };
        }
    }

    const bool pass_hint =
        in.neural_supports_tree && !in.stochastic && sm.count > 0 && sm.match_len >= 6;
    return RoundPlan{
        .choice = RoundChoice::neural,
        .draft_tokens = max_decode_k,
        .verify_rows = 1 + max_decode_k,
        .commit_neural_only = false,
        .pass_suffix_hint = pass_hint,
    };
}

BatchWindowPlan pick_batch_window(const DraftBudget& budget,
                                  std::span<const SlotDraftCandidate> slots, int row_cap,
                                  int max_slots) noexcept {
    BatchWindowPlan out{};
    const int active_slots =
        std::min(static_cast<int>(slots.size()), kernels::k_max_active_slots);
    out.total_rows = active_slots;
    if (active_slots <= 0) return out;
    const StopConfig& stops = budget.stops;
    if (!stops.valid()) return out;
    if (budget.cooldown_rounds > 0) return out;
    if (stops.max_width <= active_slots) return out;
    if (stops.use_throughput_policy() && budget.timing == nullptr) return out;

    const bool has_offloaded =
        budget.timing != nullptr && budget.timing->has_offloaded_experts();
    const int eff_cap = std::min(
        effective_verify_row_cap(active_slots, row_cap, has_offloaded),
        mem::floor_verify_bucket_rows(stops.max_width));
    const int min_bucket_rows = mem::pick_slot_bucket(active_slots, max_slots);
    if (eff_cap <= active_slots || min_bucket_rows > eff_cap) return out;

    std::array<StepCandidate, k_max_window_candidates> candidates{};
    int candidate_count = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            const float raw_p = slot.step_probs[step_index];
            if (!(std::isfinite(raw_p) && raw_p > 0.0f)) break;
            joint_prob *= std::min(raw_p, 1.0f);
            if (!(std::isfinite(joint_prob) && joint_prob > 0.0f)) break;
            if (!stops.use_throughput_policy() && stops.use_min_prob() &&
                step_index >= k_spec_min_draft_tokens && joint_prob < stops.min_prob) {
                break;
            }
            if (candidate_count < k_max_window_candidates) {
                candidates[static_cast<std::size_t>(candidate_count++)] = StepCandidate{
                    static_cast<int16_t>(slot_index), static_cast<int16_t>(step_index),
                    std::min(1.0f, joint_prob)};
            }
        }
    }
    if (candidate_count == 0) return out;

    const int floor_steps =
        std::min(active_slots == 4 ? 2 : 3,
                 std::max(1, (eff_cap - active_slots) / std::max(1, active_slots)));
    std::sort(candidates.begin(), candidates.begin() + candidate_count,
              [floor_steps](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  const bool lhs_floor = (lhs.step_index < floor_steps);
                  const bool rhs_floor = (rhs.step_index < floor_steps);
                  if (lhs_floor != rhs_floor) return lhs_floor;
                  if (lhs_floor && lhs.step_index != rhs.step_index) {
                      return lhs.step_index < rhs.step_index;
                  }
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = std::min(candidate_count, eff_cap - active_slots);
    if (max_draft_rows <= 0) return out;

    int best_take = 0;
    if (!stops.use_throughput_policy() || budget.timing == nullptr) {
        best_take = max_draft_rows;
    } else {
        std::array<float, k_max_window_candidates + 1> prefix_exp{};
        prefix_exp[0] = 0.0f;
        for (int i = 0; i < max_draft_rows; ++i) {
            prefix_exp[static_cast<std::size_t>(i + 1)] =
                prefix_exp[static_cast<std::size_t>(i)] +
                candidates[static_cast<std::size_t>(i)].joint_prob;
        }

        const bool offloaded = budget.timing->has_offloaded_experts();
        if (!budget.timing->latency.is_measured({active_slots, min_bucket_rows, false, offloaded})) {
            return out;
        }

        const int max_needed_bucket =
            std::min(eff_cap, mem::pick_verify_bucket_rows(active_slots + max_draft_rows));
        std::array<int, mem::k_verify_bucket_rows.size()> eval_buckets{};
        int eval_count = 0;
        for (int bucket_rows : mem::k_verify_bucket_rows) {
            if (bucket_rows < min_bucket_rows || bucket_rows > max_needed_bucket) continue;
            eval_buckets[static_cast<std::size_t>(eval_count++)] = bucket_rows;
        }
        if (eval_count == 0) return out;

        const float spill = budget.spill_miss_rate;
        const bool step_up_offloaded = offloaded && active_slots >= 2;
        int best_idx = -1;
        float best_rate = -1.0f;
        for (int i = 0; i < eval_count; ++i) {
            const int bucket_rows = eval_buckets[static_cast<std::size_t>(i)];
            const int take = std::min(max_draft_rows, bucket_rows - active_slots);
            if (take <= 0) continue;
            if (step_up_offloaded &&
                !budget.timing->latency.is_measured({active_slots, bucket_rows, false, offloaded})) {
                break;
            }
            const float exp_tokens =
                static_cast<float>(active_slots) + prefix_exp[static_cast<std::size_t>(take)];
            const float b_ms = budget.timing->verify_ms(active_slots, bucket_rows, false, spill);
            if (!(std::isfinite(b_ms) && b_ms > 0.0f)) continue;
            const float rate = exp_tokens / b_ms;
            if (std::isfinite(rate) && rate >= best_rate) {
                best_rate = rate;
                best_idx = i;
                best_take = take;
            }
        }

        int next_idx = best_idx + 1;
        while (step_up_offloaded && next_idx < eval_count &&
               std::min(max_draft_rows,
                        eval_buckets[static_cast<std::size_t>(next_idx)] - active_slots) <=
                   best_take) {
            ++next_idx;
        }
        if (next_idx < eval_count) {
            const int next_bucket = eval_buckets[static_cast<std::size_t>(next_idx)];
            const int next_take = std::min(max_draft_rows, next_bucket - active_slots);
            if (next_take > best_take &&
                !budget.timing->latency.is_measured(
                    {active_slots, next_bucket, false, offloaded})) {
                const float delta_exp = prefix_exp[static_cast<std::size_t>(next_take)] -
                                        prefix_exp[static_cast<std::size_t>(best_take)];
                const float avg_marginal =
                    delta_exp / static_cast<float>(next_take - best_take);
                if (avg_marginal >= k_batch_probe_avg_prob) {
                    best_idx = next_idx;
                    best_take = next_take;
                }
            }
        }
        if (best_idx < 0 || best_take <= 0) return out;
    }

    for (int i = 0; i < best_take; ++i) {
        const StepCandidate& c = candidates[static_cast<std::size_t>(i)];
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(c.slot_index)];
        if (c.step_index == chosen) {
            chosen = static_cast<int32_t>(c.step_index) + 1;
        }
    }
    int selected_rows = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        selected_rows += out.chosen_drafts[static_cast<std::size_t>(slot_index)];
    }
    if (selected_rows <= 0) return out;

    out.total_rows = active_slots + selected_rows;
    out.verify_bucket_rows =
        mem::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

void observe_round(DraftBudget& budget, const RoundObs& obs) noexcept {
    if (std::isfinite(obs.spill_miss_rate) && obs.spill_miss_rate >= 0.0f) {
        budget.spill_miss_rate = std::min(obs.spill_miss_rate, 1.0f);
    }

    const bool is_tree = (obs.kind == RoundKind::neural_tree);
    const bool is_wide_suffix = (obs.kind == RoundKind::suffix_wide);
    const bool is_suffix = (obs.kind == RoundKind::suffix_short || is_wide_suffix);
    const int obs_rows =
        (obs.draft_tokens > 0) ? std::max(obs.verify_rows, obs.slots + 1) : obs.verify_rows;
    if (budget.timing != nullptr && !obs.was_graph_capture) {
        if (std::isfinite(obs.verify_ms) && obs.verify_ms > 0.0f) {
            budget.timing->observe_latency(obs.slots, obs_rows, is_tree, obs.verify_ms, false,
                                           budget.spill_miss_rate);
        }
        if (std::isfinite(obs.draft_ms) && obs.draft_ms > 0.0f) {
            budget.timing->observe_draft_ms(obs_rows, is_tree, obs.draft_ms);
        }
        if (obs.slots == 1 && obs.draft_tokens > 0 && std::isfinite(obs.round_ms) &&
            std::isfinite(obs.verify_ms) && obs.verify_ms > 0.0f) {
            if (obs.round_ms > obs.verify_ms) {
                float extra = obs.round_ms - obs.verify_ms;
                if (budget.timing->extra_overhead_ms > 0.0f) {
                    extra = std::min(extra,
                                     budget.timing->extra_overhead_ms * k_overhead_spike_clamp);
                    budget.timing->extra_overhead_ms =
                        (1.0f - k_latency_alpha) * budget.timing->extra_overhead_ms +
                        k_latency_alpha * extra;
                } else {
                    budget.timing->extra_overhead_ms = extra;
                }
            } else if (budget.timing->extra_overhead_ms > 0.0f) {
                budget.timing->extra_overhead_ms *= (1.0f - k_latency_alpha);
            }
        }
        if (!obs.chain_step_probs.empty()) {
            const float step_ms =
                (std::isfinite(obs.draft_step_ms) && obs.draft_step_ms > 0.0f)
                    ? obs.draft_step_ms
                    : ((std::isfinite(obs.draft_ms) && obs.draft_ms > 0.0f)
                           ? (obs.draft_ms / static_cast<float>(obs.chain_step_probs.size()))
                           : 0.0f);
            budget.timing->observe_chain(obs.chain_step_probs, obs.accepted_tokens, step_ms,
                                         obs.stochastic);
        }
        if (obs.slots >= 2 && std::isfinite(obs.round_ms) && obs.round_ms > 0.0f) {
            budget.timing->observe_batch_round(obs.slots,
                                               obs.slots + std::max(0, obs.accepted_tokens),
                                               obs.draft_tokens > 0, obs.round_ms);
        }
    }

    if (obs.draft_tokens > 0) {
        ++budget.spec_rounds;
        const int clamped_acc = std::clamp(obs.accepted_tokens, 0, obs.draft_tokens);
        if (is_wide_suffix) {
            if (clamped_acc >= k_min_wide_draft_tokens) {
                budget.wide_suffix_warm = true;
            }
            if (clamped_acc * 4 >= obs.draft_tokens * 3) {
                budget.wide_suffix_cap = std::min(k_suffix_wide_max_tokens,
                                                  std::max(31, budget.wide_suffix_cap * 2 + 1));
            } else if (clamped_acc * 2 < obs.draft_tokens) {
                budget.wide_suffix_cap =
                    std::max(k_min_wide_draft_tokens, budget.wide_suffix_cap / 2);
            }
            if (clamped_acc == 0 && budget.wide_suffix_cap <= k_min_wide_draft_tokens) {
                budget.wide_suffix_warm = false;
            }
        } else if (!is_suffix) {
            const float accept_alpha = obs.stochastic ? 0.12f : 0.25f;
            const float accept_w =
                std::max(accept_alpha, 1.0f / static_cast<float>(std::max(1, budget.spec_rounds)));
            const bool was_reprobe = budget.reprobe_neural;
            budget.reprobe_neural = false;
            const float acc_f = static_cast<float>(clamped_acc);
            if (budget.spec_rounds <= 1) {
                budget.neural_accept_ema = acc_f;
            } else {
                const float upd_w = was_reprobe ? std::max(accept_w, 0.25f) : accept_w;
                budget.neural_accept_ema =
                    (1.0f - upd_w) * budget.neural_accept_ema + upd_w * acc_f;
            }
            const int warmup_rounds = obs.stochastic ? k_solo_stochastic_breakeven_warmup_rounds
                                                     : k_solo_breakeven_warmup_rounds;
            if (obs.slots == 1 && !obs.was_graph_capture && budget.timing != nullptr &&
                budget.spec_rounds > warmup_rounds) {
                if (budget.stops.valid() && budget.stops.use_breakeven_guard()) {
                    const bool off = budget.timing->has_offloaded_experts();
                    const float eff_spill = offload_spill_rate(off, budget.spill_miss_rate);
                    const float plain_ms =
                        budget.timing->latency.lookup({1, 1, false, off}, eff_spill);
                    const float spec_v =
                        budget.timing->latency.lookup({1, obs_rows, is_tree, off}, eff_spill);
                    if (plain_ms > 0.0f && spec_v > 0.0f) {
                        const float smoothed_draft =
                            (std::isfinite(obs.draft_ms) && obs.draft_ms > 0.0f &&
                             std::isfinite(budget.timing->draft_pass_ms) &&
                             budget.timing->draft_pass_ms > 0.0f)
                                ? budget.timing->draft_pass_ms
                                : 0.0f;
                        const float smoothed_wall =
                            (std::isfinite(obs.round_ms) && std::isfinite(obs.verify_ms) &&
                             obs.round_ms > obs.verify_ms)
                                ? budget.timing->extra_overhead_ms
                                : 0.0f;
                        const float eff_draft = std::max(smoothed_draft, smoothed_wall);
                        const float total_ms = spec_v + eff_draft;
                        const float eff_exp = 1.0f + budget.neural_accept_ema;
                        const int req_streak = obs.stochastic ? k_solo_stochastic_breakeven_streak
                                                              : k_solo_breakeven_streak;
                        const float deadband =
                            obs.stochastic ? k_solo_breakeven_deadband : 1.00f;
                        if (std::isfinite(total_ms) && total_ms > 0.0f &&
                            (eff_exp / total_ms) * deadband < (1.0f / plain_ms)) {
                            if (was_reprobe) {
                                if (!obs.stochastic && clamped_acc == 0) {
                                    budget.cooldown_rounds = k_solo_reprobe_cooldown_rounds;
                                    ++budget.cooldown_escalations;
                                    budget.breakeven_low_streak = 0;
                                } else {
                                    budget.breakeven_low_streak = std::max(0, req_streak - 2);
                                }
                            } else {
                                ++budget.breakeven_low_streak;
                                if (budget.breakeven_low_streak >= req_streak) {
                                    const bool clear_plain_lead =
                                        !obs.stochastic &&
                                        ((eff_exp / total_ms) * k_solo_clear_plain_lead <
                                         (1.0f / plain_ms));
                                    const bool escalate =
                                        obs.stochastic
                                            ? (budget.cooldown_escalations > 0)
                                            : (clear_plain_lead ||
                                               budget.spec_rounds > warmup_rounds + req_streak);
                                    budget.cooldown_rounds = escalate
                                                                 ? k_solo_reprobe_cooldown_rounds
                                                                 : k_solo_cooldown_rounds;
                                    ++budget.cooldown_escalations;
                                    budget.breakeven_low_streak = 0;
                                }
                            }
                        } else {
                            if (budget.breakeven_low_streak > 0) --budget.breakeven_low_streak;
                            if (budget.breakeven_low_streak == 0) budget.cooldown_escalations = 0;
                        }
                    }
                }
            }
        }
        if (clamped_acc == 0) {
            ++budget.low_accept_streak;
            if (budget.low_accept_streak >= 8) {
                budget.cooldown_rounds = std::max(budget.cooldown_rounds, k_solo_cooldown_rounds);
                budget.low_accept_streak = 0;
            }
        } else {
            budget.low_accept_streak = 0;
        }
    } else if (budget.cooldown_rounds > 0) {
        --budget.cooldown_rounds;
        if (budget.cooldown_rounds == 0) {
            budget.reprobe_neural = true;
        }
    }
}

std::span<const weights::QuantFormat> dflash2_formats(weights::QuantFormat preferred,
                                                      bool explicit_format) noexcept {
    using weights::QuantFormat;
    static constexpr std::array formats{QuantFormat::bf16, QuantFormat::int8, QuantFormat::int4};
    const auto first = std::find(formats.begin(), formats.end(), preferred);
    if (first == formats.end()) return {};
    return {first, explicit_format ? first + 1 : formats.end()};
}

std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan) {
    const char* const mode_tag = plan.is_auto ? "auto" : "user";
    if (in.drafter_kind == spec::Kind::none) {
        if (!in.off_reason.empty()) return "off (" + in.off_reason + ")";
        return {};
    }
    if (in.drafter_kind == spec::Kind::suffix) {
        return std::string("Suffix (") + mode_tag + ")";
    }
    const bool is_dflash2 =
        in.drafter_kind == spec::Kind::dflash2 ||
        (in.drafter_kind == spec::Kind::hybrid && in.has_dflash2_checkpoint);
    if (is_dflash2) {
        const bool tree = (in.checkpoint_block_size >= 8 && plan.max_verify_nodes >= 8);
        std::string out = tree ? "Tree-DFlash2 (" : "DFlash2 (";
        out.append(short_format_name(plan.drafter_format, false));
        out.append(" · T<=");
        out.append(std::to_string(plan.max_verify_nodes));
        out.push_back(' ');
        out.append(mode_tag);
        out.push_back(')');
        if (in.drafter_kind == spec::Kind::hybrid) out.append(" + Suffix");
        return out;
    }
    if (in.drafter_kind == spec::Kind::mtp ||
        (in.drafter_kind == spec::Kind::hybrid && !in.has_dflash2_checkpoint)) {
        std::string out = (in.drafter_kind == spec::Kind::hybrid) ? "Adaptive MTP-" : "MTP-";
        out.append(std::to_string(std::max(1, plan.initial_mtp_depth)));
        out.append(" (");
        out.append(short_format_name(plan.drafter_format, true));
        out.append(" · ");
        out.append(mode_tag);
        out.push_back(')');
        if (in.drafter_kind == spec::Kind::hybrid) out.append(" + Suffix");
        return out;
    }
    std::string out(spec::name_of(in.drafter_kind));
    out.append(" (");
    out.append(mode_tag);
    out.push_back(')');
    return out;
}

AutoSpecPlan plan_auto_spec_budget(const AutoSpecInput& in) {
    AutoSpecPlan plan{};
    plan.is_auto =
        !in.drafter_kind_explicit && !in.weight_format_explicit && !in.max_tokens_explicit;
    plan.drafter_format = in.drafter_format;

    if (in.drafter_kind == spec::Kind::none) {
        plan.max_verify_nodes = 1;
        plan.initial_mtp_depth = 0;
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    const int model_cap =
        std::clamp(in.model_max_verify_nodes > 0 ? in.model_max_verify_nodes : 16, 2,
                   k_max_tree_nodes);
    const int mtp_cap =
        std::clamp(in.model_max_mtp_depth > 0 ? in.model_max_mtp_depth : 3, 1, model_cap - 1);

    const bool is_dflash2 =
        in.drafter_kind == spec::Kind::dflash2 ||
        (in.drafter_kind == spec::Kind::hybrid && in.has_dflash2_checkpoint);
    const bool is_mtp =
        in.drafter_kind == spec::Kind::mtp ||
        (in.drafter_kind == spec::Kind::hybrid && !in.has_dflash2_checkpoint);

    if (is_dflash2) {
        const int blk =
            std::clamp(in.checkpoint_block_size > 0 ? in.checkpoint_block_size : 8, 2,
                       k_max_tree_nodes);
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.max_verify_nodes = std::clamp(in.explicit_max_tokens, 1, model_cap - 1) + 1;
        } else if (model_cap > 16 && blk >= 4) {
            plan.max_verify_nodes = model_cap;
        } else {
            const int passes = std::clamp(in.max_dflash2_cascade_passes, 1, model_cap);
            plan.max_verify_nodes = std::min(blk * passes, model_cap);
        }
        plan.initial_mtp_depth = 0;
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    if (is_mtp) {
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.initial_mtp_depth = std::clamp(in.explicit_max_tokens, 1, mtp_cap);
            plan.max_verify_nodes = std::clamp(plan.initial_mtp_depth + 1, 2, model_cap);
        } else {
            plan.initial_mtp_depth = std::min(2, mtp_cap);
            plan.max_verify_nodes = std::clamp(mtp_cap + 1, 2, model_cap);
        }
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    plan.max_verify_nodes =
        (in.max_tokens_explicit && in.explicit_max_tokens > 0)
            ? std::clamp(in.explicit_max_tokens, 1, model_cap - 1) + 1
            : model_cap;
    plan.initial_mtp_depth = 0;
    plan.summary_label = format_auto_spec_summary(in, plan);
    return plan;
}

}  // namespace seppia::spec
