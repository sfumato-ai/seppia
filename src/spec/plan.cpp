#include "spec/plan.h"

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
constexpr float k_tree_accept_prior_weight = 4.0f;
constexpr float k_tree_accept_alpha = 0.15f;
constexpr float k_tree_probe_samples = 2.0f;
constexpr float k_batch_breakeven_margin = 1.02f;
constexpr int k_batch_breakeven_streak = 4;
constexpr int k_batch_breakeven_cooldown = 32;
constexpr float k_prior_chain_step_frac = 0.15f;
constexpr float k_prior_draft_pass_frac = 0.12f;
constexpr float k_suffix_lookup_ms = 0.02f;
constexpr float k_evict_hysteresis = 1.05f;
constexpr float k_cascade_min_depth_prob = 0.35f;
constexpr float k_cascade_pass2_cost_frac = 0.05f;
constexpr float k_cascade_optimistic_gain = 4.2f;
constexpr float k_batch_probe_avg_prob = 0.20f;
constexpr float k_accept_scale_min = 0.25f;
constexpr float k_accept_scale_max = 2.0f;
constexpr float k_accept_scale_alpha = 0.15f;
constexpr float k_spill_row_slope = 0.20f;

constexpr std::array<float, Timing::k_batch_tree_slots> k_tree_accept_prior = {
    1.50f, 1.78f, 1.98f, 2.08f, 2.15f};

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

float optimistic_tree_tokens(int nodes, float accept_scale) noexcept {
    if (nodes <= 1) return 1.0f;
    const float s = std::isfinite(accept_scale)
                        ? std::clamp(accept_scale, k_accept_scale_min, k_accept_scale_max)
                        : 1.0f;
    const float n_draft = static_cast<float>(nodes - 1);
    return 1.0f + s * 5.8f * (1.0f - 1.0f / (1.0f + 0.22f * n_draft));
}

float suffix_step_prob(const SuffixWideMatch& m, float accept_scale) noexcept {
    if (m.count <= 0 || m.match_len <= 0) return 0.0f;
    float base = 0.0f;
    if (m.from_corpus) {
        if (m.match_len >= 12) base = 0.90f;
        else if (m.match_len >= 10) base = 0.84f;
        else if (m.match_len >= 8) base = 0.76f;
        else if (m.match_len >= 5) base = 0.58f;
        else base = 0.35f;
    } else {
        if (m.match_len >= 12) base = 0.96f;
        else if (m.match_len >= 10) base = 0.93f;
        else if (m.match_len >= 8) base = 0.88f;
        else if (m.match_len >= 7) base = 0.83f;
        else if (m.match_len >= 6) base = 0.76f;
        else if (m.match_len >= 4) base = 0.64f;
        else if (m.match_len >= 3) base = 0.52f;
        else base = 0.35f;
    }
    if (m.total_ties > 1 && m.support > 0 && m.support < m.total_ties) {
        const float tie_ratio =
            static_cast<float>(m.support) / static_cast<float>(m.total_ties);
        base *= (0.75f + 0.25f * std::clamp(tie_ratio, 0.0f, 1.0f));
    }
    const float s = std::isfinite(accept_scale)
                        ? std::clamp(accept_scale, k_accept_scale_min, k_accept_scale_max)
                        : 1.0f;
    return std::clamp(base * s, 0.0f, 0.99f);
}

float suffix_expected_tokens(const SuffixWideMatch& m, int draft_k, float accept_scale) noexcept {
    if (draft_k <= 0) return 1.0f;
    const float p = suffix_step_prob(m, accept_scale);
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

}  // namespace

std::optional<SpecMode> parse_spec_mode(std::string_view text) noexcept {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(text));
    if (lower.empty() || lower == "auto") return SpecMode::auto_pick;
    if (lower == "loopy") return SpecMode::loopy;
    if (lower == "fixed") return SpecMode::fixed;
    return std::nullopt;
}

ArchPrior make_arch_prior(const ModelConfig& model, const gpu::Facts& facts,
                          float offloaded_expert_frac) noexcept {
    ArchPrior prior{};
    if (model.is_moe()) {
        prior.num_experts = std::max(1, model.experts);
        prior.top_k_experts = std::clamp(model.top_k, 1, prior.num_experts);
    }
    prior.offloaded_expert_frac =
        (std::isfinite(offloaded_expert_frac) && offloaded_expert_frac > 0.0f)
            ? std::min(offloaded_expert_frac, 1.0f)
            : 0.0f;
    prior.has_recurrent_state = (model.gdn_v_heads > 0 || model.sliding_window > 0);
    const int cc = facts.cc();
    if (cc >= 120) {
        prior.ridge_rows = 64;
    } else if (cc >= 89) {
        prior.ridge_rows = 32;
    } else if (cc > 0) {
        prior.ridge_rows = 24;
    } else {
        prior.ridge_rows = 32;
    }
    return prior;
}

float prior_verify_ratio(const ArchPrior& prior, int rows, float spill_miss_rate) noexcept {
    const int w = std::clamp(rows, 1, k_max_spec_step_rows);
    if (w <= 1) return 1.0f;

    const double off = (std::isfinite(prior.offloaded_expert_frac) &&
                        prior.offloaded_expert_frac > 0.0f)
                           ? std::min(static_cast<double>(prior.offloaded_expert_frac), 1.0)
                           : 0.0;
    double moe_term = 0.0;
    if (prior.num_experts > 1 && prior.top_k_experts > 0 &&
        prior.top_k_experts < prior.num_experts) {
        const double e = static_cast<double>(prior.num_experts);
        const double k = static_cast<double>(prior.top_k_experts);
        const double unhit = (e - k) / e;
        const double unique_mult = (e / k) * (1.0 - std::pow(unhit, static_cast<double>(w)));
        const double expert_slope = 0.035 + 0.085 * off;
        moe_term = expert_slope * std::max(0.0, unique_mult - 1.0);
    }

    const int ridge = std::clamp(prior.ridge_rows > 0 ? prior.ridge_rows : 32, 8, 128);
    const double base_row_slope =
        0.008 + 0.012 * off + (prior.has_recurrent_state ? 0.003 : 0.0);
    const int below_ridge = std::min(w - 1, ridge - 1);
    const int above_ridge = std::max(0, w - ridge);
    const double row_term =
        base_row_slope * static_cast<double>(below_ridge) +
        (base_row_slope + 0.25 / static_cast<double>(ridge)) * static_cast<double>(above_ridge);

    double ratio = 1.0 + moe_term + row_term;
    if (std::isfinite(spill_miss_rate) && spill_miss_rate > 0.0f) {
        const double miss = std::min(static_cast<double>(spill_miss_rate), 1.0);
        ratio *= (1.0 + static_cast<double>(k_spill_row_slope) * miss * static_cast<double>(w - 1));
    }
    return static_cast<float>(std::max(1.0, ratio));
}

void LatencyTable::reset() noexcept {
    entries = {};
    count = 0;
    round_count = 0;
}

bool LatencyTable::observe(LatencyKey key, float ms, bool was_graph_capture) noexcept {
    if (was_graph_capture || !(std::isfinite(ms) && ms > 0.0f) || key.slots < 1 || key.rows < 1) {
        return false;
    }
    int slot = -1;
    int oldest_idx = 0;
    int64_t oldest_round = std::numeric_limits<int64_t>::max();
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
    }
    if (slot < 0) {
        if (count < k_max_entries) {
            slot = count++;
        } else {
            slot = oldest_idx;
        }
        entries[static_cast<std::size_t>(slot)] = Entry{.key = key, .occupied = true};
    }
    Entry& e = entries[static_cast<std::size_t>(slot)];
    if (e.cold_skips < k_cold_capture_skips) {
        ++e.cold_skips;
        return false;
    }
    ++round_count;
    if (e.samples <= 0.0f || (round_count - e.seen_round) > k_stale_rounds) {
        e.ema_ms = ms;
        e.samples = 1.0f;
    } else {
        const float w = std::max(k_latency_alpha, 1.0f / (e.samples + 1.0f));
        e.ema_ms = (1.0f - w) * e.ema_ms + w * ms;
        e.samples += 1.0f;
    }
    e.seen_round = round_count;
    return true;
}

float LatencyTable::lookup(LatencyKey key) const noexcept {
    for (int i = 0; i < count; ++i) {
        const Entry& e = entries[static_cast<std::size_t>(i)];
        if (e.occupied && e.key == key && e.samples > 0.0f &&
            (round_count - e.seen_round) <= k_stale_rounds) {
            return e.ema_ms;
        }
    }
    return 0.0f;
}

bool LatencyTable::is_measured(LatencyKey key) const noexcept {
    return lookup(key) > 0.0f;
}

float LatencyTable::estimate_rows(int slots, int rows, bool is_tree, bool offloaded,
                                  const ArchPrior& prior, float spill_miss_rate) const noexcept {
    const int clamped_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    const LatencyKey exact{slots, clamped_rows, is_tree, offloaded};
    if (const float direct = lookup(exact); direct > 0.0f) return direct;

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
            if (e.key.slots != slots || e.key.offloaded != offloaded) continue;
            if (match_tree && e.key.is_tree != is_tree) continue;
            if (recent_only && (round_count - e.seen_round) > k_stale_rounds) continue;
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
            return lo_ms * prior_verify_ratio(prior, clamped_rows, spill_miss_rate) /
                   std::max(1e-6f, prior_verify_ratio(prior, lo_r, spill_miss_rate));
        }
        if (hi_r > 0) {
            return hi_ms * prior_verify_ratio(prior, clamped_rows, spill_miss_rate) /
                   std::max(1e-6f, prior_verify_ratio(prior, hi_r, spill_miss_rate));
        }
        return 0.0f;
    };

    for (const bool recent_only : {true, false}) {
        if (const float est = find_neighbors(recent_only, true); est > 0.0f) return est;
        if (const float est = find_neighbors(recent_only, false); est > 0.0f) return est;
    }
    return 0.0f;
}

void Timing::configure(const ArchPrior& p) noexcept {
    prior = p;
    prior.num_experts = std::max(1, prior.num_experts);
    prior.top_k_experts = std::clamp(prior.top_k_experts, 1, prior.num_experts);
    prior.offloaded_expert_frac =
        (std::isfinite(prior.offloaded_expert_frac) && prior.offloaded_expert_frac > 0.0f)
            ? std::min(prior.offloaded_expert_frac, 1.0f)
            : 0.0f;
    prior.ridge_rows = std::clamp(prior.ridge_rows > 0 ? prior.ridge_rows : 32, 8, 128);
    configured = true;
    reset();
}

void Timing::reset() noexcept {
    latency.reset();
    scale_ms = 1.0f;
    draft_pass_ms = 0.0f;
    draft_tree64_extra_ms = 0.0f;
    chain_step_ms = 0.0f;
    for (auto& row : chance_ok) row.fill(0.0f);
    for (auto& row : chance_trials) row.fill(0.0f);
    tree_accept_ema = k_tree_accept_prior;
    tree_accept_samples.fill(0.0f);
    batch_low_breakeven_streak = 0;
    batch_plain_cooldown_rounds = 0;
}

float Timing::verify_ms(int slots, int rows, bool is_tree, bool deterministic,
                           float spill_miss_rate) const noexcept {
    const int eff_slots = std::max(1, slots);
    const int eff_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    if (deterministic) {
        return std::max(1e-6f, prior_verify_ratio(prior, eff_rows, 0.0f));
    }
    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    if (const float est =
            latency.estimate_rows(eff_slots, eff_rows, is_tree, offloaded, prior, spill_miss_rate);
        std::isfinite(est) && est > 0.0f) {
        return est;
    }
    const float sc = (std::isfinite(scale_ms) && scale_ms > 0.0f) ? scale_ms : 1.0f;
    return std::max(1e-6f, sc * prior_verify_ratio(prior, eff_rows, spill_miss_rate));
}

float Timing::draft_cost_ms(int rows, bool is_tree, bool deterministic) const noexcept {
    const int eff_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    if (eff_rows <= 1) return 0.0f;
    const float base_v1 = verify_ms(1, 1, false, deterministic, 0.0f);
    if (deterministic) {
        const float base_pass = k_prior_draft_pass_frac * base_v1;
        if (is_tree && eff_rows > 16) {
            const float extra = base_pass * static_cast<float>(eff_rows - 16) / 16.0f;
            return base_pass + extra;
        }
        return base_pass;
    }
    const float pass_ms = (std::isfinite(draft_pass_ms) && draft_pass_ms > 0.0f)
                              ? draft_pass_ms
                              : (k_prior_draft_pass_frac * base_v1);
    if (is_tree && eff_rows > 16) {
        if (std::isfinite(draft_tree64_extra_ms) && draft_tree64_extra_ms > 0.0f) {
            const float frac = std::clamp(static_cast<float>(eff_rows - 16) / 48.0f, 0.0f, 1.0f);
            return pass_ms + frac * draft_tree64_extra_ms;
        }
        return pass_ms * (1.0f + static_cast<float>(eff_rows - 16) / 16.0f);
    }
    return pass_ms;
}

float Timing::extra_ms(const RoundState& cur, const NextStep& next, bool deterministic,
                          float spill_miss_rate) const noexcept {
    if (cur.width < 1 || next.add_rows < 1 || cur.width + next.add_rows > k_max_spec_step_rows) {
        return 0.0f;
    }
    const int next_w = cur.width + next.add_rows;
    const float cur_v = verify_ms(cur.slots, cur.width, cur.is_tree, deterministic,
                                  deterministic ? 0.0f : spill_miss_rate);
    const float next_v = verify_ms(cur.slots, next_w, next.is_tree, deterministic,
                                   deterministic ? 0.0f : spill_miss_rate);
    const float delta_v = std::max(0.0f, next_v - cur_v);
    float delta_d = 0.0f;
    if (deterministic) {
        delta_d = k_prior_chain_step_frac * verify_ms(1, 1, false, true, 0.0f) *
                  static_cast<float>(next.add_rows);
    } else if (std::isfinite(next.extra_draft_ms) && next.extra_draft_ms > 0.0f) {
        delta_d = next.extra_draft_ms;
    } else if (std::isfinite(chain_step_ms) && chain_step_ms > 0.0f) {
        delta_d = chain_step_ms * static_cast<float>(next.add_rows);
    } else {
        delta_d = k_prior_chain_step_frac * verify_ms(1, 1, false, false, 0.0f) *
                  static_cast<float>(next.add_rows);
    }
    return std::max(0.0f, delta_v + delta_d);
}

float Timing::chain_chance_rate(int depth, float prob) const noexcept {
    const float clamped_f =
        (std::isfinite(prob) && prob >= 0.0f) ? std::min(prob, 1.0f) : 0.0f;
    const std::size_t bucket = (depth > 0) ? 1u : 0u;
    const auto bi = static_cast<std::size_t>(chance_bin(clamped_f));
    return (chance_ok[bucket][bi] + k_chance_prior_trials * clamped_f) /
           (chance_trials[bucket][bi] + k_chance_prior_trials);
}

float Timing::best_chained_rate() const noexcept {
    float total_trials = 0.0f;
    float best_obs = 0.0f;
    for (int b = 0; b < k_chance_bins; ++b) {
        const auto bi = static_cast<std::size_t>(b);
        if (chance_trials[1][bi] > 0.0f) {
            total_trials += chance_trials[1][bi];
            const float rate =
                (chance_ok[1][bi] + k_chance_prior_trials * k_chance_bin_priors[bi]) /
                (chance_trials[1][bi] + k_chance_prior_trials);
            best_obs = std::max(best_obs, rate);
        }
    }
    const float prior_rate = k_chance_bin_priors[k_chance_bins - 1];
    if (total_trials <= 0.0f) return prior_rate;
    const float prior_weight = std::max(0.0f, k_chance_prior_trials - total_trials);
    return (total_trials * best_obs + prior_weight * prior_rate) / (total_trials + prior_weight);
}

int Timing::pick_solo_tree_rows(float exp_tokens_alt, float exp_tokens_full, int alt_nodes,
                                   int full_nodes, bool deterministic,
                                   float spill_miss_rate) const noexcept {
    const int eff_full = std::clamp(full_nodes, 4, k_max_tree_nodes);
    const int eff_alt = (alt_nodes >= 4 && alt_nodes < eff_full) ? alt_nodes : 0;
    if (eff_alt == 0 || !(std::isfinite(exp_tokens_alt) && exp_tokens_alt > 0.0f) ||
        !(std::isfinite(exp_tokens_full) && exp_tokens_full > 0.0f)) {
        return eff_full;
    }
    const float e_alt = exp_tokens_alt;
    const float e_full = std::max(e_alt, exp_tokens_full);
    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    if (!deterministic) {
        constexpr float k_evict_probe_delta = 0.15f;
        if (!latency.is_measured({1, eff_alt, true, offloaded}) &&
            (e_full - e_alt) < k_evict_probe_delta) {
            return eff_alt;
        }
        if (!latency.is_measured({1, eff_full, true, offloaded}) &&
            (e_full - e_alt) >= k_evict_probe_delta) {
            return eff_full;
        }
    }
    const float c_alt = verify_ms(1, eff_alt, true, deterministic, spill_miss_rate);
    const float c_full = verify_ms(1, eff_full, true, deterministic, spill_miss_rate);
    return (e_alt * c_full > e_full * c_alt * k_evict_hysteresis) ? eff_alt : eff_full;
}

int Timing::pick_batch_tree_nodes(int active_slots, int max_nodes,
                                     bool deterministic) const noexcept {
    if (!deterministic && is_batch_spec_paused()) return 0;
    const int cap = std::min(max_nodes, k_max_batch_tree_nodes);
    if (active_slots < 2 || cap < k_min_batch_tree_nodes) return 0;
    if (cap <= k_min_batch_tree_nodes) return cap;

    const CanonicalBatchTreeWidths canon =
        canonical_batch_tree_widths(active_slots, k_max_rows, k_max_batch_tree_nodes);
    std::array<int, 4> cands{};
    std::array<int, 4> buckets{};
    int cand_count = 0;
    for (int i = 0; i < canon.count; ++i) {
        const int k = canon.widths[static_cast<std::size_t>(i)];
        if (k < k_min_batch_tree_nodes || k > cap) continue;
        cands[static_cast<std::size_t>(cand_count)] = k;
        buckets[static_cast<std::size_t>(cand_count)] = canon.buckets[static_cast<std::size_t>(i)];
        ++cand_count;
    }
    if (cand_count <= 1) return cand_count == 1 ? cands[0] : 0;

    if (deterministic) {
        int best_k = cands[static_cast<std::size_t>(cand_count - 1)];
        float best_rate = -1.0f;
        for (int i = 0; i < cand_count; ++i) {
            const int k = cands[static_cast<std::size_t>(i)];
            const int b = buckets[static_cast<std::size_t>(i)];
            const float acc =
                k_tree_accept_prior[static_cast<std::size_t>(k - k_min_batch_tree_nodes)];
            const float rate = (1.0f + acc) / std::max(1e-6f, prior_verify_ratio(prior, b, 0.0f));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    int probe_k = 0;
    float min_probe_samples = k_tree_probe_samples;
    for (int i = 0; i < cand_count; ++i) {
        const int k = cands[static_cast<std::size_t>(i)];
        if (active_slots < 4 && k < 5) continue;
        const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
        const int b = buckets[static_cast<std::size_t>(i)];
        if (tree_accept_samples[ti] < min_probe_samples) {
            min_probe_samples = tree_accept_samples[ti];
            probe_k = k;
        } else if (probe_k == 0 && !latency.is_measured({active_slots, b, true, offloaded})) {
            probe_k = k;
        }
    }
    if (probe_k > 0) return probe_k;

    constexpr float k_c4_promote_hysteresis = 1.03f;
    int best_k = cands[0];
    float best_rate = -1.0f;
    float k4_rate = -1.0f;
    float prev_acc = 0.0f;
    for (int i = 0; i < cand_count; ++i) {
        const int k = cands[static_cast<std::size_t>(i)];
        const int b = buckets[static_cast<std::size_t>(i)];
        const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
        const float acc = std::max(prev_acc, tree_accept_ema[ti]);
        prev_acc = acc;
        const float rate = (1.0f + acc) / verify_ms(active_slots, b, true, false, 0.0f);
        if (k == k_min_batch_tree_nodes) k4_rate = rate;
        const bool beats =
            (active_slots >= 4 && k > k_min_batch_tree_nodes && k4_rate > 0.0f)
                ? (rate > std::max(best_rate, k4_rate * k_c4_promote_hysteresis))
                : (rate > best_rate);
        if (beats) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

bool Timing::should_try_solo_cascade(float depth_prob, float exp_tokens_base, int base_nodes,
                                        int cascade_nodes, bool deterministic,
                                        float spill_miss_rate) const noexcept {
    if (!(std::isfinite(depth_prob) && depth_prob >= k_cascade_min_depth_prob) ||
        !(std::isfinite(exp_tokens_base) && exp_tokens_base > 1.0f) ||
        cascade_nodes <= base_nodes) {
        return false;
    }
    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    if (!deterministic && !latency.is_measured({1, cascade_nodes, false, offloaded})) return true;
    const float opt_e = exp_tokens_base + depth_prob * k_cascade_optimistic_gain;
    const float c_base = verify_ms(1, base_nodes, true, deterministic, spill_miss_rate);
    const float c_cas = verify_ms(1, cascade_nodes, false, deterministic, spill_miss_rate) +
                        k_cascade_pass2_cost_frac * c_base;
    return opt_e * c_base > exp_tokens_base * c_cas;
}

bool Timing::should_commit_solo_cascade(float exp_tokens_base, float exp_tokens_cascade,
                                           int base_nodes, int cascade_nodes, bool deterministic,
                                           float spill_miss_rate) const noexcept {
    if (!(std::isfinite(exp_tokens_base) && exp_tokens_base > 0.0f) ||
        !(std::isfinite(exp_tokens_cascade) && exp_tokens_cascade > exp_tokens_base + 0.5f)) {
        return false;
    }
    const int bucket = std::clamp(cascade_nodes, base_nodes + 1, k_max_rows);
    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    if (!deterministic && !latency.is_measured({1, bucket, false, offloaded})) return true;
    const float c_base = verify_ms(1, base_nodes, true, deterministic, spill_miss_rate);
    const float c_cas = verify_ms(1, bucket, false, deterministic, spill_miss_rate);
    return exp_tokens_cascade * c_base > exp_tokens_base * c_cas;
}

void Timing::observe_latency(int slots, int rows, bool is_tree, float ms,
                             bool was_graph_capture, float spill_miss_rate) noexcept {
    if (was_graph_capture || !(std::isfinite(ms) && ms > 0.0f)) return;
    const int eff_slots = std::max(1, slots);
    const int eff_rows = std::clamp(rows, 1, k_max_spec_step_rows);
    const bool offloaded = prior.offloaded_expert_frac > 0.0f;
    if (!latency.observe({eff_slots, eff_rows, is_tree, offloaded}, ms, was_graph_capture)) {
        return;
    }
    const float ratio = std::max(1e-6f, prior_verify_ratio(prior, eff_rows, spill_miss_rate));
    const float implied_scale = ms / ratio;
    if (eff_slots == 1 && std::isfinite(implied_scale) && implied_scale > 0.0f) {
        if (latency.round_count <= 1) {
            scale_ms = implied_scale;
        } else {
            scale_ms = std::max(1e-6f, scale_ms + k_scale_alpha * (implied_scale - scale_ms));
        }
    }
}

void Timing::observe_draft_ms(int rows, bool is_tree, float draft_ms) noexcept {
    if (!(std::isfinite(draft_ms) && draft_ms > 0.0f)) return;
    if (is_tree && rows > 16) {
        const float base = draft_pass_ms > 0.0f ? draft_pass_ms : 0.0f;
        const float extra = std::max(0.0f, draft_ms - base);
        if (extra > 0.0f) {
            const float norm_extra =
                extra * 48.0f / static_cast<float>(std::max(1, rows - 16));
            draft_tree64_extra_ms =
                (draft_tree64_extra_ms > 0.0f)
                    ? ((1.0f - k_latency_alpha) * draft_tree64_extra_ms +
                       k_latency_alpha * norm_extra)
                    : norm_extra;
        }
        return;
    }
    draft_pass_ms = (draft_pass_ms > 0.0f)
                        ? ((1.0f - k_latency_alpha) * draft_pass_ms + k_latency_alpha * draft_ms)
                        : draft_ms;
}

void Timing::observe_chain(std::span<const float> step_probs, int accepted_drafts,
                              float draft_step_ms) noexcept {
    const int n = static_cast<int>(step_probs.size());
    if (n <= 0) return;
    const int clamped_acc = std::clamp(accepted_drafts, 0, n);
    const int tested = std::min(n, clamped_acc + 1);
    for (int i = 0; i < tested; ++i) {
        const float p = step_probs[static_cast<std::size_t>(i)];
        if (!std::isfinite(p)) continue;
        const float clamped_p = std::clamp(p, 0.0f, 1.0f);
        const std::size_t bucket = (i > 0) ? 1u : 0u;
        const auto bi = static_cast<std::size_t>(chance_bin(clamped_p));
        chance_ok[bucket][bi] =
            k_chance_decay * chance_ok[bucket][bi] + (i < clamped_acc ? 1.0f : 0.0f);
        chance_trials[bucket][bi] = k_chance_decay * chance_trials[bucket][bi] + 1.0f;
    }
    if (std::isfinite(draft_step_ms) && draft_step_ms > 0.0f) {
        chain_step_ms =
            (chain_step_ms > 0.0f)
                ? ((1.0f - k_latency_alpha) * chain_step_ms + k_latency_alpha * draft_step_ms)
                : draft_step_ms;
    }
}

void Timing::observe_batch_tree_accept(int tree_nodes,
                                          float mean_accepted_drafts_per_slot) noexcept {
    if (tree_nodes < k_min_batch_tree_nodes || tree_nodes > k_max_batch_tree_nodes ||
        !std::isfinite(mean_accepted_drafts_per_slot)) {
        return;
    }
    const auto ti = static_cast<std::size_t>(tree_nodes - k_min_batch_tree_nodes);
    const float clamped =
        std::clamp(mean_accepted_drafts_per_slot, 0.0f, static_cast<float>(tree_nodes - 1));
    const float samples = tree_accept_samples[ti];
    const float weight =
        std::max(k_tree_accept_alpha, 1.0f / (k_tree_accept_prior_weight + samples + 1.0f));
    tree_accept_ema[ti] = (1.0f - weight) * tree_accept_ema[ti] + weight * clamped;
    tree_accept_samples[ti] = samples + 1.0f;
}

void Timing::observe_batch_round(int active_slots, int committed_tokens, bool used_spec,
                                 float round_ms) noexcept {
    if (!used_spec) {
        if (batch_plain_cooldown_rounds > 0) --batch_plain_cooldown_rounds;
        return;
    }
    if (active_slots < 2 || committed_tokens < active_slots ||
        !(std::isfinite(round_ms) && round_ms > 0.0f)) {
        return;
    }
    if (latency.round_count <= 0) return;
    const float spec_rate = static_cast<float>(committed_tokens) / round_ms;
    const float plain_rate =
        static_cast<float>(active_slots) / verify_ms(active_slots, active_slots, false, false);
    if (spec_rate < plain_rate * k_batch_breakeven_margin) {
        ++batch_low_breakeven_streak;
        if (batch_low_breakeven_streak >= k_batch_breakeven_streak) {
            batch_plain_cooldown_rounds = k_batch_breakeven_cooldown;
            batch_low_breakeven_streak = 0;
        }
    } else {
        batch_low_breakeven_streak = 0;
    }
}

void StopList::set(StopRule rule) noexcept {
    const std::size_t idx = rule.index();
    for (uint8_t i = 0; i < count && i < k_max_rules; ++i) {
        if (items[i].index() == idx) {
            items[i] = rule;
            return;
        }
    }
    if (count < k_max_rules) {
        items[count++] = rule;
    }
}

StopList make_default_stops(SpecMode mode, int max_width, float min_prob, float margin) noexcept {
    StopList out{};
    out.set(MaxWidthStop{std::clamp(max_width, 1, k_max_spec_step_rows)});
    if (mode == SpecMode::loopy) {
        const float eff_p =
            (std::isfinite(min_prob) && min_prob >= 0.0f && min_prob <= 1.0f) ? min_prob : 0.05f;
        out.set(MinProbStop{eff_p});
    } else if (mode == SpecMode::auto_pick) {
        const float eff_p =
            (std::isfinite(min_prob) && min_prob >= 0.0f && min_prob <= 1.0f) ? min_prob : 0.05f;
        const float eff_m = (std::isfinite(margin) && margin >= 1.0f) ? margin : 1.05f;
        out.set(MinProbStop{eff_p});
        out.set(ThroughputStop{eff_m});
    }
    return out;
}

void DraftBudget::reset_slot(SpecMode mode, int max_width, float min_prob) noexcept {
    stops = make_default_stops(mode, max_width, min_prob);
    accept_scale = 1.0f;
    wide_suffix_cap = k_suffix_wide_max_tokens;
    low_accept_streak = 0;
    cooldown_rounds = 0;
    spec_rounds = 0;
}

float DraftBudget::effective_accept_scale() const noexcept {
    if (deterministic) return 1.0f;
    return (std::isfinite(accept_scale) && accept_scale > 0.0f)
               ? std::clamp(accept_scale, k_accept_scale_min, k_accept_scale_max)
               : 1.0f;
}

bool allow_step(const StopRule& rule, const DraftBudget& budget, const NextStep& next,
                const RoundState& cur) noexcept {
    if (cur.width < 1 || cur.width >= k_max_spec_step_rows || next.add_rows < 1 ||
        cur.width + next.add_rows > k_max_spec_step_rows) {
        return false;
    }
    if (const auto* mw = std::get_if<MaxWidthStop>(&rule)) {
        return mw->max_width >= 2 &&
               (cur.width + next.add_rows) <= std::min(mw->max_width, k_max_spec_step_rows);
    }
    if (const auto* mp = std::get_if<MinProbStop>(&rule)) {
        if (!(std::isfinite(mp->min_prob) && mp->min_prob >= 0.0f && mp->min_prob <= 1.0f)) {
            return false;
        }
        if (!(std::isfinite(next.step_prob) && next.step_prob >= 0.0f && next.step_prob <= 1.0f)) {
            return false;
        }
        const float eff_p = next.step_prob * budget.effective_accept_scale();
        return std::isfinite(eff_p) && eff_p >= mp->min_prob;
    }
    if (const auto* ts = std::get_if<ThroughputStop>(&rule)) {
        if (budget.timing == nullptr) return false;
        if (!(std::isfinite(ts->margin) && ts->margin >= 1.0f)) return false;
        if (!(std::isfinite(cur.exp_tokens) && cur.exp_tokens > 0.0f)) return false;
        if (!(std::isfinite(next.marginal_prob) && next.marginal_prob > 0.0f)) return false;
        const float scale = budget.effective_accept_scale();
        const float gain = next.marginal_prob * scale;
        const float spill = budget.deterministic ? 0.0f : budget.spill_miss_rate;
        const float base_v = budget.timing->verify_ms(cur.slots, cur.width, cur.is_tree,
                                                      budget.deterministic, spill);
        const float spent_d =
            budget.deterministic
                ? 0.0f
                : ((std::isfinite(cur.draft_ms) && cur.draft_ms >= 0.0f) ? cur.draft_ms : 0.0f);
        const float cur_ms = base_v + spent_d;
        const float delta_ms = budget.timing->extra_ms(cur, next, budget.deterministic, spill);
        const float next_ms = cur_ms + delta_ms;
        if (!(std::isfinite(cur_ms) && cur_ms > 0.0f && std::isfinite(delta_ms) &&
              delta_ms >= 0.0f && std::isfinite(next_ms) && next_ms > 0.0f &&
              std::isfinite(gain) && gain > 0.0f)) {
            return false;
        }
        return ((cur.exp_tokens + gain) / next_ms) >= ((cur.exp_tokens / cur_ms) * ts->margin);
    }
    return false;
}

bool should_continue(const DraftBudget& budget, const NextStep& next,
                     const RoundState& cur) noexcept {
    if (budget.stops.count == 0 || budget.stops.count > StopList::k_max_rules) return false;
    if (cur.width < 1 || cur.width >= k_max_spec_step_rows) return false;
    for (const StopRule& rule : budget.stops.span()) {
        if (!allow_step(rule, budget, next, cur)) return false;
    }
    return true;
}

TreeCut pick_tree_cut(const DraftBudget& budget, const VerifyCaps& caps, bool greedy,
                      int max_tree_nodes, int alt_tree_nodes, int max_width,
                      float tree_temp_greedy, float tree_temp_sampled,
                      float depth_decay) noexcept {
    if (budget.stops.count == 0 || budget.stops.count > StopList::k_max_rules) return {};
    const bool has_tree_cap = has_cap(caps, VerifyCaps::tree_greedy) ||
                              has_cap(caps, VerifyCaps::tree_topk) ||
                              has_cap(caps, VerifyCaps::tree_dense);
    if (!has_tree_cap) return {};
    if (!budget.deterministic && budget.cooldown_rounds > 0) return {};

    int cap_nodes = std::min(max_tree_nodes, k_max_tree_nodes);
    if (const auto* mw = budget.stops.find<MaxWidthStop>()) {
        cap_nodes = std::min(cap_nodes, mw->max_width);
    }
    if (cap_nodes < 4) return {};

    int chosen_nodes = cap_nodes;
    const auto* ts = budget.stops.find<ThroughputStop>();
    const auto* mp = budget.stops.find<MinProbStop>();
    if (ts != nullptr) {
        if (budget.timing == nullptr || !(std::isfinite(ts->margin) && ts->margin >= 1.0f)) {
            return {};
        }
        const float spill = budget.deterministic ? 0.0f : budget.spill_miss_rate;
        const float scale = budget.effective_accept_scale();
        const float plain_ms = budget.timing->verify_ms(1, 1, false, budget.deterministic, spill);
        if (!(std::isfinite(plain_ms) && plain_ms > 0.0f)) return {};

        std::array<int, 10> cands{};
        int cand_n = 0;
        for (int r : {4, 5, 8, 12, 16, 24, 32, 48, 64}) {
            if (r <= cap_nodes) cands[static_cast<std::size_t>(cand_n++)] = r;
        }
        if (cand_n == 0 || cands[static_cast<std::size_t>(cand_n - 1)] != cap_nodes) {
            cands[static_cast<std::size_t>(cand_n++)] = cap_nodes;
        }

        const float plain_rate = 1.0f / plain_ms;
        int best_r = 0;
        float best_rate = plain_rate;
        for (int i = 0; i < cand_n; ++i) {
            const int r = cands[static_cast<std::size_t>(i)];
            const float v_ms = budget.timing->verify_ms(1, r, true, budget.deterministic, spill);
            const float d_ms = budget.timing->draft_cost_ms(r, true, budget.deterministic);
            const float total_ms = v_ms + d_ms;
            if (!(std::isfinite(total_ms) && total_ms > 0.0f)) continue;
            const float exp_toks = optimistic_tree_tokens(r, scale);
            const float rate = exp_toks / total_ms;
            if (!std::isfinite(rate)) continue;
            if (best_r == 0) {
                if (rate >= plain_rate * ts->margin) {
                    best_r = r;
                    best_rate = rate;
                }
            } else if (rate > best_rate) {
                best_r = r;
                best_rate = rate;
            }
        }
        if (best_r < 4) return {};
        chosen_nodes = best_r;
    }

    float min_node_p = 0.0f;
    float walk_min_cum = 0.0f;
    if (mp != nullptr) {
        if (!(std::isfinite(mp->min_prob) && mp->min_prob >= 0.0f && mp->min_prob <= 1.0f)) {
            return {};
        }
        min_node_p = mp->min_prob;
        walk_min_cum = mp->min_prob;
    }

    float walk_step_cost = 0.0f;
    float walk_c0 = 0.0f;
    if (ts != nullptr && budget.timing != nullptr) {
        const float spill = budget.deterministic ? 0.0f : budget.spill_miss_rate;
        const float v1 = budget.timing->verify_ms(1, 1, false, budget.deterministic, spill);
        const float v2 = budget.timing->verify_ms(1, 2, false, budget.deterministic, spill);
        const float v8 = budget.timing->verify_ms(1, 8, false, budget.deterministic, spill);
        if (std::isfinite(v1) && v1 > 0.0f && std::isfinite(v8) && v8 > 0.0f) {
            const float slope = (v8 > v1) ? ((v8 - v1) / (7.0f * v1)) : 0.0f;
            walk_step_cost = std::clamp(slope, 0.01f, 0.50f);
            const float safe_v2 = (std::isfinite(v2) && v2 > v1) ? v2 : v1;
            walk_c0 = std::clamp(v1 / safe_v2, 0.50f, 0.99f);
        }
    }

    const float raw_temp = greedy ? tree_temp_greedy : tree_temp_sampled;
    const float eff_temp = (std::isfinite(raw_temp) && raw_temp > 0.0f) ? raw_temp : 1.25f;
    const float eff_decay =
        (std::isfinite(depth_decay) && depth_decay > 0.0f) ? std::clamp(depth_decay, 0.1f, 1.0f)
                                                           : 0.95f;
    const int eff_alt = (alt_tree_nodes >= 4 && alt_tree_nodes < chosen_nodes) ? alt_tree_nodes : 0;

    return TreeCut{
        .target_nodes = chosen_nodes,
        .alt_nodes = eff_alt,
        .max_width = std::clamp(max_width, 1, 16),
        .temperature = eff_temp,
        .depth_decay = eff_decay,
        .min_node_prob = min_node_p,
        .walk_min_cum_prob = walk_min_cum,
        .walk_step_cost = walk_step_cost,
        .walk_c0 = walk_c0,
    };
}

RoundPlan pick_round(const DraftBudget& budget, const RoundInput& in) noexcept {
    RoundPlan plain{.choice = RoundChoice::plain, .draft_tokens = 0, .verify_rows = 1};
    if (budget.stops.count == 0 || budget.stops.count > StopList::k_max_rules) return plain;
    if (in.rem_ctx_tokens <= 1 || in.rem_gen_tokens <= 1) return plain;
    if (!budget.deterministic && budget.cooldown_rounds > 0) return plain;

    int hard_max_rows = std::min({k_max_spec_step_rows, in.rem_ctx_tokens, in.rem_gen_tokens});
    if (const auto* mw = budget.stops.find<MaxWidthStop>()) {
        if (mw->max_width < 2) return plain;
        hard_max_rows = std::min(hard_max_rows, mw->max_width);
    }
    if (hard_max_rows < 2) return plain;

    const auto* ts = budget.stops.find<ThroughputStop>();
    const auto* mp = budget.stops.find<MinProbStop>();
    if (ts != nullptr && (budget.timing == nullptr || !(std::isfinite(ts->margin) && ts->margin >= 1.0f))) {
        return plain;
    }
    if (mp != nullptr && !(std::isfinite(mp->min_prob) && mp->min_prob >= 0.0f && mp->min_prob <= 1.0f)) {
        return plain;
    }

    const float scale = budget.effective_accept_scale();
    const float spill = budget.deterministic ? 0.0f : budget.spill_miss_rate;
    const float margin = ts != nullptr ? ts->margin : 1.0f;

    auto verify_cost = [&](int rows, bool is_tree) noexcept -> float {
        if (budget.timing != nullptr) {
            return budget.timing->verify_ms(1, rows, is_tree, budget.deterministic, spill);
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
            (std::isfinite(in.neural_exp_tokens) && in.neural_exp_tokens > 1.0f)
                ? in.neural_exp_tokens
                : 2.2f;
        const int n_rows = 1 + max_decode_k;
        const float n_v = verify_cost(n_rows, in.neural_supports_tree);
        const float n_d = budget.timing != nullptr
                              ? budget.timing->draft_cost_ms(n_rows, in.neural_supports_tree,
                                                             budget.deterministic)
                              : 0.0f;
        const float n_total = n_v + n_d;
        if (std::isfinite(n_total) && n_total > 0.0f) {
            neural_rate = n_exp / n_total;
        }
    }

    const SuffixWideMatch& sm = in.suffix_match;
    if (in.can_wide_verify && !in.stochastic && sm.count >= k_min_wide_draft_tokens &&
        in.max_wide_rows > in.max_decode_m) {
        const int dyn_cap = budget.deterministic
                                ? k_suffix_wide_max_tokens
                                : std::clamp(budget.wide_suffix_cap, k_min_wide_draft_tokens,
                                             k_suffix_wide_max_tokens);
        const int wide_cap_k = std::min({hard_max_rows - 1, in.max_wide_rows - 1, dyn_cap, sm.count});
        const bool strong_wide =
            sm.from_corpus ? (sm.match_len >= 10)
                           : (sm.match_len >= 10 || (sm.match_len >= 8 && sm.count >= 16) ||
                              (sm.match_len >= 6 && sm.count >= 32));
        if (strong_wide && wide_cap_k >= k_min_wide_draft_tokens) {
            int best_k = 0;
            float best_rate = std::max(plain_rate, neural_rate) * margin;
            for (int k : {15, 31, 63, 127}) {
                if (k > wide_cap_k) continue;
                const float p = suffix_step_prob(sm, scale);
                if (mp != nullptr && p < mp->min_prob) continue;
                const float e_suf = suffix_expected_tokens(sm, k, scale);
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

    if (!in.has_neural) {
        const int min_ml = sm.from_corpus ? 5 : 3;
        if (sm.count > 0 && sm.match_len >= min_ml && max_decode_k > 0) {
            const int w_ml = sm.from_corpus ? 7 : 5;
            const int cap_k = std::min({sm.count, max_decode_k, sm.match_len >= w_ml ? max_decode_k : 3});
            const float p = suffix_step_prob(sm, scale);
            int best_k = 0;
            float best_rate = plain_rate * margin;
            for (int k = 1; k <= cap_k; ++k) {
                if (mp != nullptr && std::pow(p, static_cast<float>(k)) < mp->min_prob) break;
                const float e_suf = suffix_expected_tokens(sm, k, scale);
                const float c_suf = verify_cost(1 + k, false) + k_suffix_lookup_ms;
                if (!(std::isfinite(c_suf) && c_suf > 0.0f)) continue;
                const float rate = e_suf / c_suf;
                if (ts == nullptr) {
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

    const bool strong_short =
        !in.stochastic ? sm.is_strong()
                       : (in.neural_allows_stochastic_suffix && sm.count >= 2 &&
                          sm.match_len >= in.min_stochastic_suffix_len);
    if (strong_short && !in.neural_supports_tree) {
        const int suf_k = std::min(sm.count, max_decode_k);
        const float e_suf = suffix_expected_tokens(sm, suf_k, scale);
        const float c_suf = verify_cost(1 + suf_k, false) + k_suffix_lookup_ms;
        const float suf_rate = (std::isfinite(c_suf) && c_suf > 0.0f) ? (e_suf / c_suf) : 0.0f;
        const bool beats_neural = (ts == nullptr) ? true : (suf_rate >= neural_rate);
        if (suf_k > 0 && beats_neural && (ts == nullptr || suf_rate >= plain_rate * margin)) {
            return RoundPlan{
                .choice = RoundChoice::suffix_short,
                .draft_tokens = suf_k,
                .verify_rows = 1 + suf_k,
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
    if (budget.stops.count == 0 || budget.stops.count > StopList::k_max_rules) return out;
    if (!budget.deterministic && budget.cooldown_rounds > 0) return out;

    const bool has_offloaded =
        budget.timing != nullptr && budget.timing->has_offloaded_experts();
    int eff_cap = effective_verify_row_cap(active_slots, row_cap, has_offloaded);
    if (const auto* mw = budget.stops.find<MaxWidthStop>()) {
        if (mw->max_width <= active_slots) return out;
        eff_cap = std::min(eff_cap, mem::floor_verify_bucket_rows(mw->max_width));
    }
    const int min_bucket_rows = mem::pick_slot_bucket(active_slots, max_slots);
    if (eff_cap <= active_slots || min_bucket_rows > eff_cap) return out;

    const auto* ts = budget.stops.find<ThroughputStop>();
    const auto* mp = budget.stops.find<MinProbStop>();
    if (ts != nullptr && (budget.timing == nullptr || !(std::isfinite(ts->margin) && ts->margin >= 1.0f))) {
        return out;
    }
    if (mp != nullptr && !(std::isfinite(mp->min_prob) && mp->min_prob >= 0.0f && mp->min_prob <= 1.0f)) {
        return out;
    }
    const float min_prob = mp != nullptr ? mp->min_prob : 0.0f;
    const float scale = budget.effective_accept_scale();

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
            if (mp != nullptr && step_index >= k_spec_min_draft_tokens &&
                (joint_prob * scale) < min_prob) {
                break;
            }
            if (candidate_count < k_max_window_candidates) {
                candidates[static_cast<std::size_t>(candidate_count++)] = StepCandidate{
                    static_cast<int16_t>(slot_index), static_cast<int16_t>(step_index),
                    std::min(1.0f, joint_prob * scale)};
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
    if (ts == nullptr || budget.timing == nullptr) {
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
        if (!budget.deterministic && offloaded && active_slots >= 4 &&
            !budget.timing->latency.is_measured({active_slots, min_bucket_rows, false, true})) {
            return out;
        }

        const int max_needed_bucket =
            std::min(eff_cap, mem::pick_verify_bucket_rows(active_slots + max_draft_rows));
        const float avg_exp_drafts =
            prefix_exp[static_cast<std::size_t>(max_draft_rows)] / static_cast<float>(active_slots);
        const int floor_bucket =
            offloaded
                ? min_bucket_rows
                : ((active_slots >= 5)
                       ? std::min(max_needed_bucket,
                                  mem::pick_verify_bucket_rows(
                                      std::min(eff_cap, active_slots * (1 + floor_steps))))
                       : ((active_slots == 4 && eff_cap >= 20 && avg_exp_drafts >= 0.8f)
                              ? std::min(max_needed_bucket, 20)
                              : min_bucket_rows));
        const int min_eval_bucket = std::max(min_bucket_rows, floor_bucket);
        std::array<int, mem::k_verify_bucket_rows.size()> eval_buckets{};
        int eval_count = 0;
        for (int bucket_rows : mem::k_verify_bucket_rows) {
            if (bucket_rows < min_eval_bucket || bucket_rows > max_needed_bucket) continue;
            eval_buckets[static_cast<std::size_t>(eval_count++)] = bucket_rows;
        }
        if (eval_count == 0) return out;

        const float spill = budget.deterministic ? 0.0f : budget.spill_miss_rate;
        const bool step_up_offloaded = !budget.deterministic && offloaded && active_slots >= 4;
        int best_idx = -1;
        const float plain_ms =
            budget.timing->verify_ms(active_slots, min_bucket_rows, false, budget.deterministic, spill);
        if (!(std::isfinite(plain_ms) && plain_ms > 0.0f)) return out;
        float best_rate = (static_cast<float>(active_slots) / plain_ms) * ts->margin;
        for (int i = 0; i < eval_count; ++i) {
            const int bucket_rows = eval_buckets[static_cast<std::size_t>(i)];
            const int take = std::min(max_draft_rows, bucket_rows - active_slots);
            if (take <= 0) continue;
            if (step_up_offloaded &&
                !budget.timing->latency.is_measured({active_slots, bucket_rows, false, true})) {
                break;
            }
            const float exp_tokens =
                static_cast<float>(active_slots) + prefix_exp[static_cast<std::size_t>(take)];
            const float b_ms = budget.timing->verify_ms(active_slots, bucket_rows, false,
                                                        budget.deterministic, spill);
            if (!(std::isfinite(b_ms) && b_ms > 0.0f)) continue;
            const float rate = exp_tokens / b_ms;
            if (std::isfinite(rate) && rate >= best_rate) {
                best_rate = rate;
                best_idx = i;
                best_take = take;
            }
        }

        if (!budget.deterministic) {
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

    if (budget.timing != nullptr && !obs.was_graph_capture) {
        if (std::isfinite(obs.verify_ms) && obs.verify_ms > 0.0f) {
            budget.timing->observe_latency(obs.slots, obs.verify_rows, obs.is_tree, obs.verify_ms,
                                           false, budget.spill_miss_rate);
        }
        if (std::isfinite(obs.draft_ms) && obs.draft_ms > 0.0f) {
            budget.timing->observe_draft_ms(obs.verify_rows, obs.is_tree, obs.draft_ms);
        }
        if (!obs.chain_step_probs.empty()) {
            const float step_ms =
                (std::isfinite(obs.draft_step_ms) && obs.draft_step_ms > 0.0f)
                    ? obs.draft_step_ms
                    : ((std::isfinite(obs.draft_ms) && obs.draft_ms > 0.0f)
                           ? (obs.draft_ms / static_cast<float>(obs.chain_step_probs.size()))
                           : 0.0f);
            budget.timing->observe_chain(obs.chain_step_probs, obs.accepted_tokens, step_ms);
        }
        if (obs.slots >= 2 && std::isfinite(obs.round_ms) && obs.round_ms > 0.0f) {
            budget.timing->observe_batch_round(obs.slots,
                                               obs.slots + std::max(0, obs.accepted_tokens),
                                               obs.draft_tokens > 0, obs.round_ms);
        }
    }

    if (budget.deterministic) return;

    if (obs.draft_tokens > 0) {
        ++budget.spec_rounds;
        const int clamped_acc = std::clamp(obs.accepted_tokens, 0, obs.draft_tokens);
        if (std::isfinite(obs.expected_accepted) && obs.expected_accepted > 0.1f) {
            const float ratio = std::clamp(
                static_cast<float>(clamped_acc) / obs.expected_accepted, k_accept_scale_min,
                k_accept_scale_max);
            const float cur = budget.effective_accept_scale();
            budget.accept_scale = std::clamp(
                cur + k_accept_scale_alpha * (ratio - cur), k_accept_scale_min, k_accept_scale_max);
        }
        if (obs.is_wide_suffix) {
            if (clamped_acc * 4 >= obs.draft_tokens * 3) {
                budget.wide_suffix_cap = std::min(k_suffix_wide_max_tokens,
                                                  std::max(31, budget.wide_suffix_cap * 2 + 1));
            } else if (clamped_acc * 2 < obs.draft_tokens) {
                budget.wide_suffix_cap =
                    std::max(k_min_wide_draft_tokens, budget.wide_suffix_cap / 2);
            }
        }
        if (clamped_acc == 0) {
            ++budget.low_accept_streak;
            if (budget.low_accept_streak >= 8) {
                budget.cooldown_rounds = 16;
                budget.low_accept_streak = 0;
            }
        } else {
            budget.low_accept_streak = 0;
        }
    } else if (budget.cooldown_rounds > 0) {
        --budget.cooldown_rounds;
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
