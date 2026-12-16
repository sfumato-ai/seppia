#include "models/common/spec_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace seppia::draft {
namespace {

constexpr double k_prior_a = 1.0;
constexpr double k_prior_b = 0.015;
constexpr double k_prior_c = 0.012;
constexpr double k_draft_ema_alpha = 0.20;
constexpr double k_min_spec_gain_ratio = 1.005;
constexpr int k_max_window_cands = 512;

bool solve_linear_system(const double a[3][3], const double b[3], int n, double x[3]) noexcept {
    if (n == 1) {
        if (std::fabs(a[0][0]) < 1e-12) return false;
        x[0] = b[0] / a[0][0];
        return std::isfinite(x[0]);
    }
    if (n == 2) {
        const double det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if (std::fabs(det) < 1e-12) return false;
        x[0] = (b[0] * a[1][1] - a[0][1] * b[1]) / det;
        x[1] = (a[0][0] * b[1] - b[0] * a[1][0]) / det;
        return std::isfinite(x[0]) && std::isfinite(x[1]);
    }
    double m[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m[r][c] = a[r][c];
        m[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::fabs(m[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double v = std::fabs(m[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(m[col][c], m[piv][c]);
        }
        const double inv = 1.0 / m[col][col];
        for (int c = col; c < 4; ++c) m[col][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = m[r][col];
            for (int c = col; c < 4; ++c) m[r][c] -= f * m[col][c];
        }
    }
    for (int i = 0; i < 3; ++i) {
        x[i] = m[i][3];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

}  // namespace

void DraftCostModel::configure(int experts, int top_k) noexcept {
    experts_ = experts > 1 ? experts : 0;
    top_k_ = (experts_ > 1 && top_k > 0) ? std::min(top_k, experts_) : 0;
    if (hist_count_ > 0) refit_nnls();
}

void DraftCostModel::reset() noexcept {
    a_ms_ = 0.0;
    b_ms_ = 0.0;
    c_ms_ = 0.0;
    draft_ms_ = 0.0;
    has_draft_obs_ = false;
    hist_ = {};
    hist_count_ = 0;
    hist_cursor_ = 0;
    fitted_ = false;
}

double DraftCostModel::expected_unique_experts(int rows) const noexcept {
    if (rows <= 0 || experts_ <= 1 || top_k_ <= 0) return 0.0;
    const double e = static_cast<double>(experts_);
    const double p_miss = 1.0 - static_cast<double>(top_k_) / e;
    if (p_miss <= 0.0) return e;
    return e * (1.0 - std::pow(p_miss, static_cast<double>(rows)));
}

void DraftCostModel::observe_verify(int rows, double verify_ms, bool was_graph_capture) noexcept {
    if (was_graph_capture || rows <= 0 || !std::isfinite(verify_ms) || verify_ms <= 0.0) return;
    hist_[static_cast<std::size_t>(hist_cursor_)] = DraftCostObs{rows, verify_ms};
    hist_cursor_ = (hist_cursor_ + 1) % k_hist_cap;
    if (hist_count_ < k_hist_cap) ++hist_count_;
    refit_nnls();
}

void DraftCostModel::observe_draft(double draft_ms) noexcept {
    if (!std::isfinite(draft_ms) || draft_ms < 0.0) return;
    if (!has_draft_obs_) {
        draft_ms_ = draft_ms;
        has_draft_obs_ = true;
    } else {
        draft_ms_ = (1.0 - k_draft_ema_alpha) * draft_ms_ + k_draft_ema_alpha * draft_ms;
    }
}

void DraftCostModel::refit_nnls() noexcept {
    fitted_ = false;
    if (hist_count_ < 4) return;
    int min_r = hist_[0].verify_rows;
    int max_r = hist_[0].verify_rows;
    for (int i = 1; i < hist_count_; ++i) {
        min_r = std::min(min_r, hist_[static_cast<std::size_t>(i)].verify_rows);
        max_r = std::max(max_r, hist_[static_cast<std::size_t>(i)].verify_rows);
    }
    if (min_r == max_r) return;

    double g[3][3] = {};
    double rhs[3] = {};
    double y2 = 0.0;
    for (int i = 0; i < hist_count_; ++i) {
        const DraftCostObs& o = hist_[static_cast<std::size_t>(i)];
        const double f[3] = {1.0, static_cast<double>(o.verify_rows),
                             expected_unique_experts(o.verify_rows)};
        const double y = o.step_ms;
        y2 += y * y;
        for (int r = 0; r < 3; ++r) {
            rhs[r] += f[r] * y;
            for (int c = 0; c < 3; ++c) g[r][c] += f[r] * f[c];
        }
    }

    double best_sse = std::numeric_limits<double>::infinity();
    double best_p[3] = {0.0, 0.0, 0.0};
    bool found = false;

    for (int mask = 1; mask < 8; ++mask) {
        int idx[3] = {};
        int n = 0;
        for (int j = 0; j < 3; ++j) {
            if ((mask & (1 << j)) != 0) idx[n++] = j;
        }
        double sub_a[3][3] = {};
        double sub_b[3] = {};
        for (int r = 0; r < n; ++r) {
            sub_b[r] = rhs[idx[r]];
            for (int c = 0; c < n; ++c) sub_a[r][c] = g[idx[r]][idx[c]];
        }
        double sub_x[3] = {};
        if (!solve_linear_system(sub_a, sub_b, n, sub_x)) continue;

        double p[3] = {0.0, 0.0, 0.0};
        bool nonneg = true;
        for (int r = 0; r < n; ++r) {
            if (sub_x[r] < -1e-9) {
                nonneg = false;
                break;
            }
            p[idx[r]] = std::max(0.0, sub_x[r]);
        }
        if (!nonneg) continue;

        double sse = y2;
        for (int r = 0; r < 3; ++r) {
            sse -= 2.0 * p[r] * rhs[r];
            for (int c = 0; c < 3; ++c) sse += p[r] * g[r][c] * p[c];
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_p[0] = p[0];
            best_p[1] = p[1];
            best_p[2] = p[2];
            found = true;
        }
    }

    if (found && (best_p[0] + best_p[1] + best_p[2]) > 0.0) {
        a_ms_ = best_p[0];
        b_ms_ = best_p[1];
        c_ms_ = best_p[2];
        fitted_ = true;
    }
}

double DraftCostModel::predict_verify_ms(int rows) const noexcept {
    const int r = rows > 1 ? rows : 1;
    const double u = expected_unique_experts(r);
    if (fitted_) {
        const double pred = a_ms_ + b_ms_ * static_cast<double>(r) + c_ms_ * u;
        return pred > 1e-4 ? pred : 1e-4;
    }
    const double prior = k_prior_a + k_prior_b * static_cast<double>(r) + k_prior_c * u;
    if (hist_count_ > 0) {
        double sum_scale = 0.0;
        for (int i = 0; i < hist_count_; ++i) {
            const DraftCostObs& o = hist_[static_cast<std::size_t>(i)];
            const double op = k_prior_a + k_prior_b * static_cast<double>(o.verify_rows) +
                              k_prior_c * expected_unique_experts(o.verify_rows);
            if (op > 1e-6) sum_scale += o.step_ms / op;
        }
        const double scale = sum_scale / static_cast<double>(hist_count_);
        if (std::isfinite(scale) && scale > 0.0) return std::max(1e-4, prior * scale);
    }
    return prior;
}

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots,
                                  const DraftCostModel& cost, int max_verify_rows,
                                  float min_cum_prob) noexcept {
    BatchWindowPlan out{};
    const int active = std::min(static_cast<int>(slots.size()), models::k_max_active_slots);
    out.total_rows = active;
    if (active <= 0 || max_verify_rows <= active) return out;

    struct Cand {
        int16_t slot_idx = 0;
        int16_t step_idx = 0;
        float joint_prob = 0.0f;
        bool is_neural = false;
    };
    std::array<Cand, k_max_window_cands> cands{};
    int cand_n = 0;

    for (int s = 0; s < active; ++s) {
        const SlotDraftCandidate& sc = slots[static_cast<std::size_t>(s)];
        if (sc.slot_id < 0 || sc.max_allowed_drafts <= 0 || sc.proposed_count <= 0 ||
            sc.step_probs == nullptr) {
            continue;
        }
        const int lim = std::min(sc.max_allowed_drafts, sc.proposed_count);
        float joint = 1.0f;
        for (int k = 0; k < lim && cand_n < k_max_window_cands; ++k) {
            const float p = std::clamp(sc.step_probs[k], 0.0f, 1.0f);
            joint *= p;
            if (joint < min_cum_prob) break;
            cands[static_cast<std::size_t>(cand_n++)] =
                Cand{static_cast<int16_t>(s), static_cast<int16_t>(k), joint, sc.has_neural};
        }
    }
    if (cand_n == 0) return out;

    std::sort(cands.begin(), cands.begin() + cand_n, [](const Cand& a, const Cand& b) noexcept {
        if (a.joint_prob != b.joint_prob) return a.joint_prob > b.joint_prob;
        if (a.step_idx != b.step_idx) return a.step_idx < b.step_idx;
        return a.slot_idx < b.slot_idx;
    });

    const int min_bucket_rows = models::pick_slot_bucket(active);
    const double plain_ms = std::max(1e-4, cost.predict_verify_ms(min_bucket_rows));
    const double plain_rate = static_cast<double>(active) / plain_ms;
    const double draft_ms = cost.sample_count() > 0 ? cost.draft_ms() : 0.0;
    double best_rate = plain_rate;
    int best_n = 0;
    double exp_tokens = static_cast<double>(active);
    bool uses_neural = false;
    const int max_extra = std::min(cand_n, max_verify_rows - active);

    for (int n = 1; n <= max_extra; ++n) {
        const Cand& c = cands[static_cast<std::size_t>(n - 1)];
        const int total_r = active + n;
        const int bucket_r = models::pick_verify_bucket_rows(std::max(total_r, min_bucket_rows));
        if (bucket_r > max_verify_rows) break;
        exp_tokens += static_cast<double>(c.joint_prob);
        if (c.is_neural) uses_neural = true;
        const double step_ms =
            std::max(1e-4, cost.predict_verify_ms(bucket_r) + (uses_neural ? draft_ms : 0.0));
        const double rate = exp_tokens / step_ms;
        if (rate > best_rate) {
            best_rate = rate;
            best_n = n;
        }
    }

    if (best_n <= 0 || best_rate <= plain_rate * k_min_spec_gain_ratio) return out;

    for (int i = 0; i < best_n; ++i) {
        const Cand& c = cands[static_cast<std::size_t>(i)];
        int32_t& d = out.chosen_drafts[static_cast<std::size_t>(c.slot_idx)];
        const int32_t want = static_cast<int32_t>(c.step_idx) + 1;
        if (want > d) d = want;
    }
    out.total_rows = active + best_n;
    out.verify_bucket_rows =
        models::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace seppia::draft
