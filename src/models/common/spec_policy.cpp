#include "models/common/spec_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace seppia::draft {
namespace {

constexpr double k_prior_base_ms = 1.0;
constexpr double k_prior_per_row_ms = 0.015;
constexpr double k_prior_per_expert_ms = 0.012;
constexpr double k_draft_ema_alpha = 0.20;
constexpr double k_min_spec_gain_ratio = 1.005;
constexpr int k_max_window_candidates = 512;

bool solve_linear_system(const double matrix[3][3], const double rhs[3], int dim,
                         double solution[3]) noexcept {
    double aug[3][4]{};
    for (int row = 0; row < dim; ++row) {
        for (int col = 0; col < dim; ++col) aug[row][col] = matrix[row][col];
        aug[row][dim] = rhs[row];
    }
    for (int col = 0; col < dim; ++col) {
        int pivot_row = col;
        double pivot_abs = std::fabs(aug[col][col]);
        for (int row = col + 1; row < dim; ++row) {
            const double cand_abs = std::fabs(aug[row][col]);
            if (cand_abs > pivot_abs) {
                pivot_abs = cand_abs;
                pivot_row = row;
            }
        }
        if (pivot_abs < 1e-12) return false;
        if (pivot_row != col) {
            for (int c = col; c <= dim; ++c) std::swap(aug[col][c], aug[pivot_row][c]);
        }
        const double inv_pivot = 1.0 / aug[col][col];
        for (int c = col; c <= dim; ++c) aug[col][c] *= inv_pivot;
        for (int row = 0; row < dim; ++row) {
            if (row == col) continue;
            const double factor = aug[row][col];
            for (int c = col; c <= dim; ++c) aug[row][c] -= factor * aug[col][c];
        }
    }
    for (int i = 0; i < dim; ++i) {
        solution[i] = aug[i][dim];
        if (!std::isfinite(solution[i])) return false;
    }
    return true;
}

}  // namespace

void DraftCostModel::configure(int experts, int top_k) noexcept {
    experts_ = experts > 1 ? experts : 0;
    top_k_ = (experts_ > 1 && top_k > 0) ? std::min(top_k, experts_) : 0;
    if (sample_count_ > 0) refit_nnls();
}

void DraftCostModel::reset() noexcept {
    base_ms_ = 0.0;
    per_row_ms_ = 0.0;
    per_expert_ms_ = 0.0;
    draft_ms_ = 0.0;
    has_draft_sample_ = false;
    samples_ = {};
    sample_count_ = 0;
    sample_cursor_ = 0;
    fitted_ = false;
}

double DraftCostModel::expected_unique_experts(int rows) const noexcept {
    if (rows <= 0 || experts_ <= 1 || top_k_ <= 0) return 0.0;
    const double expert_count = static_cast<double>(experts_);
    const double miss_prob = 1.0 - static_cast<double>(top_k_) / expert_count;
    if (miss_prob <= 0.0) return expert_count;
    return expert_count * (1.0 - std::pow(miss_prob, static_cast<double>(rows)));
}

void DraftCostModel::observe_verify(int rows, double verify_ms, bool was_graph_capture) noexcept {
    if (was_graph_capture || rows <= 0 || !std::isfinite(verify_ms) || verify_ms <= 0.0) return;
    samples_[static_cast<std::size_t>(sample_cursor_)] = VerifyCostSample{rows, verify_ms};
    sample_cursor_ = (sample_cursor_ + 1) % k_sample_capacity;
    if (sample_count_ < k_sample_capacity) ++sample_count_;
    refit_nnls();
}

void DraftCostModel::observe_draft(double draft_ms) noexcept {
    if (!std::isfinite(draft_ms) || draft_ms < 0.0) return;
    if (!has_draft_sample_) {
        draft_ms_ = draft_ms;
        has_draft_sample_ = true;
    } else {
        draft_ms_ = (1.0 - k_draft_ema_alpha) * draft_ms_ + k_draft_ema_alpha * draft_ms;
    }
}

void DraftCostModel::refit_nnls() noexcept {
    fitted_ = false;
    if (sample_count_ < 4) return;
    int min_rows = samples_[0].verify_rows;
    int max_rows = samples_[0].verify_rows;
    for (int i = 1; i < sample_count_; ++i) {
        min_rows = std::min(min_rows, samples_[static_cast<std::size_t>(i)].verify_rows);
        max_rows = std::max(max_rows, samples_[static_cast<std::size_t>(i)].verify_rows);
    }
    if (min_rows == max_rows) return;

    double gram[3][3] = {};
    double rhs[3] = {};
    double target_sq_sum = 0.0;
    for (int i = 0; i < sample_count_; ++i) {
        const VerifyCostSample& sample = samples_[static_cast<std::size_t>(i)];
        const double features[3] = {1.0, static_cast<double>(sample.verify_rows),
                                    expected_unique_experts(sample.verify_rows)};
        const double step_ms = sample.step_ms;
        target_sq_sum += step_ms * step_ms;
        for (int row = 0; row < 3; ++row) {
            rhs[row] += features[row] * step_ms;
            for (int col = 0; col < 3; ++col) gram[row][col] += features[row] * features[col];
        }
    }

    double best_sse = std::numeric_limits<double>::infinity();
    double best_params[3] = {0.0, 0.0, 0.0};
    bool found = false;

    for (int active_mask = 1; active_mask < 8; ++active_mask) {
        int active_cols[3] = {};
        int dim = 0;
        for (int col = 0; col < 3; ++col) {
            if ((active_mask & (1 << col)) != 0) active_cols[dim++] = col;
        }
        double sub_matrix[3][3] = {};
        double sub_rhs[3] = {};
        for (int row = 0; row < dim; ++row) {
            sub_rhs[row] = rhs[active_cols[row]];
            for (int col = 0; col < dim; ++col) {
                sub_matrix[row][col] = gram[active_cols[row]][active_cols[col]];
            }
        }
        double sub_solution[3] = {};
        if (!solve_linear_system(sub_matrix, sub_rhs, dim, sub_solution)) continue;

        double params[3] = {0.0, 0.0, 0.0};
        bool non_negative = true;
        for (int row = 0; row < dim; ++row) {
            if (sub_solution[row] < -1e-9) {
                non_negative = false;
                break;
            }
            params[active_cols[row]] = std::max(0.0, sub_solution[row]);
        }
        if (!non_negative) continue;

        double sse = target_sq_sum;
        for (int row = 0; row < 3; ++row) {
            sse -= 2.0 * params[row] * rhs[row];
            for (int col = 0; col < 3; ++col) sse += params[row] * gram[row][col] * params[col];
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_params[0] = params[0];
            best_params[1] = params[1];
            best_params[2] = params[2];
            found = true;
        }
    }

    if (found && (best_params[0] + best_params[1] + best_params[2]) > 0.0) {
        base_ms_ = best_params[0];
        per_row_ms_ = best_params[1];
        per_expert_ms_ = best_params[2];
        fitted_ = true;
    }
}

double DraftCostModel::predict_verify_ms(int rows) const noexcept {
    const int clamped_rows = rows > 1 ? rows : 1;
    const double unique_experts = expected_unique_experts(clamped_rows);
    if (fitted_) {
        const double pred_ms =
            base_ms_ + per_row_ms_ * static_cast<double>(clamped_rows) +
            per_expert_ms_ * unique_experts;
        return pred_ms > 1e-4 ? pred_ms : 1e-4;
    }
    const double prior_ms =
        k_prior_base_ms + k_prior_per_row_ms * static_cast<double>(clamped_rows) +
        k_prior_per_expert_ms * unique_experts;
    if (sample_count_ > 0) {
        double scale_sum = 0.0;
        for (int i = 0; i < sample_count_; ++i) {
            const VerifyCostSample& sample = samples_[static_cast<std::size_t>(i)];
            const double sample_prior_ms =
                k_prior_base_ms + k_prior_per_row_ms * static_cast<double>(sample.verify_rows) +
                k_prior_per_expert_ms * expected_unique_experts(sample.verify_rows);
            if (sample_prior_ms > 1e-6) scale_sum += sample.step_ms / sample_prior_ms;
        }
        const double scale = scale_sum / static_cast<double>(sample_count_);
        if (std::isfinite(scale) && scale > 0.0) return std::max(1e-4, prior_ms * scale);
    }
    return prior_ms;
}

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots,
                                  const DraftCostModel& cost, int max_verify_rows,
                                  float min_cum_prob) noexcept {
    BatchWindowPlan out{};
    const int active_slots = std::min(static_cast<int>(slots.size()), models::k_max_active_slots);
    out.total_rows = active_slots;
    if (active_slots <= 0 || max_verify_rows <= active_slots) return out;

    struct StepCandidate {
        int16_t slot_index = 0;
        int16_t step_index = 0;
        float joint_prob = 0.0f;
        bool is_neural = false;
    };
    std::array<StepCandidate, k_max_window_candidates> candidates{};
    int candidate_count = 0;

    for (int slot_idx = 0; slot_idx < active_slots; ++slot_idx) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_idx)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step = 0; step < limit_tokens && candidate_count < k_max_window_candidates;
             ++step) {
            joint_prob *= std::clamp(slot.step_probs[step], 0.0f, 1.0f);
            if (joint_prob < min_cum_prob) break;
            candidates[static_cast<std::size_t>(candidate_count++)] = StepCandidate{
                static_cast<int16_t>(slot_idx), static_cast<int16_t>(step), joint_prob,
                slot.has_neural};
        }
    }
    if (candidate_count == 0) return out;

    std::sort(candidates.begin(), candidates.begin() + candidate_count,
              [](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int min_bucket_rows = models::pick_slot_bucket(active_slots);
    const double baseline_ms = std::max(1e-4, cost.predict_verify_ms(min_bucket_rows));
    const double baseline_rate = static_cast<double>(active_slots) / baseline_ms;
    const double draft_ms = cost.sample_count() > 0 ? cost.draft_ms() : 0.0;
    double best_rate = baseline_rate;
    int best_draft_rows = 0;
    double expected_tokens = static_cast<double>(active_slots);
    bool uses_neural = false;
    const int max_draft_rows = std::min(candidate_count, max_verify_rows - active_slots);

    for (int draft_rows = 1; draft_rows <= max_draft_rows; ++draft_rows) {
        const StepCandidate& cand = candidates[static_cast<std::size_t>(draft_rows - 1)];
        const int total_rows = active_slots + draft_rows;
        const int bucket_rows =
            models::pick_verify_bucket_rows(std::max(total_rows, min_bucket_rows));
        if (bucket_rows > max_verify_rows) break;
        expected_tokens += static_cast<double>(cand.joint_prob);
        if (cand.is_neural) uses_neural = true;
        const double step_ms =
            std::max(1e-4, cost.predict_verify_ms(bucket_rows) + (uses_neural ? draft_ms : 0.0));
        const double rate = expected_tokens / step_ms;
        if (rate > best_rate) {
            best_rate = rate;
            best_draft_rows = draft_rows;
        }
    }

    if (best_draft_rows <= 0 || best_rate <= baseline_rate * k_min_spec_gain_ratio) return out;

    for (int i = 0; i < best_draft_rows; ++i) {
        const StepCandidate& cand = candidates[static_cast<std::size_t>(i)];
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(cand.slot_index)];
        const int32_t want = static_cast<int32_t>(cand.step_index) + 1;
        if (want > chosen) chosen = want;
    }
    out.total_rows = active_slots + best_draft_rows;
    out.verify_bucket_rows =
        models::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace seppia::draft
