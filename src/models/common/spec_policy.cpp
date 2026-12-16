#include "models/common/spec_policy.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace seppia::draft {
namespace {

constexpr int k_max_window_candidates = 512;

struct StepCandidate {
    int16_t slot_index = 0;
    int16_t step_index = 0;
    float joint_prob = 0.0f;
};

}  // namespace

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots, int max_verify_rows,
                                  bool has_offloaded_experts, float min_cum_prob,
                                  int max_slots) noexcept {
    BatchWindowPlan out{};
    const int active_slots = std::min(static_cast<int>(slots.size()), models::k_max_active_slots);
    out.total_rows = active_slots;
    if (active_slots <= 0) return out;

    const int row_cap =
        effective_verify_row_cap(active_slots, max_verify_rows, has_offloaded_experts);
    const int min_bucket_rows = models::pick_slot_bucket(active_slots, max_slots);
    if (row_cap <= active_slots || min_bucket_rows > row_cap) return out;

    std::array<StepCandidate, k_max_window_candidates> floor_candidates{};
    std::array<StepCandidate, k_max_window_candidates> bonus_candidates{};
    int floor_count = 0;
    int bonus_count = 0;

    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            joint_prob *= std::clamp(slot.step_probs[step_index], 0.0f, 1.0f);
            if (joint_prob <= 0.0f) break;
            const StepCandidate candidate{static_cast<int16_t>(slot_index),
                                          static_cast<int16_t>(step_index), joint_prob};
            if (step_index < k_spec_min_draft_tokens) {
                if (floor_count < k_max_window_candidates) {
                    floor_candidates[static_cast<std::size_t>(floor_count++)] = candidate;
                }
            } else if (joint_prob >= min_cum_prob) {
                if (bonus_count < k_max_window_candidates) {
                    bonus_candidates[static_cast<std::size_t>(bonus_count++)] = candidate;
                }
            } else {
                break;
            }
        }
    }
    if (floor_count == 0 && bonus_count == 0) return out;

    std::sort(floor_candidates.begin(), floor_candidates.begin() + floor_count,
              [](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  return lhs.slot_index < rhs.slot_index;
              });
    std::sort(bonus_candidates.begin(), bonus_candidates.begin() + bonus_count,
              [](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = row_cap - active_slots;
    int selected_draft_rows = 0;
    auto accept_candidate = [&](const StepCandidate& candidate) noexcept {
        if (selected_draft_rows >= max_draft_rows) return;
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(candidate.slot_index)];
        if (candidate.step_index != chosen) return;
        chosen = static_cast<int32_t>(candidate.step_index) + 1;
        ++selected_draft_rows;
    };

    for (int idx = 0; idx < floor_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(floor_candidates[static_cast<std::size_t>(idx)]);
    }
    for (int idx = 0; idx < bonus_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(bonus_candidates[static_cast<std::size_t>(idx)]);
    }

    if (selected_draft_rows <= 0) return out;

    out.total_rows = active_slots + selected_draft_rows;
    out.verify_bucket_rows =
        models::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace seppia::draft
