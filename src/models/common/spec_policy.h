#pragma once

#include "models/common/batch.h"
#include "seppia/draft.h"

#include <array>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::draft {

struct VerifyCostSample {
    int verify_rows = 0;
    double step_ms = 0.0;
};
static_assert(std::is_trivially_copyable_v<VerifyCostSample>);
static_assert(!std::is_polymorphic_v<VerifyCostSample>);

class DraftCostModel {
  public:
    void configure(int experts, int top_k) noexcept;
    void reset() noexcept;

    void observe_verify(int rows, double verify_ms, bool was_graph_capture = false) noexcept;
    void observe_draft(double draft_ms) noexcept;

    double expected_unique_experts(int rows) const noexcept;
    double predict_verify_ms(int rows) const noexcept;
    double draft_ms() const noexcept { return draft_ms_; }
    bool is_fitted() const noexcept { return fitted_; }
    int sample_count() const noexcept { return sample_count_; }

  private:
    static constexpr int k_sample_capacity = 24;
    void refit_nnls() noexcept;

    int experts_ = 256;
    int top_k_ = 8;
    double base_ms_ = 0.0;
    double per_row_ms_ = 0.0;
    double per_expert_ms_ = 0.0;
    double draft_ms_ = 0.0;
    bool has_draft_sample_ = false;
    std::array<VerifyCostSample, k_sample_capacity> samples_{};
    int sample_count_ = 0;
    int sample_cursor_ = 0;
    bool fitted_ = false;
};

struct SlotDraftCandidate {
    int32_t slot_id = -1;
    int32_t max_allowed_drafts = 0;
    int32_t proposed_count = 0;
    bool has_neural = false;
    bool has_suffix = false;
    const float* step_probs = nullptr;
};
static_assert(std::is_trivially_copyable_v<SlotDraftCandidate>);
static_assert(!std::is_polymorphic_v<SlotDraftCandidate>);

struct BatchWindowPlan {
    std::array<int32_t, models::k_max_active_slots> chosen_drafts{};
    int total_rows = 0;
    int verify_bucket_rows = 0;
    bool use_spec = false;
};
static_assert(std::is_trivially_copyable_v<BatchWindowPlan>);
static_assert(!std::is_polymorphic_v<BatchWindowPlan>);

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots,
                                  const DraftCostModel& cost, int max_verify_rows,
                                  float min_cum_prob = 0.15f) noexcept;

}  // namespace seppia::draft
