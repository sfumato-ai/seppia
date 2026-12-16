#include "models/common/batch.h"
#include "models/common/spec_policy.h"
#include "models/common/suffix.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::draft;

void test_verify_bucket_exact_1_to_32() {
    for (int r = 1; r <= 32; ++r) {
        SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(r), r);
    }
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(33), 40);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(40), 40);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(41), 48);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(64), 64);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(128), 128);
}

void test_draft_cost_model_prior_and_nnls() {
    DraftCostModel model;
    model.configure(256, 8);

    SEPPIA_TEST_NEAR(model.expected_unique_experts(0), 0.0, 1e-9);
    SEPPIA_TEST_NEAR(model.expected_unique_experts(1), 8.0, 1e-6);
    const double u4 = model.expected_unique_experts(4);
    const double u16 = model.expected_unique_experts(16);
    SEPPIA_TEST_CHECK(u4 > 25.0 && u4 < 32.0);
    SEPPIA_TEST_CHECK(u16 > u4 && u16 < 128.0);

    model.observe_verify(4, 50.0, true);
    SEPPIA_TEST_EQ(model.sample_count(), 0);
    model.observe_verify(4, std::numeric_limits<double>::quiet_NaN(), false);
    model.observe_verify(4, 0.0, false);
    model.observe_verify(4, -3.0, false);
    SEPPIA_TEST_EQ(model.sample_count(), 0);

    model.observe_verify(4, 5.0, false);
    SEPPIA_TEST_EQ(model.sample_count(), 1);
    SEPPIA_TEST_CHECK(!model.is_fitted());
    SEPPIA_TEST_NEAR(model.predict_verify_ms(4), 5.0, 1e-4);

    constexpr double k_a = 1.8;
    constexpr double k_b = 0.06;
    constexpr double k_c = 0.09;
    model.reset();
    model.configure(256, 8);
    const std::array<int, 8> rows_seq = {4, 6, 8, 12, 16, 20, 24, 32};
    for (int rep = 0; rep < 3; ++rep) {
        for (int r : rows_seq) {
            const double y = k_a + k_b * static_cast<double>(r) +
                             k_c * model.expected_unique_experts(r);
            model.observe_verify(r, y, false);
        }
    }
    SEPPIA_TEST_CHECK(model.is_fitted());
    SEPPIA_TEST_EQ(model.sample_count(), 24);
    for (int r : {1, 4, 10, 16, 28, 32}) {
        const double truth =
            k_a + k_b * static_cast<double>(r) + k_c * model.expected_unique_experts(r);
        SEPPIA_TEST_NEAR(model.predict_verify_ms(r), truth, 1e-3);
    }

    model.observe_draft(1.0);
    SEPPIA_TEST_NEAR(model.draft_ms(), 1.0, 1e-6);
    model.observe_draft(2.0);
    SEPPIA_TEST_NEAR(model.draft_ms(), 1.2, 1e-6);
    model.observe_draft(-1.0);
    SEPPIA_TEST_NEAR(model.draft_ms(), 1.2, 1e-6);

    model.reset();
    SEPPIA_TEST_CHECK(!model.is_fitted());
    SEPPIA_TEST_EQ(model.sample_count(), 0);
    SEPPIA_TEST_NEAR(model.draft_ms(), 0.0, 1e-9);
}

void test_plan_batch_window_marginal_gain_and_gating() {
    DraftCostModel model;
    model.configure(256, 8);
    for (int r : {4, 8, 12, 16, 20, 24}) {
        const double y = 2.0 + 0.05 * static_cast<double>(r) +
                         0.06 * model.expected_unique_experts(r);
        model.observe_verify(r, y, false);
    }
    model.observe_draft(0.6);

    const std::array<float, 4> high_p = {0.95f, 0.90f, 0.85f, 0.80f};
    const std::array<float, 4> med_p = {0.80f, 0.60f, 0.30f, 0.10f};
    const std::array<float, 4> low_p = {0.10f, 0.10f, 0.10f, 0.10f};

    std::array<SlotDraftCandidate, 4> slots = {
        SlotDraftCandidate{0, 4, 4, true, false, high_p.data()},
        SlotDraftCandidate{1, 4, 4, true, false, med_p.data()},
        SlotDraftCandidate{2, 4, 4, true, false, low_p.data()},
        SlotDraftCandidate{3, 0, 4, true, false, high_p.data()},
    };

    const BatchWindowPlan plan = plan_batch_window(slots, model, 32);
    SEPPIA_TEST_CHECK(plan.use_spec);
    SEPPIA_TEST_CHECK(plan.chosen_drafts[0] >= 3);
    SEPPIA_TEST_CHECK(plan.chosen_drafts[1] >= 1 && plan.chosen_drafts[1] <= plan.chosen_drafts[0]);
    SEPPIA_TEST_EQ(plan.chosen_drafts[2], 0);
    SEPPIA_TEST_EQ(plan.chosen_drafts[3], 0);
    SEPPIA_TEST_EQ(plan.total_rows, 4 + plan.chosen_drafts[0] + plan.chosen_drafts[1]);
    SEPPIA_TEST_EQ(plan.verify_bucket_rows, models::pick_verify_bucket_rows(plan.total_rows));

    DraftCostModel slow_draft = model;
    for (int i = 0; i < 32; ++i) slow_draft.observe_draft(25.0);
    const BatchWindowPlan plain = plan_batch_window(slots, slow_draft, 32);
    SEPPIA_TEST_CHECK(!plain.use_spec);
    SEPPIA_TEST_EQ(plain.verify_bucket_rows, 0);
    SEPPIA_TEST_EQ(plain.total_rows, 4);

    std::array<SlotDraftCandidate, 4> suffix_slots = {
        SlotDraftCandidate{0, 4, 4, false, true, high_p.data()},
        SlotDraftCandidate{1, 4, 4, false, true, high_p.data()},
        SlotDraftCandidate{2, 4, 4, false, true, high_p.data()},
        SlotDraftCandidate{3, 4, 4, false, true, high_p.data()},
    };
    const BatchWindowPlan suf_plan = plan_batch_window(suffix_slots, slow_draft, 32);
    SEPPIA_TEST_CHECK(suf_plan.use_spec);
    SEPPIA_TEST_CHECK(suf_plan.total_rows > 4);

    const std::array<float, 1> one_p = {0.95f};
    std::array<SlotDraftCandidate, 6> partial_slots = {
        SlotDraftCandidate{0, 1, 1, false, true, one_p.data()},
        SlotDraftCandidate{1, 0, 0, false, false, nullptr},
        SlotDraftCandidate{2, 0, 0, false, false, nullptr},
        SlotDraftCandidate{3, 0, 0, false, false, nullptr},
        SlotDraftCandidate{4, 0, 0, false, false, nullptr},
        SlotDraftCandidate{5, 0, 0, false, false, nullptr},
    };
    const BatchWindowPlan partial_plan = plan_batch_window(partial_slots, model, 32);
    SEPPIA_TEST_CHECK(partial_plan.use_spec);
    SEPPIA_TEST_EQ(partial_plan.total_rows, 7);
    SEPPIA_TEST_EQ(partial_plan.verify_bucket_rows, 8);
}

void test_suffix_slot_pool_64_slots_isolation() {
    SuffixSlotPool pool(k_suffix_placeholder_sentinel);
    const int allocated = pool.init(64, nullptr);
    SEPPIA_TEST_EQ(allocated, 64);
    SEPPIA_TEST_EQ(pool.slot_count(), 64);

    for (int s = 0; s < 64; ++s) {
        const int32_t base = 1000 + s * 100;
        const std::vector<int32_t> pattern = {
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6,
            base + 7, base + 8, base + 1, base + 2, base + 3, base + 4,
        };
        pool.observe_slot(s, 0, pattern);
    }

    std::vector<ProposeSlot> reqs(64);
    for (int s = 0; s < 64; ++s) {
        reqs[static_cast<std::size_t>(s)] = ProposeSlot{
            .slot_id = s,
            .anchor_token_id = 1000 + s * 100 + 4,
            .token_pos = 12,
            .max_draft_tokens = 3,
            .temperature = 0.0f,
            .rng_seed = 42,
        };
    }

    constexpr int k_stride = 4;
    std::vector<int32_t> out_tokens(64 * k_stride, -1);
    std::vector<float> out_confs(64 * k_stride, 0.0f);
    std::vector<int32_t> out_counts(64, 0);
    pool.propose_slots(reqs, out_tokens, out_confs, out_counts, k_stride);

    for (int s = 0; s < 64; ++s) {
        const int32_t base = 1000 + s * 100;
        SEPPIA_TEST_EQ(out_counts[static_cast<std::size_t>(s)], 3);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 0)], base + 5);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 1)], base + 6);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 2)], base + 7);
    }

    pool.reset_slot(17);
    std::vector<int32_t> single_tok(k_stride, -1);
    std::vector<float> single_conf(k_stride, 0.0f);
    std::vector<int32_t> single_cnt(1, 99);
    const ProposeSlot req17 = reqs[17];
    pool.propose_slots(std::span<const ProposeSlot>(&req17, 1), single_tok, single_conf, single_cnt,
                       k_stride);
    SEPPIA_TEST_EQ(single_cnt[0], 0);

    SEPPIA_TEST_EQ(pool.slot(0).size(), std::size_t{12});
    pool.reset_slot(0);
    SEPPIA_TEST_EQ(pool.slot(0).size(), std::size_t{0});
}

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_verify_bucket_exact_1_to_32();
        test_draft_cost_model_prior_and_nnls();
        test_plan_batch_window_marginal_gain_and_gating();
        test_suffix_slot_pool_64_slots_isolation();
    });
}
