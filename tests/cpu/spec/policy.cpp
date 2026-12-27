#include "models/common/batch.h"
#include "models/common/head_policy.h"
#include "models/common/dflash2_config.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/suffix.h"
#include "test_support.h"

#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::draft;

void test_verify_bucket_coarse_and_pro6000() {
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(1), 1);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(2), 2);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(3), 4);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(4), 4);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(5), 6);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(6), 6);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(7), 8);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(8), 8);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(9), 12);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(12), 12);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(13), 16);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(20), 20);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(24), 24);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(25), 32);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(33), 48);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(48), 48);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(64), 64);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(80), 80);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(96), 96);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(112), 112);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(128), 128);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(31), 24);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(20), 20);
}

void test_spec_policy_offloaded_moe_guard() {
    SEPPIA_TEST_EQ(dflash2::batch_block_size(1, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(2, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(2, 32, 8, true), 7);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(3, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(4, 48, 8, false), 7);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(4, 32, 8, true), 5);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(3, 32, 8, true), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(5, 48, 8, false), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(5, 32, 8, true), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(8, 48, 8, false), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(8, 32, 8, true), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(9, 48, 8, false), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(9, 32, 8, true), 3);

    SEPPIA_TEST_EQ(effective_verify_row_cap(1, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, false), 32);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, true), 20);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(8, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(32, 64, false), 64);
    SEPPIA_TEST_EQ(effective_verify_row_cap(32, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(64, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, true), 20);

    const WarmVerifyCaps res_caps = compute_warm_verify_caps(4, 128, false);
    SEPPIA_TEST_EQ(res_caps.solo_rows, 128);
    SEPPIA_TEST_EQ(res_caps.batch_rows, 128);
    const WarmVerifyCaps off_caps_4 = compute_warm_verify_caps(4, 128, true);
    SEPPIA_TEST_EQ(off_caps_4.solo_rows, 128);
    SEPPIA_TEST_EQ(off_caps_4.batch_rows, 20);
    const WarmVerifyCaps off_caps_2 = compute_warm_verify_caps(2, 48, true);
    SEPPIA_TEST_EQ(off_caps_2.solo_rows, 48);
    SEPPIA_TEST_EQ(off_caps_2.batch_rows, 12);
    const WarmVerifyCaps off_caps_1 = compute_warm_verify_caps(1, 128, true);
    SEPPIA_TEST_EQ(off_caps_1.solo_rows, 128);
    SEPPIA_TEST_EQ(off_caps_1.batch_rows, 128);

    const std::array<float, 7> high_probs = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
    std::array<SlotDraftCandidate, 4> resident_slots = {
        SlotDraftCandidate{0, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{3, 7, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan resident_plan = plan_batch_window(resident_slots, 32, false);
    SEPPIA_TEST_CHECK(resident_plan.use_spec);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(resident_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 7);
    }
    SEPPIA_TEST_EQ(resident_plan.total_rows, 32);
    SEPPIA_TEST_EQ(resident_plan.verify_bucket_rows, 32);

    const BatchWindowPlan offloaded_plan = plan_batch_window(resident_slots, 32, true);
    SEPPIA_TEST_CHECK(offloaded_plan.use_spec);
    SEPPIA_TEST_EQ(offloaded_plan.total_rows, 20);
    SEPPIA_TEST_EQ(offloaded_plan.verify_bucket_rows, 20);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(offloaded_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 4);
    }

    const std::array<float, 7> med_probs = {0.80f, 0.60f, 0.40f, 0.20f, 0.10f, 0.10f, 0.10f};
    const std::array<float, 7> low_probs = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    std::array<SlotDraftCandidate, 4> mixed_slots = {
        SlotDraftCandidate{0, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 7, true, false, med_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, low_probs.data()},
        SlotDraftCandidate{3, 0, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan mixed_plan = plan_batch_window(mixed_slots, 32, false);
    SEPPIA_TEST_CHECK(mixed_plan.use_spec);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[0], 7);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[1], 3);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[2], k_spec_min_draft_tokens);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[3], 0);
    SEPPIA_TEST_EQ(mixed_plan.total_rows, 4 + 7 + 3 + 2);
    SEPPIA_TEST_EQ(mixed_plan.verify_bucket_rows, 16);

    std::array<SlotDraftCandidate, 4> zero_slots = {
        SlotDraftCandidate{0, 0, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 0, true, false, high_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, nullptr},
        SlotDraftCandidate{-1, 7, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan empty_plan = plan_batch_window(zero_slots, 32, false);
    SEPPIA_TEST_CHECK(!empty_plan.use_spec);
    SEPPIA_TEST_EQ(empty_plan.total_rows, 4);
    SEPPIA_TEST_EQ(empty_plan.verify_bucket_rows, 0);

    const std::array<float, 1> one_prob = {0.95f};
    std::array<SlotDraftCandidate, 6> partial_slots = {
        SlotDraftCandidate{0, 1, 1, false, true, one_prob.data()},
        SlotDraftCandidate{1, 0, 0, false, false, nullptr},
        SlotDraftCandidate{2, 0, 0, false, false, nullptr},
        SlotDraftCandidate{3, 0, 0, false, false, nullptr},
        SlotDraftCandidate{4, 0, 0, false, false, nullptr},
        SlotDraftCandidate{5, 0, 0, false, false, nullptr},
    };
    const BatchWindowPlan partial_plan = plan_batch_window(partial_slots, 32, false);
    SEPPIA_TEST_CHECK(partial_plan.use_spec);
    SEPPIA_TEST_EQ(partial_plan.total_rows, 7);
    SEPPIA_TEST_EQ(partial_plan.verify_bucket_rows, 8);
}

void test_suffix_slot_pool_64_slots_isolation() {
    SuffixSlotPool pool(k_suffix_placeholder_sentinel);
    const int allocated = pool.init(64, nullptr);
    SEPPIA_TEST_EQ(allocated, 64);
    SEPPIA_TEST_EQ(pool.slot_count(), 64);

    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        const int32_t base = 1000 + slot_idx * 100;
        const std::vector<int32_t> pattern = {
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6,
            base + 7, base + 8, base + 1, base + 2, base + 3, base + 4,
        };
        pool.observe_slot(slot_idx, 0, pattern);
    }

    std::vector<ProposeSlot> reqs(64);
    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        reqs[static_cast<std::size_t>(slot_idx)] = ProposeSlot{
            .slot_id = slot_idx,
            .anchor_token_id = 1000 + slot_idx * 100 + 4,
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

    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        const int32_t base = 1000 + slot_idx * 100;
        SEPPIA_TEST_EQ(out_counts[static_cast<std::size_t>(slot_idx)], 3);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 0)], base + 5);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 1)], base + 6);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 2)], base + 7);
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

void test_slot_bucket_clamps_to_non_power_of_two_max_slots() {
    SEPPIA_TEST_EQ(models::pick_slot_bucket(1, 6), 1);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(2, 6), 2);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(3, 6), 4);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(4, 6), 4);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(5, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(6, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(8, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(6), 8);

    constexpr std::array<float, 6> k_probs = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f};
    std::array<draft::SlotDraftCandidate, 6> six_slots{};
    for (int idx = 0; idx < 6; ++idx) {
        six_slots[static_cast<std::size_t>(idx)] =
            SlotDraftCandidate{idx, 5, 5, true, false, k_probs.data()};
    }
    const draft::BatchWindowPlan plan =
        draft::plan_batch_window(six_slots, 32, false, 0.15f, 6);
    SEPPIA_TEST_CHECK(plan.use_spec);
    SEPPIA_TEST_CHECK(plan.verify_bucket_rows >= 6 && plan.verify_bucket_rows <= 32);
    SEPPIA_TEST_EQ(plan.total_rows, 32);

    const draft::BatchWindowPlan tight_plan =
        draft::plan_batch_window(std::span<const draft::SlotDraftCandidate>(six_slots.data(), 5),
                                 6, false, 0.15f, 6);
    SEPPIA_TEST_CHECK(tight_plan.use_spec);
    SEPPIA_TEST_EQ(tight_plan.total_rows, 6);
    SEPPIA_TEST_EQ(tight_plan.verify_bucket_rows, 6);
}

void test_draft_policy_evict_cascade_and_online_knapsack() {
    draft::DraftCostModel policy(false);
    SEPPIA_TEST_CHECK(policy.is_configured());

    for (int i = 0; i < 8; ++i) {
        policy.observe_cost(5, 6.0);
        policy.observe_cost(8, 7.6);
        policy.observe_cost(16, 10.0);
        policy.observe_cost(20, 11.2);
        policy.observe_cost(24, 12.2);
        policy.observe_cost(32, 14.0);
        policy.observe_cost(48, 17.5);
    }
    SEPPIA_TEST_CHECK(policy.cost_ms(5) < policy.cost_ms(8));
    SEPPIA_TEST_CHECK(policy.cost_ms(8) < policy.cost_ms(16));

    SEPPIA_TEST_EQ(policy.choose_solo_tree_rows(2.50f, 2.75f), 5);
    SEPPIA_TEST_EQ(policy.choose_solo_tree_rows(2.50f, 4.20f), 8);

    SEPPIA_TEST_CHECK(!policy.should_try_solo_cascade(0.20f, 4.0f));
    SEPPIA_TEST_CHECK(policy.should_try_solo_cascade(0.55f, 5.2f));
    SEPPIA_TEST_CHECK(policy.should_try_solo_cascade(0.80f, 5.5f, /*deterministic=*/true));
    SEPPIA_TEST_CHECK(!policy.should_try_solo_cascade(0.20f, 5.5f, /*deterministic=*/true));
    SEPPIA_TEST_CHECK(!policy.should_commit_solo_cascade(5.2f, 5.5f, 16));
    SEPPIA_TEST_CHECK(policy.should_commit_solo_cascade(5.2f, 8.2f, 16));

    const std::array<float, 8> hi_probs = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const std::array<float, 8> lo_probs = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f};
    const std::array<draft::SlotDraftCandidate, 4> mixed = {{
        {0, 6, 6, true, false, hi_probs.data()},
        {1, 6, 6, true, false, hi_probs.data()},
        {2, 6, 6, true, false, lo_probs.data()},
        {3, 6, 6, true, false, lo_probs.data()},
    }};
    const draft::BatchWindowPlan online_plan =
        draft::plan_batch_window(mixed, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(online_plan.use_spec);
    SEPPIA_TEST_CHECK(online_plan.chosen_drafts[0] > online_plan.chosen_drafts[2]);
    SEPPIA_TEST_CHECK(online_plan.chosen_drafts[1] > online_plan.chosen_drafts[3]);
    SEPPIA_TEST_CHECK(online_plan.total_rows <= online_plan.verify_bucket_rows);
    SEPPIA_TEST_CHECK(online_plan.verify_bucket_rows >= 20);
    SEPPIA_TEST_CHECK(online_plan.verify_bucket_rows <= 48);

    const std::array<float, 6> mid_probs = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    const std::array<draft::SlotDraftCandidate, 4> c4_mid = {{
        {0, 6, 6, true, false, mid_probs.data()},
        {1, 6, 6, true, false, mid_probs.data()},
        {2, 6, 6, true, false, mid_probs.data()},
        {3, 6, 6, true, false, mid_probs.data()},
    }};
    const draft::BatchWindowPlan c4_plan =
        draft::plan_batch_window(c4_mid, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c4_plan.use_spec);
    SEPPIA_TEST_CHECK(c4_plan.verify_bucket_rows >= 20);

    const std::array<float, 6> tiny_probs = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
    const std::array<draft::SlotDraftCandidate, 4> c4_tiny = {{
        {0, 6, 6, true, false, tiny_probs.data()},
        {1, 6, 6, true, false, tiny_probs.data()},
        {2, 6, 6, true, false, tiny_probs.data()},
        {3, 6, 6, true, false, tiny_probs.data()},
    }};
    const draft::BatchWindowPlan c4_tiny_plan =
        draft::plan_batch_window(c4_tiny, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c4_tiny_plan.verify_bucket_rows < 20);

    std::array<draft::SlotDraftCandidate, 8> c8_hi{};
    for (int i = 0; i < 8; ++i) {
        c8_hi[static_cast<std::size_t>(i)] = {i, 5, 5, true, false, hi_probs.data()};
    }
    const draft::BatchWindowPlan c8_plan =
        draft::plan_batch_window(c8_hi, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c8_plan.use_spec);
    SEPPIA_TEST_CHECK(c8_plan.verify_bucket_rows >= 32);
    SEPPIA_TEST_CHECK(c8_plan.verify_bucket_rows <= 48);
}

void test_draft_policy_batch_tree_nodes() {
    SEPPIA_TEST_EQ(batch_tree_nodes(4, 32, 7, false), 8);
    SEPPIA_TEST_EQ(batch_tree_nodes(4, 32, 7, true), 5);
    SEPPIA_TEST_EQ(batch_tree_nodes(5, 32, 7, false), 6);
    SEPPIA_TEST_EQ(batch_tree_nodes(8, 32, 7, false), 4);
    SEPPIA_TEST_EQ(batch_tree_nodes(9, 32, 7, false), 0);
    SEPPIA_TEST_EQ(batch_tree_nodes(9, 48, 7, false), 5);
    SEPPIA_TEST_EQ(batch_tree_nodes(8, 64, 15, false), 8);
    SEPPIA_TEST_EQ(batch_tree_nodes(16, 64, 15, false), 4);
    SEPPIA_TEST_EQ(batch_tree_nodes(32, 128, 15, false), 4);

    const auto canon_c2 = draft::canonical_batch_tree_widths(2, 32, 8);
    SEPPIA_TEST_EQ(canon_c2.count, 3);
    SEPPIA_TEST_EQ(canon_c2.widths[0], 4);
    SEPPIA_TEST_EQ(canon_c2.widths[1], 6);
    SEPPIA_TEST_EQ(canon_c2.widths[2], 8);
    SEPPIA_TEST_EQ(canon_c2.floor_width(5), 4);
    SEPPIA_TEST_EQ(canon_c2.floor_width(7), 6);
    SEPPIA_TEST_EQ(canon_c2.floor_width(8), 8);
    SEPPIA_TEST_EQ(canon_c2.floor_width(3), 0);

    const auto canon_c4 = draft::canonical_batch_tree_widths(4, 32, 8);
    SEPPIA_TEST_EQ(canon_c4.count, 4);
    SEPPIA_TEST_EQ(canon_c4.widths[0], 4);
    SEPPIA_TEST_EQ(canon_c4.widths[1], 5);
    SEPPIA_TEST_EQ(canon_c4.widths[2], 6);
    SEPPIA_TEST_EQ(canon_c4.widths[3], 8);

    draft::DraftCostModel cold(false);
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(2, 5), 4);
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(2, 5, true), 4);
    for (int cap = 4; cap <= 8; ++cap) {
        const int w = cold.choose_batch_tree_nodes(2, cap);
        SEPPIA_TEST_CHECK(w == 4 || w == 6 || w == 8);
        SEPPIA_TEST_CHECK(w <= cap);
    }
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(8, 4), 4);
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(8, 4, true), 4);
    SEPPIA_TEST_CHECK(cold.choose_batch_tree_nodes(5, 8, true) >= 4);
    SEPPIA_TEST_CHECK(cold.choose_batch_tree_nodes(8, 8, true) > 4);
    SEPPIA_TEST_CHECK(cold.choose_batch_tree_nodes(4, 8, true) >= 4);

    std::array<int, 8> probed{};
    for (int i = 0; i < 8; ++i) {
        const int k = cold.choose_batch_tree_nodes(4, 8);
        probed[static_cast<std::size_t>(i)] = k;
        cold.observe_cost(4 * k, 12.0 + 0.1 * static_cast<double>(k));
        cold.observe_batch_tree_accept(k, k == 4 ? 1.50 : (k == 5 ? 1.78 : (k == 6 ? 1.98 : 2.15)));
    }
    SEPPIA_TEST_EQ(probed[0], 4);
    SEPPIA_TEST_EQ(probed[1], 5);
    SEPPIA_TEST_EQ(probed[2], 6);
    SEPPIA_TEST_EQ(probed[3], 8);
    SEPPIA_TEST_EQ(probed[4], 4);
    SEPPIA_TEST_EQ(probed[5], 5);
    SEPPIA_TEST_EQ(probed[6], 6);
    SEPPIA_TEST_EQ(probed[7], 8);

    draft::DraftCostModel steep(false);
    for (int i = 0; i < 6; ++i) {
        steep.observe_cost(16, 12.0);
        steep.observe_cost(20, 15.5);
        steep.observe_cost(24, 18.0);
        steep.observe_cost(32, 24.0);
        steep.observe_batch_tree_accept(4, 1.50);
        steep.observe_batch_tree_accept(5, 1.65);
        steep.observe_batch_tree_accept(6, 1.78);
        steep.observe_batch_tree_accept(8, 1.85);
    }
    SEPPIA_TEST_EQ(steep.choose_batch_tree_nodes(4, 8), 4);
    SEPPIA_TEST_EQ(steep.choose_batch_tree_nodes(8, 4), 4);

    draft::DraftCostModel flat(false);
    for (int i = 0; i < 6; ++i) {
        flat.observe_cost(16, 12.0);
        flat.observe_cost(20, 12.3);
        flat.observe_cost(24, 12.6);
        flat.observe_cost(32, 18.0);
        flat.observe_batch_tree_accept(4, 1.50);
        flat.observe_batch_tree_accept(5, 1.85);
        flat.observe_batch_tree_accept(6, 2.25);
        flat.observe_batch_tree_accept(8, 2.30);
    }
    SEPPIA_TEST_EQ(flat.choose_batch_tree_nodes(4, 8), 6);
    SEPPIA_TEST_EQ(flat.choose_batch_tree_nodes(8, 4), 4);
    SEPPIA_TEST_CHECK(flat.choose_batch_tree_nodes(4, 8, true) >= 4);
}

void test_draft_policy_live_breakeven_and_mt() {
    draft::DraftCostModel p(false);
    for (int i = 0; i < 4; ++i) p.observe_batch_plain_round(4, 10.0);
    SEPPIA_TEST_CHECK(!p.is_batch_spec_paused());

    p.observe_batch_spec_round(4, 4, 0.0);
    p.observe_batch_spec_round(4, 4, -5.0);
    p.observe_batch_spec_round(4, 4, std::numeric_limits<double>::quiet_NaN());
    SEPPIA_TEST_EQ(p.batch_low_breakeven_streak(), 0);
    SEPPIA_TEST_CHECK(!p.is_batch_spec_paused());

    for (int i = 0; i < 3; ++i) {
        p.observe_batch_spec_round(4, 5, 13.0);
        SEPPIA_TEST_CHECK(!p.is_batch_spec_paused());
    }
    SEPPIA_TEST_EQ(p.batch_low_breakeven_streak(), 3);
    p.observe_batch_spec_round(4, 10, 12.0);
    SEPPIA_TEST_EQ(p.batch_low_breakeven_streak(), 0);

    for (int i = 0; i < draft::DraftCostModel::k_batch_breakeven_streak; ++i) {
        p.observe_batch_spec_round(4, 5, 13.0);
    }
    SEPPIA_TEST_CHECK(p.is_batch_spec_paused());
    SEPPIA_TEST_EQ(p.batch_plain_cooldown_rounds(), draft::DraftCostModel::k_batch_breakeven_cooldown);
    SEPPIA_TEST_EQ(p.choose_batch_tree_nodes(4, 6), 0);

    for (int i = 0; i < draft::DraftCostModel::k_batch_breakeven_cooldown - 1; ++i) {
        p.observe_batch_plain_round(4, 10.0);
        SEPPIA_TEST_CHECK(p.is_batch_spec_paused());
    }
    p.observe_batch_plain_round(4, 10.0);
    SEPPIA_TEST_CHECK(!p.is_batch_spec_paused());
    SEPPIA_TEST_CHECK(p.choose_batch_tree_nodes(4, 6) >= 4);

    constexpr int k_threads = 8;
    std::barrier sync_point(k_threads);
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
            sync_point.arrive_and_wait();
            try {
                draft::DraftCostModel local = p;
                for (int r = 0; r < 64; ++r) {
                    local.observe_batch_plain_round(4, 10.0 + 0.01 * t);
                    local.observe_batch_spec_round(4, 9, 12.0);
                    SEPPIA_TEST_CHECK(!local.is_batch_spec_paused());
                    SEPPIA_TEST_CHECK(local.choose_batch_tree_nodes(4, 6, true) >= 4);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (err) std::rethrow_exception(err);
}

void test_mle_depth_controller_and_mt() {
    draft::MleDepthEstimator ctrl{};
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 1, 1024, false), 2);
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 2, 1024, false), 1);
    SEPPIA_TEST_CHECK(ctrl.choose_depth(3, 1, 262144, false) > 0);
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 1, 262144, true), 3);

    for (int i = 0; i < 12; ++i) ctrl.observe(2, 2);
    SEPPIA_TEST_CHECK(ctrl.p_hat() > 0.90);
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 1, 1024, false), 3);
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 4, 1024, false), 3);

    ctrl.reset();
    for (int i = 0; i < 20; ++i) ctrl.observe(2, (i & 1) == 0 ? 0 : 2);
    SEPPIA_TEST_CHECK(ctrl.p_hat() > 0.50 && ctrl.p_hat() < 0.72);
    SEPPIA_TEST_EQ(ctrl.choose_depth(3, 1, 1024, false), 2);

    ctrl.reset();
    for (int i = 0; i < 20; ++i) ctrl.observe(3, 0);
    SEPPIA_TEST_CHECK(ctrl.p_hat() < 0.10);
    int probe_hits = 0;
    for (int r = 0; r < 16; ++r) {
        const int kd = ctrl.choose_depth(3, 1, 1024, false);
        if (kd == 1) ++probe_hits;
        else SEPPIA_TEST_EQ(kd, 0);
    }
    SEPPIA_TEST_EQ(probe_hits, 2);

    constexpr int k_threads = 8;
    std::barrier sync_point(k_threads);
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
            sync_point.arrive_and_wait();
            try {
                draft::MleDepthEstimator local{};
                for (int r = 0; r < 64; ++r) {
                    local.observe(3, (t + r) % 4);
                    const int kd = local.choose_depth(3, 1, 4096, false);
                    SEPPIA_TEST_CHECK(kd >= 0 && kd <= 3);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (err) std::rethrow_exception(err);
}

void test_spec_policy_warm_hysteresis_and_reset() {
    draft::SpecGate policy{};
    SEPPIA_TEST_EQ(policy.config().min_warm_rounds, draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_CHECK(!policy.has_confidence_early_stop());

    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(4, 0, 0.0);
        SEPPIA_TEST_EQ(policy.spec_rounds(), round);
        SEPPIA_TEST_CHECK(policy.should_speculate());
        SEPPIA_TEST_CHECK(!policy.is_paused());
    }

    policy.observe_spec_round(4, 0, 0.0);
    SEPPIA_TEST_EQ(policy.spec_rounds(), draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(policy.is_paused());
    SEPPIA_TEST_CHECK(!policy.should_speculate());
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6), 0);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6, true), 0);

    policy.reset_request();
    SEPPIA_TEST_EQ(policy.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_EQ(policy.spec_rounds(), 0);
    SEPPIA_TEST_EQ(policy.low_accept_streak(), 0);
    SEPPIA_TEST_NEAR(policy.plain_tok_s(), 0.0, 1e-9);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6), 6);

    for (int round = 0; round < 5; ++round) {
        policy.observe_spec_round(4, 0, 0.0);
    }
    for (int round = 0; round < 4; ++round) {
        policy.observe_spec_round(4, 3, 0.0);
    }
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_EQ(policy.low_accept_streak(), 0);

    policy.renew_lone_request(300.0);
    SEPPIA_TEST_NEAR(policy.plain_tok_s(), 300.0, 1e-6);
    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(4, 0, 20.0);
        SEPPIA_TEST_CHECK(policy.should_speculate());
        SEPPIA_TEST_CHECK(!policy.is_paused());
    }
    policy.observe_spec_round(4, 0, 20.0);
    SEPPIA_TEST_CHECK(policy.is_paused());
}

void test_spec_policy_plain_probe_and_confirming() {
    auto warm_borderline_spec = [](draft::SpecGate& policy) {
        for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
            const int accepted = (round % 2 == 0) ? 1 : 0;
            const double round_ms = accepted == 1 ? 20.0 : 10.0;
            policy.observe_spec_round(4, accepted, round_ms);
        }
    };

    draft::SpecGate noisy_probe{};
    warm_borderline_spec(noisy_probe);
    SEPPIA_TEST_CHECK(noisy_probe.is_probing_plain());
    SEPPIA_TEST_CHECK(!noisy_probe.should_speculate());

    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        noisy_probe.observe_plain_round(1, 1000.0 / 110.0);
    }
    SEPPIA_TEST_CHECK(noisy_probe.is_confirming());
    SEPPIA_TEST_CHECK(noisy_probe.should_speculate());

    for (int i = 0; i < draft::k_spec_default_confirm_rounds; ++i) {
        noisy_probe.observe_spec_round(4, 1, 2000.0 / 115.0);
    }
    SEPPIA_TEST_EQ(noisy_probe.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(noisy_probe.should_speculate());
    SEPPIA_TEST_CHECK(!noisy_probe.is_paused());

    draft::SpecGate confirmed_pause{};
    warm_borderline_spec(confirmed_pause);
    SEPPIA_TEST_CHECK(confirmed_pause.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        confirmed_pause.observe_plain_round(1, 1000.0 / 110.0);
    }
    SEPPIA_TEST_CHECK(confirmed_pause.is_confirming());
    for (int i = 0; i < draft::k_spec_default_confirm_rounds; ++i) {
        confirmed_pause.observe_spec_round(4, 1, 2000.0 / 98.0);
    }
    SEPPIA_TEST_CHECK(confirmed_pause.is_paused());
    SEPPIA_TEST_CHECK(!confirmed_pause.should_speculate());

    draft::SpecGate decisive_pause{};
    warm_borderline_spec(decisive_pause);
    SEPPIA_TEST_CHECK(decisive_pause.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        decisive_pause.observe_plain_round(1, 1000.0 / 135.0);
    }
    SEPPIA_TEST_CHECK(decisive_pause.is_paused());

    draft::SpecGate spec_wins{};
    warm_borderline_spec(spec_wins);
    SEPPIA_TEST_CHECK(spec_wins.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        spec_wins.observe_plain_round(1, 1000.0 / 85.0);
    }
    SEPPIA_TEST_EQ(spec_wins.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(spec_wins.should_speculate());

    draft::SpecGateConfig retry_cfg{};
    retry_cfg.paused_retry_rounds = 6;
    draft::SpecGate retry_policy(retry_cfg);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        retry_policy.observe_spec_round(4, 0, 15.0);
    }
    SEPPIA_TEST_CHECK(retry_policy.is_paused());
    for (int i = 0; i < 5; ++i) {
        retry_policy.observe_plain_round(1, 10.0);
        SEPPIA_TEST_CHECK(retry_policy.is_paused());
    }
    retry_policy.observe_plain_round(1, 10.0);
    SEPPIA_TEST_EQ(retry_policy.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(retry_policy.should_speculate());
    SEPPIA_TEST_EQ(retry_policy.spec_rounds(), 0);
    SEPPIA_TEST_CHECK(retry_policy.plain_tok_s() > 90.0);

    draft::BatchSpecGate pro6000_gate{};
    draft::SpecGate& run1 = pro6000_gate.lone(0, 1);
    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        run1.observe_spec_round(3, (round % 4 == 0) ? 2 : 1, 18.66);
        SEPPIA_TEST_CHECK(run1.should_speculate());
        SEPPIA_TEST_CHECK(!run1.is_paused());
    }
    run1.observe_spec_round(3, 1, 18.66);
    SEPPIA_TEST_CHECK(run1.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        run1.observe_plain_round(1, 5.31);
    }
    SEPPIA_TEST_CHECK(run1.is_paused());
    SEPPIA_TEST_CHECK(!run1.should_speculate());

    pro6000_gate.release_slot(0);
    SEPPIA_TEST_CHECK(pro6000_gate.lone_plain_anchor_tok_s() > 180.0);

    draft::SpecGate& run2_code = pro6000_gate.lone(0, 2);
    SEPPIA_TEST_EQ(run2_code.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_EQ(run2_code.spec_rounds(), 0);
    for (int round = 0; round < 12; ++round) {
        run2_code.observe_spec_round(3, 3, 18.66);
    }
    SEPPIA_TEST_EQ(run2_code.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(run2_code.should_speculate());
}

void test_batch_spec_gate_lone_renewal_and_isolation() {
    draft::BatchSpecGate gate{};

    draft::SpecGate& req1 = gate.lone(0, 101);
    req1.observe_plain_round(1, 1000.0 / 120.0);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        req1.observe_spec_round(4, 0, 12.0);
    }
    SEPPIA_TEST_CHECK(req1.is_paused());
    SEPPIA_TEST_CHECK(!req1.should_speculate());

    draft::SpecGate& req1_same = gate.lone(0, 101);
    SEPPIA_TEST_CHECK(req1_same.is_paused());

    gate.release_slot(0);
    SEPPIA_TEST_NEAR(gate.lone_plain_anchor_tok_s(), 120.0, 1e-6);

    draft::SpecGate& req2 = gate.lone(0, 102);
    SEPPIA_TEST_EQ(gate.lone_request_id(), uint64_t{102});
    SEPPIA_TEST_EQ(req2.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(req2.should_speculate());
    SEPPIA_TEST_EQ(req2.spec_rounds(), 0);
    SEPPIA_TEST_NEAR(req2.plain_tok_s(), 120.0, 1e-6);

    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        req2.observe_spec_round(4, 3, 20.0);
    }
    SEPPIA_TEST_EQ(req2.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(req2.should_speculate());

    draft::SpecGate& slot_a = gate.slot(0, 201);
    draft::SpecGate& slot_b = gate.slot(1, 202);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        slot_a.observe_spec_round(4, 0, 15.0);
        slot_b.observe_spec_round(4, 3, 15.0);
    }
    SEPPIA_TEST_CHECK(gate.slot_policy(0).is_paused());
    SEPPIA_TEST_CHECK(gate.slot_policy(1).is_probing_plain());
    SEPPIA_TEST_CHECK(!gate.slot_policy(1).is_paused());

    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        slot_b.observe_plain_round(1, 1000.0 / 50.0);
    }
    SEPPIA_TEST_EQ(gate.slot_policy(1).mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(gate.slot_policy(1).should_speculate());
    SEPPIA_TEST_CHECK(!gate.slot_policy(1).is_paused());
    gate.release_slot(1);
    SEPPIA_TEST_NEAR(gate.lone_plain_anchor_tok_s(), 120.0, 1e-6);

    draft::SpecGate& slot_c = gate.slot(0, 203);
    SEPPIA_TEST_EQ(slot_c.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(slot_c.should_speculate());
    SEPPIA_TEST_EQ(slot_c.spec_rounds(), 0);
}

void test_spec_policy_adaptive_depth_spill_and_confidence() {
    draft::SpecGate policy{};
    SEPPIA_TEST_CHECK(!policy.config().adaptive_depth_enabled);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    policy.observe_spill_miss_rate(0.02f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);
    policy.observe_spill_miss_rate(0.25f);
    const int mid_depth = policy.choose_draft_depth(7);
    SEPPIA_TEST_CHECK(mid_depth >= 1 && mid_depth < 7);
    policy.observe_spill_miss_rate(0.50f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 1);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7, /*max_tokens_explicit=*/true), 7);
    policy.observe_spill_miss_rate(std::numeric_limits<float>::quiet_NaN());
    SEPPIA_TEST_NEAR(policy.spill_miss_rate(), 0.0f, 1e-6f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(7, round == 7 ? 1 : 0, 0.0);
    }
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    draft::SpecGateConfig adaptive_cfg{};
    adaptive_cfg.adaptive_depth_enabled = true;
    draft::SpecGate adaptive_policy(adaptive_cfg);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        adaptive_policy.observe_spec_round(7, round == 7 ? 1 : 0, 0.0);
    }
    SEPPIA_TEST_CHECK(adaptive_policy.should_speculate());
    const int shrunk = adaptive_policy.choose_draft_depth(7);
    SEPPIA_TEST_CHECK(shrunk >= 1 && shrunk <= 3);

    for (int round = 0; round < 32; ++round) {
        const int cur_depth = adaptive_policy.choose_draft_depth(7);
        adaptive_policy.observe_spec_round(cur_depth, cur_depth, 0.0);
    }
    SEPPIA_TEST_EQ(adaptive_policy.choose_draft_depth(7), 7);

    const std::array<float, 5> probs = {0.90f, 0.70f, 0.20f, 0.95f, 0.95f};
    SEPPIA_TEST_CHECK(!policy.has_confidence_early_stop());
    SEPPIA_TEST_CHECK(!policy.should_early_stop(0.01f, 0.001f));
    SEPPIA_TEST_EQ(policy.trim_draft_by_confidence(probs, 5), 5);

    draft::SpecGateConfig step_cut_cfg{};
    step_cut_cfg.min_confidence = 0.25f;
    draft::SpecGate step_cut(step_cut_cfg);
    SEPPIA_TEST_CHECK(step_cut.has_confidence_early_stop());
    SEPPIA_TEST_CHECK(!step_cut.should_early_stop(0.25f, 0.25f));
    SEPPIA_TEST_CHECK(step_cut.should_early_stop(0.24f, 0.24f));
    SEPPIA_TEST_CHECK(step_cut.should_early_stop(std::numeric_limits<float>::quiet_NaN(), 0.9f));
    SEPPIA_TEST_EQ(step_cut.trim_draft_by_confidence(probs, 5), 2);
    const std::array<float, 3> low_first = {0.10f, 0.99f, 0.99f};
    SEPPIA_TEST_EQ(step_cut.trim_draft_by_confidence(low_first, 3), 0);

    draft::SpecGateConfig cum_cut_cfg{};
    cum_cut_cfg.min_cum_confidence = 0.50f;
    draft::SpecGate cum_cut(cum_cut_cfg);
    const std::array<float, 4> decay_probs = {0.80f, 0.70f, 0.70f, 0.90f};
    SEPPIA_TEST_EQ(cum_cut.trim_draft_by_confidence(decay_probs, 4), 2);

    draft::SpecGateConfig bad_cfg{};
    bad_cfg.min_warm_rounds = -5;
    bad_cfg.plain_lead_margin = 0.5;
    bad_cfg.plain_far_margin = 0.2;
    bad_cfg.min_confidence = std::numeric_limits<float>::quiet_NaN();
    draft::SpecGate sanitized(bad_cfg);
    SEPPIA_TEST_EQ(sanitized.config().min_warm_rounds, 1);
    SEPPIA_TEST_CHECK(sanitized.config().plain_lead_margin >= 1.0);
    SEPPIA_TEST_CHECK(sanitized.config().plain_far_margin >= sanitized.config().plain_lead_margin);
    SEPPIA_TEST_CHECK(!sanitized.has_confidence_early_stop());
}

void test_draft_policy_spill_miss_rate_guard() {
    draft::DraftCostModel p(true);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);
    const double base_ratio = p.cost_ms(8) / p.cost_ms(1);

    p.observe_spill_miss_rate(0.25f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.25f);
    const double mid_ratio = p.cost_ms(8) / p.cost_ms(1);
    SEPPIA_TEST_CHECK(mid_ratio > base_ratio);

    p.observe_spill_miss_rate(0.75f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.75f);
    const double hi_ratio = p.cost_ms(8) / p.cost_ms(1);
    SEPPIA_TEST_CHECK(hi_ratio > mid_ratio);

    p.observe_spill_miss_rate(2.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 1.0f);

    p.observe_spill_miss_rate(-0.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(std::numeric_limits<float>::quiet_NaN());
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(std::numeric_limits<float>::infinity());
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(0.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.5f);
    p.reset();
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);
    SEPPIA_TEST_CHECK(std::abs((p.cost_ms(8) / p.cost_ms(1)) - base_ratio) < 1e-9);
}

void test_draft_policy_chain_calibration_and_sunk_cost() {
    draft::DraftCostModel p(false);
    const double init_d0 = p.chain_chance_rate(0, 0.85f);
    const double init_d1 = p.chain_chance_rate(1, 0.85f);
    const double init_best = p.best_chained_rate();
    SEPPIA_TEST_NEAR(init_d0, static_cast<double>(0.85f), 1e-12);
    SEPPIA_TEST_NEAR(init_d1, static_cast<double>(0.85f), 1e-12);
    SEPPIA_TEST_CHECK(init_best > 0.95 && init_best <= 1.0);

    const std::array<float, 3> probs_sep{0.85f, 0.85f, 0.85f};
    for (int i = 0; i < 40; ++i) {
        p.observe_chain(probs_sep, 1, 0.5);
    }
    SEPPIA_TEST_CHECK(p.chain_chance_rate(0, 0.85f) > 0.92);
    SEPPIA_TEST_CHECK(p.chain_chance_rate(1, 0.85f) < 0.25);
    SEPPIA_TEST_CHECK(p.best_chained_rate() < 0.30);

    p.reset();
    SEPPIA_TEST_NEAR(p.chain_chance_rate(0, 0.85f), init_d0, 1e-9);
    SEPPIA_TEST_NEAR(p.chain_chance_rate(1, 0.85f), init_d1, 1e-9);
    SEPPIA_TEST_NEAR(p.best_chained_rate(), init_best, 1e-9);

    draft::DraftCostModel sunk(false);
    for (int rep = 0; rep < 3; ++rep) {
        for (int r = 1; r <= 7; ++r) {
            sunk.observe_cost(r, 10.0 + 0.5 * static_cast<double>(r - 1));
        }
    }
    const std::array<float, 2> hi_probs{0.95f, 0.95f};
    for (int i = 0; i < 20; ++i) {
        sunk.observe_chain(hi_probs, 2, 1.5);
    }
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, 2.6, 0.45, 0.0, false));
    SEPPIA_TEST_CHECK(sunk.should_continue_chain(2, 6, 3, 4, 2.6, 0.45, 20.0, false));

    draft::DraftCostModel probe(false);
    for (int rep = 0; rep < 3; ++rep) {
        probe.observe_cost(1, 10.0);
        probe.observe_cost(2, 10.5);
        probe.observe_cost(3, 11.0);
    }
    SEPPIA_TEST_CHECK(probe.is_unmeasured(4));
    SEPPIA_TEST_CHECK(probe.should_continue_chain(2, 6, 3, 4, 4.0, 0.50, 0.0, false));

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    const double inf_d = std::numeric_limits<double>::infinity();
    const std::array<float, 5> bad_probs{nan_f, inf_f, -inf_f, -1.0f, 2.5f};
    sunk.observe_chain({}, 5, 1.0);
    sunk.observe_chain(bad_probs, 99, -3.0);
    sunk.observe_chain(hi_probs, -5, nan_d);
    sunk.observe_chain(hi_probs, 1, inf_d);
    SEPPIA_TEST_CHECK(std::isfinite(sunk.chain_chance_rate(0, nan_f)));
    SEPPIA_TEST_CHECK(std::isfinite(sunk.chain_chance_rate(1, -inf_f)));
    SEPPIA_TEST_CHECK(std::isfinite(sunk.chain_chance_rate(1, 2.0f)));
    SEPPIA_TEST_CHECK(sunk.best_chained_rate() >= 0.0 && sunk.best_chained_rate() <= 1.0);

    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(0, 6, 1, 2, 2.0, 0.9, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(6, 6, 7, 8, 5.0, 0.9, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, nan_d, 0.9, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, 0.0, 0.9, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, -1.0, 0.9, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, 2.0, nan_d, 0.0, false));
    SEPPIA_TEST_CHECK(!sunk.should_continue_chain(2, 6, 3, 4, 2.0, 0.04, 0.0, false));

    sunk.reset();
    SEPPIA_TEST_CHECK(sunk.is_unmeasured(4));
    SEPPIA_TEST_NEAR(sunk.best_chained_rate(), init_best, 1e-9);
    SEPPIA_TEST_NEAR(sunk.chain_chance_rate(0, 0.95f), static_cast<double>(0.95f), 1e-12);
}

void test_draft_policy_chain_deterministic_timing_invariance() {
    draft::DraftCostModel a(false);
    draft::DraftCostModel b(false);
    const std::array<float, 3> p1{0.92f, 0.88f, 0.75f};
    const std::array<float, 2> p2{0.60f, 0.40f};
    for (int i = 0; i < 12; ++i) {
        a.observe_cost(1 + (i % 7), 0.5 + 0.01 * i);
        b.observe_cost(1 + (i % 7), 500.0 * static_cast<double>(1 + (i % 7)));
        a.observe_chain(p1, (i % 3 == 0) ? 1 : 3, 0.05);
        b.observe_chain(p1, (i % 3 == 0) ? 1 : 3, 999.0);
        a.observe_chain(p2, 1, 0.02);
        b.observe_chain(p2, 1, 777.0);
    }

    for (int depth = 1; depth <= 5; ++depth) {
        for (double exp_tok : {1.1, 1.5, 2.2, 3.0, 4.5}) {
            for (double run_p : {0.04, 0.10, 0.25, 0.45, 0.70, 0.95}) {
                const bool da = a.should_continue_chain(depth, 6, depth + 1, depth + 2, exp_tok,
                                                        run_p, 0.0, true);
                const bool db = b.should_continue_chain(depth, 6, depth + 1, depth + 2, exp_tok,
                                                        run_p, 12345.0, true);
                SEPPIA_TEST_EQ(da, db);
            }
        }
    }

    draft::DraftCostModel fresh(false);
    SEPPIA_TEST_CHECK(fresh.is_unmeasured(4));
    SEPPIA_TEST_CHECK(!fresh.should_continue_chain(2, 6, 3, 4, 8.0, 0.50, 0.0, true));
}

void test_v24_a6_dflash2_helpers_and_wide_suffix() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    SEPPIA_TEST_CHECK(
        dflash2::should_use_host_codebooks(true, 96 * k_gib, 1 * k_gib, 256 * k_mib, 512 * k_mib));
    SEPPIA_TEST_CHECK(
        !dflash2::should_use_host_codebooks(false, 1 * k_gib, 1 * k_gib, 256 * k_mib, 512 * k_mib));
    SEPPIA_TEST_CHECK(!dflash2::should_use_host_codebooks(std::nullopt, 24 * k_gib, 1 * k_gib,
                                                          512 * k_mib, 512 * k_mib));
    SEPPIA_TEST_CHECK(dflash2::should_use_host_codebooks(std::nullopt, 1 * k_gib, 1 * k_gib,
                                                         512 * k_mib, 512 * k_mib));

    draft::SuffixIndex idx;
    std::vector<int32_t> pattern;
    pattern.reserve(256);
    for (int i = 0; i < 180; ++i) pattern.push_back(100 + i);
    for (int i = 0; i < 16; ++i) pattern.push_back(100 + i);
    idx.append(0, pattern);

    for (int wide_max : {15, 31, 63, 127}) {
        std::vector<int32_t> out(static_cast<std::size_t>(wide_max), -1);
        const dflash2::TreeSuffixPlan tp =
            dflash2::plan_tree_suffix(idx, wide_max, wide_max, out, 0, 10000);
        SEPPIA_TEST_CHECK(tp.wide_tokens >= 12 && tp.wide_tokens <= wide_max);
        for (int i = 0; i < tp.wide_tokens; ++i) {
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], 116 + i);
        }
    }

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    const float sub_f = std::numeric_limits<float>::denorm_min();
    const std::array<float, 6> wild_probs = {nan_f, inf_f, -inf_f, sub_f, -1.0f, 99.0f};
    const std::array<draft::SlotDraftCandidate, 3> wild_slots = {{
        {0, 6, 6, true, false, wild_probs.data()},
        {1, 6, 6, true, false, nullptr},
        {2, -3, 6, true, false, wild_probs.data()},
    }};
    const draft::BatchWindowPlan wp = draft::plan_batch_window(wild_slots, 32, false);
    SEPPIA_TEST_CHECK(wp.total_rows >= 0 && wp.total_rows <= 32);
    SEPPIA_TEST_CHECK(wp.verify_bucket_rows >= 0 && wp.verify_bucket_rows <= 32);
}

void test_v24_a6_invariants_audit() {
    struct Regime {
        const char* name;
        double ms_5;
        double ms_8;
        float exp_5;
        float exp_8;
        int want_rows;
    };
    constexpr std::array<Regime, 4> k_regimes = {{
        {"fast_flat_prefer_8", 1.0, 1.05, 3.0f, 4.2f, 8},
        {"fast_steep_prefer_5", 1.0, 1.60, 3.0f, 3.2f, 5},
        {"slow_flat_prefer_8", 15.0, 15.8, 3.0f, 4.2f, 8},
        {"slow_steep_prefer_5", 15.0, 24.0, 3.0f, 3.2f, 5},
    }};
    for (const Regime& reg : k_regimes) {
        draft::DraftCostModel pol(false);
        for (int warm = 0; warm < 2; ++warm) {
            pol.observe_cost(5, 50.0);
            pol.observe_cost(8, 50.0);
        }
        for (int r = 0; r < 16; ++r) {
            pol.observe_cost(5, reg.ms_5);
            pol.observe_cost(8, reg.ms_8);
        }
        const int chosen = pol.choose_solo_tree_rows(reg.exp_5, reg.exp_8, false);
        const double est8 = pol.cost_ms(8);
        SEPPIA_TEST_EQ(chosen, reg.want_rows);
        SEPPIA_TEST_CHECK(est8 <= reg.ms_8 * 1.25);
    }

    draft::DraftCostModel det(false);
    for (int i = 0; i < 8; ++i) {
        det.observe_cost(5, 6.0);
        det.observe_cost(8, 7.6);
        det.observe_cost(16, 10.0);
    }
    SEPPIA_TEST_CHECK(det.should_try_solo_cascade(0.80f, 5.5f, true));
    SEPPIA_TEST_CHECK(!det.should_try_solo_cascade(0.20f, 5.5f, true));

    draft::MleDepthEstimator mle{};
    for (int i = 0; i < 12; ++i) mle.observe(3, 3);
    for (int64_t ctx : {int64_t{4096}, int64_t{131072}, int64_t{224000}, int64_t{262144},
                        int64_t{700000}, int64_t{1048576}}) {
        SEPPIA_TEST_CHECK(mle.choose_depth(6, 1, ctx, false) > 0);
    }

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    SEPPIA_TEST_EQ(dflash2::default_full_ring_cap(24 * k_gib), 0);
}

void test_choose_solo_verify_width_long_ctx() {
    draft::DraftCostModel p(false);
    SEPPIA_TEST_EQ(p.choose_solo_verify_width(4096, 16), 16);
    SEPPIA_TEST_EQ(p.choose_solo_verify_width(8191, 8), 8);

    const std::array<float, 15> low_probs{
        0.35f, 0.20f, 0.15f, 0.10f, 0.10f, 0.05f, 0.05f, 0.05f,
        0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int w_long_low = p.choose_solo_verify_width(131072, 16, low_probs);
    SEPPIA_TEST_CHECK(w_long_low == 2 || w_long_low == 4);
    SEPPIA_TEST_CHECK(w_long_low <= 16);

    const std::array<float, 15> high_probs{
        0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f,
        0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
    const int w_long_hi = p.choose_solo_verify_width(16384, 16, high_probs);
    SEPPIA_TEST_CHECK(w_long_hi >= 8 && w_long_hi <= 16);
    SEPPIA_TEST_CHECK(p.choose_solo_verify_width(16384, 8, high_probs) <= 8);

    std::array<float, 63> wide_hi{};
    wide_hi.fill(0.98f);
    SEPPIA_TEST_CHECK(p.choose_solo_verify_width(131072, 64, wide_hi) > 16);
}

void test_batch_scale_caps_32_64_slots() {
    SEPPIA_TEST_EQ(draft::k_max_handle_slots, 64);
    SEPPIA_TEST_EQ(kernels::k_max_batch_tree_slots, 32);
    SEPPIA_TEST_EQ(dflash2::k_max_batch_draft_slots, 64);
    SEPPIA_TEST_EQ(dflash2::bucket_batch_slots(17, 64), 32);
    SEPPIA_TEST_EQ(dflash2::bucket_batch_slots(32, 64), 32);
    SEPPIA_TEST_EQ(dflash2::bucket_batch_slots(33, 64), 64);
    SEPPIA_TEST_EQ(dflash2::bucket_batch_slots(64, 64), 64);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(32, 128, 16, false), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(64, 128, 16, false), 2);

    const std::array<float, 4> hi_p = {0.95f, 0.95f, 0.95f, 0.95f};
    std::vector<SlotDraftCandidate> slots32(32);
    for (int s = 0; s < 32; ++s) {
        slots32[static_cast<std::size_t>(s)] = SlotDraftCandidate{
            .slot_id = s,
            .max_allowed_drafts = 4,
            .proposed_count = 4,
            .has_neural = true,
            .has_suffix = false,
            .step_probs = hi_p.data(),
        };
    }
    const BatchWindowPlan plan32 = plan_batch_window(slots32, 64, false, 0.15f, 32, nullptr);
    SEPPIA_TEST_CHECK(plan32.use_spec);
    SEPPIA_TEST_EQ(plan32.verify_bucket_rows, 64);
    SEPPIA_TEST_CHECK(plan32.total_rows > 48);

    std::vector<SlotDraftCandidate> slots64(64);
    for (int s = 0; s < 64; ++s) {
        slots64[static_cast<std::size_t>(s)] = SlotDraftCandidate{
            .slot_id = s,
            .max_allowed_drafts = 2,
            .proposed_count = 2,
            .has_neural = true,
            .has_suffix = false,
            .step_probs = hi_p.data(),
        };
    }
    const BatchWindowPlan plan64 = plan_batch_window(slots64, 128, false, 0.15f, 64, nullptr);
    SEPPIA_TEST_CHECK(plan64.use_spec);
    SEPPIA_TEST_EQ(plan64.verify_bucket_rows, 128);
    SEPPIA_TEST_EQ(plan64.total_rows, 128);

    MleDepthEstimator mle{};
    for (int i = 0; i < 16; ++i) mle.observe(8, 8);
    SEPPIA_TEST_CHECK(mle.choose_depth(16, 32, 131072, false) >= 2);

    const models::HeadQuery q_greedy{.m = 8, .top_k = 1, .has_pruned = true, .has_s8tc_q6k = false};
    SEPPIA_TEST_EQ(models::select_head_path(q_greedy),
                   models::HeadPath::pruned_argmax);
    SEPPIA_TEST_CHECK(models::supports_graphed_tree_verify(q_greedy, true));

    const models::HeadQuery q_k64{.m = 8, .top_k = 64, .has_pruned = true, .has_s8tc_q6k = false};
    SEPPIA_TEST_EQ(models::select_head_path(q_k64),
                   models::HeadPath::pruned_topk);
    SEPPIA_TEST_CHECK(models::supports_graphed_tree_verify(q_k64, true));

    for (const int wide_k : {0, 65, 128, 512}) {
        const models::HeadQuery q_wide{
            .m = 8, .top_k = wide_k, .has_pruned = true, .has_s8tc_q6k = false};
        SEPPIA_TEST_EQ(models::select_head_path(q_wide),
                       models::HeadPath::dense_logits);
        SEPPIA_TEST_CHECK(models::supports_graphed_tree_verify(q_wide, true));
        SEPPIA_TEST_CHECK(!models::supports_graphed_tree_verify(q_wide, false));
    }
}

void test_dynamic_suffix_history_and_checkpoint_slots() {
    const SuffixPoolSizing sz_1m_solo =
        plan_suffix_pool_sizing(1048576, 1, std::size_t{32} << 30);
    SEPPIA_TEST_EQ(sz_1m_solo.solo_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_1m_solo.fitted_slots, 1);

    const SuffixPoolSizing sz_1m_c64 =
        plan_suffix_pool_sizing(1048576, 64, std::size_t{32} << 30);
    SEPPIA_TEST_EQ(sz_1m_c64.solo_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_1m_c64.slot_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_1m_c64.fitted_slots, 64);

    const SuffixPoolSizing sz_tight =
        plan_suffix_pool_sizing(1048576, 64, std::size_t{256} << 20);
    SEPPIA_TEST_CHECK(sz_tight.fitted_slots >= 1 && sz_tight.fitted_slots < 64);
    SEPPIA_TEST_CHECK(sz_tight.slot_cap_tokens >= k_suffix_min_hist_tokens);

    const SuffixPoolSizing sz_mid =
        plan_suffix_pool_sizing(1048576, 32, std::size_t{1} << 30);
    SEPPIA_TEST_EQ(sz_mid.fitted_slots, 32);
    SEPPIA_TEST_CHECK(sz_mid.slot_cap_tokens > 32768);

    SuffixSlotPool pool(k_suffix_placeholder_sentinel, 1048576);
    SEPPIA_TEST_EQ(pool.solo_cap_tokens(), 1048576);
    const int n_slots = pool.init(4, nullptr);
    SEPPIA_TEST_EQ(n_slots, 4);
    SEPPIA_TEST_CHECK(pool.slot_cap_tokens() > 32768);

    const std::array<int32_t, 8> pat0 = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008};
    pool.observe_slot(0, 0, pat0);
    std::vector<int32_t> filler(600000, 77);
    pool.observe_slot(0, 8, filler);
    const std::array<int32_t, 4> query0 = {9001, 9002, 9003, 9004};
    pool.observe_slot(0, 600008, query0);
    const SuffixMatch m0 = pool.slot(0).lookup(4);
    SEPPIA_TEST_EQ(m0.count, 4);
    SEPPIA_TEST_EQ(m0.tokens[0], 9005);
    SEPPIA_TEST_EQ(m0.tokens[3], 9008);

    const std::array<int32_t, 8> pat1 = {8001, 8002, 8003, 8004, 8005, 8006, 8007, 8008};
    pool.observe_slot(1, 0, pat1);
    std::vector<int32_t> filler1(50000, 88);
    pool.observe_slot(1, 8, filler1);
    const std::array<int32_t, 4> query1 = {8001, 8002, 8003, 8004};
    pool.observe_slot(1, 50008, query1);
    const SuffixMatch m1 = pool.slot(1).lookup(4);
    SEPPIA_TEST_EQ(m1.count, 4);
    SEPPIA_TEST_EQ(m1.tokens[0], 8005);
    SEPPIA_TEST_EQ(m1.tokens[3], 8008);

    const SuffixPoolSizing sz_256g_c2 =
        plan_suffix_pool_sizing(1048576, 2, std::size_t{256} << 30);
    SEPPIA_TEST_EQ(sz_256g_c2.solo_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_256g_c2.slot_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_256g_c2.fitted_slots, 2);

    const SuffixPoolSizing sz_256g_c64 =
        plan_suffix_pool_sizing(1048576, 64, std::size_t{256} << 30);
    SEPPIA_TEST_EQ(sz_256g_c64.solo_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_256g_c64.slot_cap_tokens, 1048576);
    SEPPIA_TEST_EQ(sz_256g_c64.fitted_slots, 64);

    SEPPIA_TEST_EQ(models::k_max_checkpoint_slots, 64);
}

void test_draft_cost_model_live_offloaded_reconfigure() {
    draft::DraftCostModel resident(false);
    draft::DraftCostModel offloaded(true);
    SEPPIA_TEST_CHECK(!resident.has_offloaded_experts());
    SEPPIA_TEST_CHECK(offloaded.has_offloaded_experts());

    const double resident_ratio_8 = resident.cost_ms(8) / resident.cost_ms(1);
    const double offloaded_ratio_8 = offloaded.cost_ms(8) / offloaded.cost_ms(1);
    SEPPIA_TEST_CHECK(offloaded_ratio_8 > resident_ratio_8 * 1.4);

    resident.configure(true);
    SEPPIA_TEST_CHECK(resident.has_offloaded_experts());
    SEPPIA_TEST_NEAR(resident.cost_ms(8) / resident.cost_ms(1), offloaded_ratio_8, 1e-12);

    resident.configure(false);
    SEPPIA_TEST_CHECK(!resident.has_offloaded_experts());
    SEPPIA_TEST_NEAR(resident.cost_ms(8) / resident.cost_ms(1), resident_ratio_8, 1e-12);
}

void test_offloaded_batch_window_probes_plain_and_no_floor20() {
    draft::DraftCostModel policy(true);
    const std::array<float, 4> hi = {0.9f, 0.9f, 0.9f, 0.9f};
    std::array<draft::SlotDraftCandidate, 4> slots{};
    for (int i = 0; i < 4; ++i) {
        slots[static_cast<std::size_t>(i)] = draft::SlotDraftCandidate{
            .slot_id = i,
            .max_allowed_drafts = 4,
            .proposed_count = 4,
            .has_neural = true,
            .has_suffix = false,
            .step_probs = hi.data(),
        };
    }

    const draft::BatchWindowPlan probe =
        draft::plan_batch_window(slots, 32, true, 0.15f, 4, &policy);
    SEPPIA_TEST_CHECK(!probe.use_spec);
    SEPPIA_TEST_EQ(probe.total_rows, 4);

    for (int r = 0; r < 5; ++r) policy.observe_cost(4, 20.0);
    const draft::BatchWindowPlan step1 =
        draft::plan_batch_window(slots, 32, true, 0.15f, 4, &policy);
    SEPPIA_TEST_CHECK(step1.use_spec);
    SEPPIA_TEST_EQ(step1.verify_bucket_rows, 6);

    draft::DraftCostModel slow_spec(true);
    for (int r = 0; r < 5; ++r) slow_spec.observe_cost(4, 20.0);
    for (int r = 0; r < 5; ++r) slow_spec.observe_cost(6, 55.0);
    const draft::BatchWindowPlan stopped =
        draft::plan_batch_window(slots, 32, true, 0.15f, 4, &slow_spec);
    SEPPIA_TEST_CHECK(!stopped.use_spec);
    SEPPIA_TEST_EQ(stopped.total_rows, 4);

    for (int r = 0; r < 5; ++r) policy.observe_cost(6, 26.0);
    for (int r = 0; r < 5; ++r) policy.observe_cost(8, 30.0);
    for (int r = 0; r < 5; ++r) policy.observe_cost(12, 70.0);
    for (int r = 0; r < 5; ++r) policy.observe_cost(16, 110.0);
    for (int r = 0; r < 5; ++r) policy.observe_cost(20, 150.0);

    const draft::BatchWindowPlan picked =
        draft::plan_batch_window(slots, 32, true, 0.15f, 4, &policy);
    SEPPIA_TEST_CHECK(picked.use_spec);
    SEPPIA_TEST_EQ(picked.verify_bucket_rows, 8);
}

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_verify_bucket_coarse_and_pro6000();
        test_spec_policy_offloaded_moe_guard();
        test_suffix_slot_pool_64_slots_isolation();
        test_slot_bucket_clamps_to_non_power_of_two_max_slots();
        test_draft_policy_evict_cascade_and_online_knapsack();
        test_draft_policy_batch_tree_nodes();
        test_draft_policy_live_breakeven_and_mt();
        test_mle_depth_controller_and_mt();
        test_spec_policy_warm_hysteresis_and_reset();
        test_spec_policy_plain_probe_and_confirming();
        test_batch_spec_gate_lone_renewal_and_isolation();
        test_spec_policy_adaptive_depth_spill_and_confidence();
        test_draft_policy_spill_miss_rate_guard();
        test_draft_policy_chain_calibration_and_sunk_cost();
        test_draft_policy_chain_deterministic_timing_invariance();
        test_v24_a6_dflash2_helpers_and_wide_suffix();
        test_v24_a6_invariants_audit();
        test_choose_solo_verify_width_long_ctx();
        test_batch_scale_caps_32_64_slots();
        test_dynamic_suffix_history_and_checkpoint_slots();
        test_draft_cost_model_live_offloaded_reconfigure();
        test_offloaded_batch_window_probes_plain_and_no_floor20();
    });
}
