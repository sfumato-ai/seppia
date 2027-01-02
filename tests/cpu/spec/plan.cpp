#include "mem/graph_cost.h"
#include "seppia/engine.h"
#include "spec/plan/verify.h"
#include "spec/suffix.h"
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
using namespace seppia::spec;

void test_stop_config_valid_and_fail_closed() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    StopConfig def{};
    SEPPIA_TEST_CHECK(!def.valid());
    SEPPIA_TEST_EQ(def.max_width, 0);

    const StopConfig s_auto = make_stop_config(SpecMode::auto_pick, 16, 0.25f, 1.10f);
    SEPPIA_TEST_CHECK(s_auto.valid());
    SEPPIA_TEST_EQ(s_auto.max_width, 16);
    SEPPIA_TEST_CHECK(std::fabs(s_auto.min_prob - 0.25f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s_auto.throughput_margin - 1.10f) < 1e-6f);
    SEPPIA_TEST_CHECK(s_auto.use_min_prob() && s_auto.use_throughput_policy() &&
                      s_auto.use_breakeven_guard());

    const StopConfig s_loopy = make_stop_config(SpecMode::loopy, 32, 0.15f);
    SEPPIA_TEST_CHECK(s_loopy.valid());
    SEPPIA_TEST_CHECK(s_loopy.use_min_prob() && !s_loopy.use_throughput_policy() &&
                      s_loopy.use_breakeven_guard());

    const StopConfig s_fixed = make_stop_config(SpecMode::fixed, 64);
    SEPPIA_TEST_CHECK(s_fixed.valid());
    SEPPIA_TEST_CHECK(!s_fixed.use_min_prob() && !s_fixed.use_throughput_policy() &&
                      !s_fixed.use_breakeven_guard());

    for (int bad_w : {0, -1, k_max_spec_step_rows + 1}) {
        StopConfig c = s_auto;
        c.max_width = bad_w;
        SEPPIA_TEST_CHECK(!c.valid());
    }
    for (float bad_p : {qnan, pinf, ninf, -0.1f, 1.1f}) {
        StopConfig c = s_auto;
        c.min_prob = bad_p;
        SEPPIA_TEST_CHECK(!c.valid());
        StopConfig c_loopy = s_loopy;
        c_loopy.min_prob = bad_p;
        SEPPIA_TEST_CHECK(!c_loopy.valid());
        StopConfig c_fixed = s_fixed;
        c_fixed.min_prob = bad_p;
        SEPPIA_TEST_CHECK(c_fixed.valid());
    }
    for (float bad_m : {qnan, pinf, ninf, 0.99f, 1e9f}) {
        StopConfig c = s_auto;
        c.throughput_margin = bad_m;
        SEPPIA_TEST_CHECK(!c.valid());
        StopConfig c_loopy = s_loopy;
        c_loopy.throughput_margin = bad_m;
        SEPPIA_TEST_CHECK(c_loopy.valid());
    }
    StopConfig bad_mode = s_auto;
    bad_mode.mode = static_cast<SpecMode>(99);
    SEPPIA_TEST_CHECK(!bad_mode.valid());

    Timing timing{};
    timing.configure(false, false);
    DraftBudget empty_budget{};
    empty_budget.timing = &timing;
    const RoundState cur{.slots = 1, .width = 2, .exp_tokens = 1.8f, .draft_ms = 0.1f};
    const NextStep next{.add_rows = 1, .marginal_prob = 0.8f, .step_prob = 0.8f};
    SEPPIA_TEST_CHECK(!should_continue(empty_budget, next, cur));

    DraftBudget bad_mode_budget = empty_budget;
    bad_mode_budget.stops = bad_mode;
    SEPPIA_TEST_CHECK(!should_continue(bad_mode_budget, next, cur));

    DraftBudget null_timing{};
    null_timing.stops = make_stop_config(SpecMode::auto_pick, 16);
    SEPPIA_TEST_CHECK(!should_continue(null_timing, next, cur));

    DraftBudget at_cap{};
    at_cap.timing = &timing;
    at_cap.stops = make_stop_config(SpecMode::fixed, k_max_spec_step_rows);
    const RoundState full_cur{.slots = 1, .width = k_max_spec_step_rows, .exp_tokens = 4.0f};
    SEPPIA_TEST_CHECK(!should_continue(at_cap, next, full_cur));
}

void test_nan_and_inf_fail_closed() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    Timing timing{};
    timing.configure(false, false);
    DraftBudget budget{};
    budget.timing = &timing;
    budget.stops = make_stop_config(SpecMode::auto_pick, 16, 0.10f, 1.05f);

    const RoundState ok_cur{.slots = 1, .width = 2, .exp_tokens = 1.8f, .draft_ms = 0.1f};
    const NextStep ok_next{.add_rows = 1, .marginal_prob = 0.7f, .step_prob = 0.7f};
    SEPPIA_TEST_CHECK(should_continue(budget, ok_next, ok_cur));

    for (float bad : {qnan, pinf, ninf, -0.1f}) {
        NextStep bad_prob = ok_next;
        bad_prob.step_prob = bad;
        SEPPIA_TEST_CHECK(!should_continue(budget, bad_prob, ok_cur));

        NextStep bad_marg = ok_next;
        bad_marg.marginal_prob = bad;
        SEPPIA_TEST_CHECK(!should_continue(budget, bad_marg, ok_cur));

        RoundState bad_exp = ok_cur;
        bad_exp.exp_tokens = bad;
        SEPPIA_TEST_CHECK(!should_continue(budget, ok_next, bad_exp));

        DraftBudget bad_p_cfg = budget;
        bad_p_cfg.stops.min_prob = bad;
        SEPPIA_TEST_CHECK(!should_continue(bad_p_cfg, ok_next, ok_cur));

        DraftBudget bad_m_cfg = budget;
        bad_m_cfg.stops.throughput_margin = bad;
        SEPPIA_TEST_CHECK(!should_continue(bad_m_cfg, ok_next, ok_cur));
    }

    DraftBudget bad_rule = budget;
    bad_rule.stops.min_prob = qnan;
    SEPPIA_TEST_EQ(pick_tree_cut(bad_rule, VerifyCaps::tree_greedy, true, 16).target_nodes, 0);

    DraftBudget bad_margin = budget;
    bad_margin.stops.throughput_margin = qnan;
    SEPPIA_TEST_EQ(pick_tree_cut(bad_margin, VerifyCaps::tree_greedy, true, 16).target_nodes, 0);

    timing.observe_latency(1, 1, false, 10.0f);
    const std::array<float, 3> nan_probs{0.9f, qnan, 0.9f};
    const std::array<SlotDraftCandidate, 1> slots{
        SlotDraftCandidate{0, 3, 3, true, false, nan_probs.data()},
    };
    const BatchWindowPlan bp = pick_batch_window(budget, slots, 8);
    SEPPIA_TEST_CHECK(!bp.use_spec || bp.chosen_drafts[0] <= 1);
}

void test_cold_verify_ratio_monotone() {
    SEPPIA_TEST_CHECK(std::fabs(cold_verify_ratio(false, false, 1) - 1.0f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(cold_verify_ratio(true, false, 1) - 1.0f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(cold_verify_ratio(true, true, 1) - 1.0f) < 1e-6f);

    const float r_dense8 = cold_verify_ratio(false, false, 8);
    const float r_moe8 = cold_verify_ratio(true, false, 8);
    const float r_off8 = cold_verify_ratio(true, true, 8);
    SEPPIA_TEST_CHECK(r_dense8 < r_moe8);
    SEPPIA_TEST_CHECK(r_moe8 < r_off8);
    SEPPIA_TEST_CHECK(cold_verify_ratio(false, false, 16) > r_dense8);
    SEPPIA_TEST_CHECK(cold_verify_ratio(true, false, 16) > r_moe8);
    SEPPIA_TEST_CHECK(cold_verify_ratio(true, true, 16) > r_off8);
    SEPPIA_TEST_CHECK(cold_verify_ratio(true, true, 8, 0.5f) > r_off8);
}

void test_t0_adapts_to_measured_latency_and_spill() {
    Timing t{};
    t.configure(false, false);
    t.observe_latency(1, 1, false, 10.0f);
    t.observe_latency(1, 12, true, 12.0f);
    t.observe_latency(1, 16, true, 14.0f);
    t.observe_latency(1, 32, true, 28.0f);

    SEPPIA_TEST_EQ(t.pick_solo_tree_rows(3.4f, 3.6f, 12, 32), 12);
    SEPPIA_TEST_EQ(t.pick_solo_tree_rows(2.0f, 5.2f, 12, 32), 32);

    Timing dense_c4{};
    dense_c4.configure(false, false);
    const std::array<float, 6> hi_p{0.85f, 0.70f, 0.55f, 0.35f, 0.20f, 0.10f};
    std::array<SlotDraftCandidate, 4> c4{};
    for (int i = 0; i < 4; ++i) {
        c4[static_cast<std::size_t>(i)] = SlotDraftCandidate{i, 6, 6, true, false, hi_p.data()};
    }
    DraftBudget b_dense{};
    b_dense.timing = &dense_c4;
    b_dense.stops = make_stop_config(SpecMode::auto_pick, 32, 0.05f, 1.02f);

    SEPPIA_TEST_CHECK(!pick_batch_window(b_dense, c4, 32).use_spec);
    SEPPIA_TEST_CHECK(dense_c4.pick_batch_tree_nodes(4, 8) >= 4);

    dense_c4.observe_latency(4, 4, false, 10.0f);
    dense_c4.observe_latency(4, 8, false, 12.0f);
    dense_c4.observe_latency(4, 12, false, 14.0f);
    dense_c4.observe_latency(4, 16, false, 15.0f);
    dense_c4.observe_latency(4, 20, false, 28.0f);
    dense_c4.observe_latency(4, 24, false, 36.0f);
    dense_c4.observe_latency(4, 32, false, 48.0f);

    const BatchWindowPlan bw_dense = pick_batch_window(b_dense, c4, 32);
    SEPPIA_TEST_CHECK(bw_dense.use_spec);
    SEPPIA_TEST_EQ(bw_dense.verify_bucket_rows, 16);

    Timing off{};
    off.configure(true, true);
    DraftBudget b_off{};
    b_off.timing = &off;
    b_off.stops = make_stop_config(SpecMode::auto_pick, 32, 0.05f, 1.02f);
    b_off.spill_miss_rate = 0.45f;
    SEPPIA_TEST_CHECK(!pick_batch_window(b_off, c4, 32).use_spec);
    off.observe_latency(4, 4, false, 10.0f);
    const BatchWindowPlan bw_off = pick_batch_window(b_off, c4, 32);
    SEPPIA_TEST_CHECK(bw_off.use_spec);
    SEPPIA_TEST_CHECK(bw_off.verify_bucket_rows <= 20);
    SEPPIA_TEST_CHECK(off.verify_ms(1, 8, false, 0.45f) > off.verify_ms(1, 8, false, 0.0f));
}

void test_fixed_graph_tree_cut_and_measured_evict() {
    Timing t{};
    t.configure(false, false);
    for (int i = 0; i < 4; ++i) {
        t.observe_latency(1, 1, false, 10.0f);
        t.observe_latency(1, 8, true, 11.0f);
        t.observe_latency(1, 16, true, 12.0f);
        t.observe_latency(1, 32, true, 15.0f);
        t.observe_latency(1, 64, true, 19.0f);
        t.observe_draft_ms(16, true, 1.5f);
        t.observe_draft_ms(64, true, 7.2f);
    }
    DraftBudget b_auto{};
    b_auto.timing = &t;
    b_auto.stops = make_stop_config(SpecMode::auto_pick, 64, 0.05f, 1.05f);

    const TreeCut cut = pick_tree_cut(b_auto, VerifyCaps::tree_greedy, false, 64, 5, 4);
    SEPPIA_TEST_EQ(cut.target_nodes, 64);
    SEPPIA_TEST_EQ(cut.min_node_prob, 0.0f);
    SEPPIA_TEST_EQ(cut.walk_min_cum_prob, 0.0f);
    SEPPIA_TEST_CHECK(cut.walk_step_cost >= 0.01f);
    SEPPIA_TEST_CHECK(cut.walk_c0 >= 0.50f && cut.walk_c0 <= 0.99f);

    SEPPIA_TEST_EQ(t.pick_solo_tree_rows(2.8f, 3.0f, 16, 64), 16);
    SEPPIA_TEST_EQ(t.pick_solo_tree_rows(2.0f, 5.0f, 16, 64), 64);

    DraftBudget fixed_b{};
    fixed_b.timing = &t;
    fixed_b.stops = make_stop_config(SpecMode::fixed, 64);
    const TreeCut cut_fixed = pick_tree_cut(fixed_b, VerifyCaps::tree_greedy, false, 64, 5, 4);
    SEPPIA_TEST_EQ(cut_fixed.target_nodes, 64);
    SEPPIA_TEST_EQ(cut_fixed.min_node_prob, 0.0f);
    SEPPIA_TEST_EQ(cut_fixed.walk_step_cost, 0.0f);
    SEPPIA_TEST_EQ(cut_fixed.walk_c0, 0.0f);
    SEPPIA_TEST_EQ(cut_fixed.walk_min_cum_prob, 0.0f);

    DraftBudget loopy_b{};
    loopy_b.timing = &t;
    loopy_b.stops = make_stop_config(SpecMode::loopy, 64, 0.12f);
    const TreeCut cut_loopy = pick_tree_cut(loopy_b, VerifyCaps::tree_greedy, false, 64, 5, 4);
    SEPPIA_TEST_EQ(cut_loopy.target_nodes, 64);
    SEPPIA_TEST_EQ(cut_loopy.min_node_prob, 0.0f);
    SEPPIA_TEST_EQ(cut_loopy.walk_step_cost, 0.0f);
    SEPPIA_TEST_EQ(cut_loopy.walk_c0, 0.0f);
    SEPPIA_TEST_EQ(cut_loopy.walk_min_cum_prob, 0.0f);
}

void test_auto_spec_budget_above_16() {
    AutoSpecInput mg_auto{};
    mg_auto.drafter_kind = Kind::hybrid;
    mg_auto.has_dflash2_checkpoint = true;
    mg_auto.checkpoint_block_size = 16;
    mg_auto.model_max_verify_nodes = 64;
    mg_auto.drafter_format = weights::QuantFormat::int8;
    const AutoSpecPlan p64 = plan_auto_spec_budget(mg_auto);
    SEPPIA_TEST_CHECK(p64.is_auto);
    SEPPIA_TEST_EQ(p64.max_verify_nodes, 64);
    SEPPIA_TEST_CHECK(p64.summary_label.find("T<=64") != std::string::npos);

    AutoSpecInput mg_seal = mg_auto;
    mg_seal.model_max_verify_nodes = 48;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(mg_seal).max_verify_nodes, 48);

    AutoSpecInput mg_explicit = mg_auto;
    mg_explicit.max_tokens_explicit = true;
    mg_explicit.explicit_max_tokens = 47;
    const AutoSpecPlan p_exp = plan_auto_spec_budget(mg_explicit);
    SEPPIA_TEST_CHECK(!p_exp.is_auto);
    SEPPIA_TEST_EQ(p_exp.max_verify_nodes, 48);

    mg_explicit.explicit_max_tokens = 200;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(mg_explicit).max_verify_nodes, k_max_tree_nodes);

    AutoSpecInput mg_over_cap = mg_auto;
    mg_over_cap.model_max_verify_nodes = 256;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(mg_over_cap).max_verify_nodes, k_max_tree_nodes);

    AutoSpecInput small_model = mg_auto;
    small_model.checkpoint_block_size = 8;
    small_model.model_max_verify_nodes = 8;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(small_model).max_verify_nodes, 8);

    AutoSpecInput qwen_model = mg_auto;
    qwen_model.checkpoint_block_size = 8;
    qwen_model.model_max_verify_nodes = 16;
    qwen_model.max_dflash2_cascade_passes = 1;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(qwen_model).max_verify_nodes, 8);
    qwen_model.max_dflash2_cascade_passes = 2;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(qwen_model).max_verify_nodes, 16);

    AutoSpecInput suffix_64{};
    suffix_64.drafter_kind = Kind::suffix;
    suffix_64.model_max_verify_nodes = 64;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(suffix_64).max_verify_nodes, 64);

    AutoSpecInput small_blk = mg_auto;
    small_blk.checkpoint_block_size = 3;
    SEPPIA_TEST_EQ(plan_auto_spec_budget(small_blk).max_verify_nodes, 3);
}

void test_suffix_vs_neural_timing_routing() {
    Timing fast_dense{};
    fast_dense.configure(false, false);
    for (int i = 0; i < 6; ++i) {
        fast_dense.observe_latency(1, 1, false, 8.0f);
        fast_dense.observe_latency(1, 8, false, 8.5f);
        fast_dense.observe_latency(1, 16, false, 9.0f);
        fast_dense.observe_latency(1, 32, false, 10.0f);
        fast_dense.observe_latency(1, 64, false, 12.5f);
        fast_dense.observe_latency(1, 128, false, 18.0f);
        fast_dense.observe_draft_ms(8, false, 2.5f);
    }

    DraftBudget budget{};
    budget.timing = &fast_dense;
    budget.stops = make_stop_config(SpecMode::auto_pick, 128, 0.05f, 1.05f);

    RoundInput in{};
    in.has_neural = true;
    in.neural_supports_tree = false;
    in.can_wide_verify = true;
    in.stochastic = false;
    in.max_decode_m = 8;
    in.max_wide_rows = 128;
    in.rem_ctx_tokens = 512;
    in.rem_gen_tokens = 512;
    in.neural_exp_tokens = 2.6f;

    in.suffix_match = SuffixWideMatch{.count = 96, .match_len = 12, .from_corpus = false};
    const RoundPlan wide_plan = pick_round(budget, in);
    SEPPIA_TEST_EQ(wide_plan.choice, RoundChoice::suffix_wide);
    SEPPIA_TEST_CHECK(wide_plan.draft_tokens >= 31);
    SEPPIA_TEST_CHECK(wide_plan.commit_neural_only);

    Timing steep_moe{};
    steep_moe.configure(true, true);
    for (int i = 0; i < 6; ++i) {
        steep_moe.observe_latency(1, 1, false, 10.0f);
        steep_moe.observe_latency(1, 8, false, 16.0f);
        steep_moe.observe_latency(1, 16, false, 26.0f);
        steep_moe.observe_latency(1, 32, false, 52.0f);
        steep_moe.observe_latency(1, 64, false, 110.0f);
        steep_moe.observe_latency(1, 128, false, 220.0f);
        steep_moe.observe_draft_ms(8, false, 1.0f);
    }
    DraftBudget moe_budget{};
    moe_budget.timing = &steep_moe;
    moe_budget.stops = make_stop_config(SpecMode::auto_pick, 128, 0.05f, 1.05f);
    const RoundPlan moe_wide = pick_round(moe_budget, in);
    SEPPIA_TEST_CHECK(moe_wide.draft_tokens < wide_plan.draft_tokens);

    in.can_wide_verify = false;
    in.suffix_match = SuffixWideMatch{.count = 5, .match_len = 9, .from_corpus = false};
    const RoundPlan short_suf = pick_round(budget, in);
    SEPPIA_TEST_EQ(short_suf.choice, RoundChoice::suffix_short);
    SEPPIA_TEST_CHECK(short_suf.commit_neural_only);

    in.suffix_match = SuffixWideMatch{.count = 2, .match_len = 2, .from_corpus = false};
    const RoundPlan neural_plan = pick_round(budget, in);
    SEPPIA_TEST_EQ(neural_plan.choice, RoundChoice::neural);
    SEPPIA_TEST_CHECK(!neural_plan.commit_neural_only);

    in.neural_supports_tree = true;
    in.suffix_match = SuffixWideMatch{.count = 6, .match_len = 8, .from_corpus = false};
    const RoundPlan tree_hint = pick_round(budget, in);
    SEPPIA_TEST_EQ(tree_hint.choice, RoundChoice::neural);
    SEPPIA_TEST_CHECK(tree_hint.pass_suffix_hint);
}

void test_spec_mode_parse_and_low_accept_preserves_tree_width() {
    SEPPIA_TEST_CHECK(parse_spec_mode("auto") == SpecMode::auto_pick);
    SEPPIA_TEST_CHECK(parse_spec_mode("LOOPY") == SpecMode::loopy);
    SEPPIA_TEST_CHECK(parse_spec_mode("fixed") == SpecMode::fixed);
    SEPPIA_TEST_CHECK(!parse_spec_mode("bogus").has_value());

    Timing timing{};
    timing.configure(false, false);
    for (int i = 0; i < 6; ++i) {
        timing.observe_latency(1, 1, false, 10.0f);
        timing.observe_latency(1, 16, true, 12.0f);
    }
    DraftBudget b{};
    b.timing = &timing;
    b.stops = make_stop_config(SpecMode::auto_pick, 16, 0.05f, 1.05f);

    for (int i = 0; i < 200; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 16,
                                  .draft_tokens = 15,
                                  .accepted_tokens = 1,
                                  .verify_ms = 12.0f});
    }
    const TreeCut cut = pick_tree_cut(b, VerifyCaps::tree_topk, false, 16, 5, 4);
    SEPPIA_TEST_EQ(cut.target_nodes, 16);
    SEPPIA_TEST_EQ(cut.min_node_prob, 0.0f);
}

void test_timing_cold_start_and_nan_inf_hygiene() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    Timing t{};
    t.configure(false, false);
    SEPPIA_TEST_CHECK(std::fabs(t.scale_ms - 1.0f) < 1e-6f);

    t.observe_latency(1, 1, false, 9999.0f, true);
    SEPPIA_TEST_EQ(t.latency.round_count, 0);
    SEPPIA_TEST_CHECK(std::fabs(t.scale_ms - 1.0f) < 1e-6f);
    SEPPIA_TEST_CHECK(!t.latency.is_measured({1, 1, false, false}));

    t.observe_latency(1, 1, false, 10.0f);
    SEPPIA_TEST_EQ(t.latency.round_count, 1);
    SEPPIA_TEST_CHECK(std::fabs(t.scale_ms - 10.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(t.verify_ms(1, 1, false) - 10.0f) < 1e-5f);

    Timing unmeasured_batch{};
    unmeasured_batch.configure(false, false);
    unmeasured_batch.observe_latency(1, 1, false, 10.0f);
    for (int i = 0; i < 8; ++i) {
        unmeasured_batch.observe_batch_round(4, 4, true, 50.0f);
    }
    SEPPIA_TEST_CHECK(!unmeasured_batch.is_batch_spec_paused());

    for (float bad : {qnan, pinf, ninf, 0.0f, -1.0f}) {
        t.observe_latency(1, 1, false, bad);
        t.observe_draft_ms(16, true, bad);
        t.observe_draft_ms(64, true, bad);
        const std::array<float, 2> bad_probs{bad, 0.5f};
        t.observe_chain(bad_probs, 1, bad);
        t.observe_batch_tree_accept(4, bad);
        t.observe_batch_round(4, 4, true, bad);
    }
    SEPPIA_TEST_CHECK(std::isfinite(t.scale_ms) && std::fabs(t.scale_ms - 10.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::isfinite(t.draft_pass_ms) && t.draft_pass_ms == 0.0f);
    SEPPIA_TEST_CHECK(std::isfinite(t.chain_step_ms) && t.chain_step_ms == 0.0f);
    SEPPIA_TEST_CHECK(std::isfinite(t.tree_accept_ema[0][0]));
    SEPPIA_TEST_CHECK(std::isfinite(t.tree_accept_ema[1][0]));
}

void test_latency_table_lru_eviction_staleness_and_neighbors() {
    LatencyTable tbl{};

    for (int r = 1; r <= LatencyTable::k_max_entries; ++r) {
        SEPPIA_TEST_CHECK(tbl.observe(LatencyKey{1, r, false, false}, 10.0f + static_cast<float>(r)));
    }
    SEPPIA_TEST_EQ(tbl.count, LatencyTable::k_max_entries);
    SEPPIA_TEST_CHECK(tbl.is_measured(LatencyKey{1, 1, false, false}));
    SEPPIA_TEST_CHECK(tbl.is_measured(LatencyKey{1, 2, false, false}));

    const LatencyKey key65{1, 65, false, false};
    SEPPIA_TEST_CHECK(tbl.observe(key65, 75.0f));
    SEPPIA_TEST_EQ(tbl.count, LatencyTable::k_max_entries);
    SEPPIA_TEST_CHECK(tbl.is_measured(key65));
    SEPPIA_TEST_CHECK(tbl.is_measured(LatencyKey{1, 1, false, false}));
    SEPPIA_TEST_CHECK(!tbl.is_measured(LatencyKey{1, 2, false, false}));

    LatencyTable stale{};
    const LatencyKey k_base1{1, 1, false, false};
    const LatencyKey k_base4{4, 4, false, false};
    const LatencyKey k_old{1, 4, false, false};
    const LatencyKey k_keep{1, 8, false, false};
    SEPPIA_TEST_CHECK(stale.observe(k_base1, 8.0f));
    SEPPIA_TEST_CHECK(stale.observe(k_base4, 14.0f));
    SEPPIA_TEST_CHECK(stale.observe(k_old, 12.0f));
    SEPPIA_TEST_CHECK(stale.is_measured(k_old));
    for (int i = 0; i < LatencyTable::k_stale_rounds + 3; ++i) (void)stale.observe(k_keep, 16.0f);
    SEPPIA_TEST_CHECK(!stale.is_measured(k_old));
    SEPPIA_TEST_CHECK(stale.is_measured(k_keep));
    SEPPIA_TEST_CHECK(stale.is_measured(k_base1));
    SEPPIA_TEST_CHECK(stale.is_measured(k_base4));

    LatencyTable sep{};
    SEPPIA_TEST_CHECK(sep.observe({1, 8, false, false}, 10.0f));
    SEPPIA_TEST_CHECK(sep.observe({1, 8, true, false}, 19.0f));
    SEPPIA_TEST_CHECK(std::fabs(sep.estimate_rows({1, 8, false, false}, false, 0.0f) - 10.0f) < 1e-4f);
    SEPPIA_TEST_CHECK(std::fabs(sep.estimate_rows({1, 8, true, false}, false, 0.0f) - 19.0f) < 1e-4f);

    LatencyTable interp{};
    SEPPIA_TEST_CHECK(interp.observe({1, 8, false, false}, 10.0f));
    SEPPIA_TEST_CHECK(interp.observe({1, 16, false, false}, 18.0f));
    const float mid12 = interp.estimate_rows({1, 12, false, false}, false, 0.0f);
    SEPPIA_TEST_CHECK(std::fabs(mid12 - 14.0f) < 1e-4f);
    const float extrap24 = interp.estimate_rows({1, 24, false, false}, false, 0.0f);
    SEPPIA_TEST_CHECK(std::fabs(extrap24 - 26.0f) < 1e-4f);
    const float below4 = interp.estimate_rows({1, 4, false, false}, false, 0.0f);
    SEPPIA_TEST_CHECK(below4 > 0.0f && below4 <= 10.0f);
}

void test_pick_tree_cut_boundaries_and_walk_params() {
    Timing flat{};
    flat.configure(false, false);
    for (int i = 0; i < 5; ++i) {
        for (int r : {1, 2, 4, 5, 8, 12, 16, 24, 32, 48, 64}) {
            flat.observe_latency(1, r, r >= 4, 10.0f);
            if (r < 4) flat.observe_latency(1, r, false, 10.0f);
        }
        flat.observe_latency(1, 8, false, 10.0f);
        flat.observe_draft_ms(16, true, 1.0f);
        flat.observe_draft_ms(64, true, 1.5f);
    }
    DraftBudget b_flat{};
    b_flat.timing = &flat;
    b_flat.stops = make_stop_config(SpecMode::auto_pick, 64, 0.05f, 1.05f);
    const TreeCut cut_flat = pick_tree_cut(b_flat, VerifyCaps::tree_greedy, false, 64, 5, 4);
    SEPPIA_TEST_EQ(cut_flat.target_nodes, 64);
    SEPPIA_TEST_EQ(cut_flat.min_node_prob, 0.0f);
    SEPPIA_TEST_CHECK(cut_flat.walk_step_cost >= 0.01f);
    SEPPIA_TEST_CHECK(cut_flat.walk_c0 >= 0.50f && cut_flat.walk_c0 <= 0.99f);

    const TreeCut lin_cut = pick_tree_cut(b_flat, VerifyCaps::none, false, 64);
    SEPPIA_TEST_EQ(lin_cut.target_nodes, 0);
    SEPPIA_TEST_EQ(lin_cut.alt_nodes, 0);
    SEPPIA_TEST_CHECK(lin_cut.walk_step_cost >= 0.01f && lin_cut.walk_c0 >= 0.10f &&
                      lin_cut.walk_c0 <= 0.99f);
    SEPPIA_TEST_EQ(pick_tree_cut(b_flat, VerifyCaps::tree_greedy, false, 3).target_nodes, 0);
    DraftBudget b_cool = b_flat;
    b_cool.cooldown_rounds = 4;
    SEPPIA_TEST_EQ(pick_tree_cut(b_cool, VerifyCaps::tree_greedy, false, 64).target_nodes, 0);
    SEPPIA_TEST_EQ(pick_tree_cut(b_cool, VerifyCaps::tree_greedy, true, 64).target_nodes, 0);
    const TreeCut lin_cool = pick_tree_cut(b_cool, VerifyCaps::none, false, 64);
    SEPPIA_TEST_EQ(lin_cool.walk_step_cost, 0.0f);
    SEPPIA_TEST_EQ(lin_cool.walk_c0, 0.0f);
    DraftBudget b_cap = b_flat;
    b_cap.stops.max_width = 3;
    SEPPIA_TEST_EQ(pick_tree_cut(b_cap, VerifyCaps::tree_greedy, false, 64).target_nodes, 0);
}

void test_draft_budget_online_adaptation_and_cooldown() {
    Timing t{};
    t.configure(false, false);
    DraftBudget b{};
    b.timing = &t;
    b.reset_slot(SpecMode::auto_pick, 128, 0.05f);

    for (int i = 0; i < 7; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 8,
                                  .draft_tokens = 7,
                                  .accepted_tokens = 0,
                                  .kind = RoundKind::neural_linear});
        SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    }
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 7,
                              .accepted_tokens = 0,
                              .kind = RoundKind::neural_linear});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 16);
    SEPPIA_TEST_EQ(b.low_accept_streak, 0);

    for (int i = 0; i < 16; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 1,
                                  .draft_tokens = 0,
                                  .accepted_tokens = 0,
                                  .kind = RoundKind::plain});
    }
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);

    b.wide_suffix_cap = 63;
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 64,
                              .draft_tokens = 63,
                              .accepted_tokens = 50,
                              .kind = RoundKind::suffix_wide});
    SEPPIA_TEST_EQ(b.wide_suffix_cap, k_suffix_wide_max_tokens);
    for (int i = 0; i < 6; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 64,
                                  .draft_tokens = 63,
                                  .accepted_tokens = 5,
                                  .kind = RoundKind::suffix_wide});
    }
    SEPPIA_TEST_EQ(b.wide_suffix_cap, k_min_wide_draft_tokens);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 7,
                              .accepted_tokens = 999,
                              .round_ms = qnan,
                              .verify_ms = -5.0f,
                              .draft_ms = qnan,
                              .spill_miss_rate = qnan,
                              .kind = RoundKind::neural_linear});
    SEPPIA_TEST_CHECK(std::isfinite(b.spill_miss_rate));
}

void test_pick_round_suffix_vs_neural_crossover_and_boundaries() {
    const seppia::Options default_opts{};
    SEPPIA_TEST_CHECK(!default_opts.drafter.min_confidence_explicit);
    const float live_cfg_min_conf =
        default_opts.drafter.min_confidence_explicit ? default_opts.drafter.min_confidence : 0.0f;
    const float resolved_min_prob =
        (std::isfinite(live_cfg_min_conf) && live_cfg_min_conf > 0.0f) ? live_cfg_min_conf : 0.05f;
    const StopConfig default_stops = make_stop_config(SpecMode::auto_pick, 128, resolved_min_prob);
    SEPPIA_TEST_CHECK(std::fabs(default_stops.min_prob - 0.05f) < 1e-6f);

    Timing t{};
    t.configure(false, false);
    for (int i = 0; i < 5; ++i) {
        t.observe_latency(1, 1, false, 10.0f);
        t.observe_latency(1, 8, false, 11.0f);
        t.observe_latency(1, 16, false, 12.0f);
        t.observe_latency(1, 32, false, 14.0f);
        t.observe_draft_ms(8, false, 2.0f);
    }
    DraftBudget b{};
    b.timing = &t;
    b.stops = default_stops;

    RoundInput base{};
    base.has_neural = false;
    base.max_decode_m = 8;
    base.rem_ctx_tokens = 256;
    base.rem_gen_tokens = 256;

    {
        RoundInput zero_ctx = base;
        zero_ctx.rem_ctx_tokens = 1;
        zero_ctx.suffix_match = SuffixWideMatch{.count = 8, .match_len = 12};
        SEPPIA_TEST_EQ(pick_round(b, zero_ctx).choice, RoundChoice::plain);

        RoundInput zero_gen = base;
        zero_gen.rem_gen_tokens = 1;
        zero_gen.suffix_match = SuffixWideMatch{.count = 8, .match_len = 12};
        SEPPIA_TEST_EQ(pick_round(b, zero_gen).choice, RoundChoice::plain);
    }

    {
        RoundInput corpus_weak = base;
        corpus_weak.suffix_match = SuffixWideMatch{.count = 6, .match_len = 4, .from_corpus = true};
        SEPPIA_TEST_EQ(pick_round(b, corpus_weak).choice, RoundChoice::plain);

        RoundInput corpus_ok = base;
        corpus_ok.suffix_match = SuffixWideMatch{.count = 6, .match_len = 8, .from_corpus = true};
        const RoundPlan rp = pick_round(b, corpus_ok);
        SEPPIA_TEST_EQ(rp.choice, RoundChoice::suffix_short);
        SEPPIA_TEST_CHECK(rp.draft_tokens >= 1 && rp.draft_tokens <= 6);

        RoundInput tied = base;
        tied.suffix_match = SuffixWideMatch{
            .count = 6, .match_len = 4, .from_corpus = false, .support = 1, .total_ties = 8};
        const RoundPlan rp_tied = pick_round(b, tied);
        SEPPIA_TEST_CHECK(rp_tied.draft_tokens <= 3);
    }

    {
        RoundInput stoch_neural = base;
        stoch_neural.has_neural = true;
        stoch_neural.neural_allows_stochastic_suffix = true;
        stoch_neural.stochastic = true;
        stoch_neural.min_stochastic_suffix_len = 8;
        stoch_neural.suffix_match = SuffixWideMatch{.count = 6, .match_len = 10};
        const RoundPlan rp = pick_round(b, stoch_neural);
        SEPPIA_TEST_EQ(rp.choice, RoundChoice::suffix_short);
        SEPPIA_TEST_CHECK(rp.commit_neural_only);

        stoch_neural.neural_allows_stochastic_suffix = false;
        SEPPIA_TEST_EQ(pick_round(b, stoch_neural).choice, RoundChoice::neural);
    }
}

void test_pick_batch_window_caps_and_offload_probing() {
    Timing off{};
    off.configure(true, true);
    DraftBudget b_off{};
    b_off.timing = &off;
    b_off.stops = make_stop_config(SpecMode::auto_pick, 128, 0.05f, 1.02f);

    const std::array<float, 6> hi_p{0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f};
    std::array<SlotDraftCandidate, 4> s4{};
    for (int i = 0; i < 4; ++i) {
        s4[static_cast<std::size_t>(i)] = SlotDraftCandidate{i, 6, 6, true, false, hi_p.data()};
    }

    const BatchWindowPlan cold_refusal = pick_batch_window(b_off, s4, 32);
    SEPPIA_TEST_CHECK(!cold_refusal.use_spec);

    for (int i = 0; i < 4; ++i) off.observe_latency(4, 4, false, 10.0f);
    const BatchWindowPlan step_up_probe = pick_batch_window(b_off, s4, 32);
    SEPPIA_TEST_CHECK(step_up_probe.use_spec);
    SEPPIA_TEST_CHECK(step_up_probe.verify_bucket_rows <= 20);

    const int64_t rounds_before = off.latency.round_count;
    off.observe_batch_round(4, 4, false, 10.0f);
    SEPPIA_TEST_EQ(off.latency.round_count, rounds_before);

    std::array<float, 16> hi_p16{};
    hi_p16.fill(0.90f);
    std::vector<SlotDraftCandidate> over_slots(static_cast<std::size_t>(kernels::k_max_active_slots) + 8);
    for (std::size_t i = 0; i < over_slots.size(); ++i) {
        over_slots[i] =
            SlotDraftCandidate{static_cast<int32_t>(i), 16, 16, true, false, hi_p16.data()};
    }
    Timing res{};
    res.configure(false, false);
    DraftBudget b_res{};
    b_res.timing = &res;
    b_res.stops = make_stop_config(SpecMode::loopy, 128, 0.05f);
    const BatchWindowPlan capped = pick_batch_window(b_res, over_slots, 128);
    SEPPIA_TEST_CHECK(capped.total_rows <= 128);

    Timing mtp_t{};
    mtp_t.configure(false, false);
    DraftBudget b_mtp{};
    b_mtp.timing = &mtp_t;
    b_mtp.stops = make_stop_config(SpecMode::auto_pick, 16);
    const std::array<float, 4> chain_p{0.9f, 0.85f, 0.8f, 0.75f};
    observe_round(b_mtp, RoundObs{
                             .slots = 1,
                             .verify_rows = 5,
                             .draft_tokens = 4,
                             .accepted_tokens = 3,
                             .verify_ms = 10.0f,
                             .draft_ms = 4.0f,
                             .draft_step_ms = 1.0f,
                             .chain_step_probs = chain_p,
                         });
    SEPPIA_TEST_CHECK(std::fabs(mtp_t.draft_pass_ms - 4.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(mtp_t.chain_step_ms - 1.0f) < 1e-5f);

    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(14, 128), 0);
    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(15, 128), 15);
    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(31, 128), 31);
    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(63, 128), 63);
    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(127, 128), 127);
    SEPPIA_TEST_EQ(bucket_wide_draft_tokens(127, 64), 63);
}

void test_offloaded_solo_breakeven_cold_probe_cooldown_and_recovery() {
    Timing off{};
    off.configure(true, true);
    DraftBudget b{};
    b.timing = &off;
    b.reset_slot(SpecMode::auto_pick, 16, 0.05f);

    RoundInput in{};
    in.has_neural = true;
    in.neural_supports_tree = false;
    in.can_wide_verify = false;
    in.stochastic = true;
    in.max_decode_m = 3;
    in.max_wide_rows = 3;
    in.rem_ctx_tokens = 256;
    in.rem_gen_tokens = 256;

    const RoundPlan r0 = pick_round(b, in);
    SEPPIA_TEST_EQ(r0.choice, RoundChoice::plain);
    SEPPIA_TEST_CHECK(r0.commit_neural_only);
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 1,
                              .draft_tokens = 0,
                              .accepted_tokens = 0,
                              .round_ms = 10.0f,
                              .verify_ms = 10.0f});
    SEPPIA_TEST_CHECK(off.latency.is_measured({1, 1, false, true}));

    for (int i = 0; i < 2; ++i) {
        SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 4,
                                  .draft_tokens = 2,
                                  .accepted_tokens = 1,
                                  .round_ms = 35.0f,
                                  .verify_ms = 35.0f,
                                  .draft_ms = 1.0f});
        SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
        SEPPIA_TEST_EQ(b.breakeven_low_streak, 0);
    }

    for (int i = 1; i <= 3; ++i) {
        SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 4,
                                  .draft_tokens = 2,
                                  .accepted_tokens = 1,
                                  .round_ms = 35.0f,
                                  .verify_ms = 35.0f,
                                  .draft_ms = 1.0f});
        SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
        SEPPIA_TEST_EQ(b.breakeven_low_streak, i);
    }

    SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 4,
                              .draft_tokens = 2,
                              .accepted_tokens = 1,
                              .round_ms = 35.0f,
                              .verify_ms = 35.0f,
                              .draft_ms = 1.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 64);
    SEPPIA_TEST_CHECK(std::fabs(b.neural_accept_ema - 1.0f) < 1e-5f);

    for (int i = 0; i < 64; ++i) {
        const RoundPlan rp = pick_round(b, in);
        SEPPIA_TEST_EQ(rp.choice, RoundChoice::plain);
        SEPPIA_TEST_CHECK(rp.commit_neural_only);
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 1,
                                  .draft_tokens = 0,
                                  .accepted_tokens = 0,
                                  .round_ms = 10.0f,
                                  .verify_ms = 10.0f});
    }
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(b.reprobe_neural);

    const RoundPlan reprobe = pick_round(b, in);
    SEPPIA_TEST_EQ(reprobe.choice, RoundChoice::neural);
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 4,
                              .draft_tokens = 2,
                              .accepted_tokens = 2,
                              .round_ms = 18.0f,
                              .verify_ms = 18.0f,
                              .draft_ms = 1.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(!b.reprobe_neural);
    SEPPIA_TEST_CHECK(b.neural_accept_ema > 1.20f && b.neural_accept_ema < 1.30f);
    for (int i = 0; i < 4; ++i) {
        off.observe_latency(1, 4, false, 18.0f);
    }
    const RoundPlan recovered = pick_round(b, in);
    SEPPIA_TEST_EQ(recovered.choice, RoundChoice::neural);
}

void test_stop_list_unification_mutations_and_mode_matrix() {
    Timing t{};
    t.configure(false, false);
    t.observe_latency(1, 1, false, 10.0f);
    t.observe_latency(1, 8, true, 12.0f);
    t.observe_latency(1, 16, false, 14.0f);
    t.observe_latency(1, 24, false, 18.0f);
    t.observe_draft_ms(8, true, 1.5f);
    const std::array<float, 2> chain_p{0.9f, 0.8f};
    t.observe_chain(chain_p, 2, 5.0f);

    const RoundState cur8{.slots = 1, .width = 8, .exp_tokens = 4.0f, .draft_ms = 1.5f, .is_tree = false};
    const NextStep zero_draft{.add_rows = 16, .marginal_prob = 2.0f, .step_prob = 0.9f, .extra_draft_ms = 0.0f, .is_tree = false};
    const float expected_dv = std::max(0.0f, t.verify_ms(1, 24, false) - t.verify_ms(1, 8, false));
    SEPPIA_TEST_CHECK(std::fabs(t.extra_ms(cur8, zero_draft) - expected_dv) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(t.chain_step_cost_ms() - 5.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(t.draft_pass_cost_ms() - 1.5f) < 1e-5f);

    DraftBudget b_auto{};
    b_auto.timing = &t;
    b_auto.stops = make_stop_config(SpecMode::auto_pick, 64, 0.05f, 1.05f);

    NextStep overflow_step = zero_draft;
    overflow_step.add_rows = std::numeric_limits<int>::max();
    SEPPIA_TEST_CHECK(!should_continue(b_auto, overflow_step, cur8));

    Timing sub_t{};
    sub_t.configure(false, false);
    sub_t.observe_latency(1, 1, false, 1e-38f);
    sub_t.observe_latency(1, 2, false, 1e-37f);
    DraftBudget b_sub{};
    b_sub.timing = &sub_t;
    b_sub.stops = make_stop_config(SpecMode::auto_pick, 16, 0.05f, 1.05f);
    const RoundState sub_cur{.slots = 1, .width = 1, .exp_tokens = 1.0f, .draft_ms = 0.0f, .is_tree = false};
    const NextStep sub_next{.add_rows = 1, .marginal_prob = 0.1f, .step_prob = 0.5f, .extra_draft_ms = 0.0f, .is_tree = false};
    SEPPIA_TEST_CHECK(!should_continue(b_sub, sub_next, sub_cur));

    for (SpecMode mode : {SpecMode::auto_pick, SpecMode::loopy, SpecMode::fixed}) {
        DraftBudget bm{};
        bm.timing = &t;
        bm.stops = make_stop_config(mode, 64, 0.12f, 1.05f);
        const TreeCut cut = pick_tree_cut(bm, VerifyCaps::tree_greedy, true, 64, 16, 4);
        SEPPIA_TEST_EQ(cut.target_nodes, 64);
        SEPPIA_TEST_EQ(cut.min_node_prob, 0.0f);
        SEPPIA_TEST_EQ(cut.walk_min_cum_prob, 0.0f);
    }

    {
        Timing cas_t{};
        cas_t.configure(false, false);
        cas_t.observe_latency(1, 8, true, 10.0f);
        DraftBudget b_fix{};
        b_fix.timing = &cas_t;
        b_fix.stops = make_stop_config(SpecMode::fixed, 64);
        SEPPIA_TEST_CHECK(!should_try_cascade(b_fix, 0.0f, 4.0f, 8, 16));
        SEPPIA_TEST_CHECK(!should_commit_cascade(b_fix, 4.0f, 4.0f, 8, 16));
        SEPPIA_TEST_CHECK(!should_commit_cascade(b_fix, 4.0f, 3.5f, 8, 16));

        DraftBudget b_cas{};
        b_cas.timing = &cas_t;
        b_cas.stops = make_stop_config(SpecMode::auto_pick, 64, 0.05f, 1.05f);
        SEPPIA_TEST_CHECK(should_try_cascade(b_cas, 0.65f, 4.0f, 8, 16));
        cas_t.observe_latency(1, 16, false, 12.0f);
        cas_t.observe_draft_ms(8, true, 1.0f);
        SEPPIA_TEST_CHECK(should_try_cascade(b_cas, 0.65f, 4.0f, 8, 16));
        SEPPIA_TEST_CHECK(should_commit_cascade(b_cas, 4.0f, 6.0f, 8, 16));
        SEPPIA_TEST_CHECK(!should_commit_cascade(b_cas, 4.0f, 4.05f, 8, 16));

        cas_t.observe_cascade_gain(-5);
        SEPPIA_TEST_EQ(cas_t.cascade_trials[0], 0.0f);
        for (int i = 0; i < 20; ++i) cas_t.observe_cascade_gain(0);
        const float decayed = cas_t.cascade_expected_gain(4.0f);
        SEPPIA_TEST_CHECK(std::isfinite(decayed) && decayed > 0.0f);
        for (int i = 0; i < 8; ++i) cas_t.observe_cascade_gain(5);
        SEPPIA_TEST_CHECK(cas_t.cascade_expected_gain(4.0f) > decayed);
    }

    {
        Timing suf_t{};
        suf_t.configure(false, false);
        suf_t.observe_latency(1, 1, false, 10.0f);
        suf_t.observe_latency(1, 8, false, 10.5f);
        suf_t.observe_latency(1, 16, false, 11.0f);
        suf_t.observe_latency(1, 32, false, 12.0f);
        suf_t.observe_latency(1, 64, false, 14.0f);
        suf_t.observe_latency(1, 128, false, 18.0f);
        suf_t.observe_draft_ms(8, false, 1.5f);

        DraftBudget b_suf{};
        b_suf.timing = &suf_t;
        b_suf.stops = make_stop_config(SpecMode::auto_pick, 128, 0.05f, 1.05f);
        for (int ml : {8, 12}) {
            RoundInput in{};
            in.has_neural = true;
            in.can_wide_verify = true;
            in.max_decode_m = 8;
            in.max_wide_rows = 128;
            in.rem_ctx_tokens = 256;
            in.rem_gen_tokens = 256;
            in.neural_exp_tokens = 2.5f;
            in.suffix_match = SuffixWideMatch{.count = 96, .match_len = ml, .from_corpus = false};
            const RoundPlan rp = pick_round(b_suf, in);
            SEPPIA_TEST_EQ(rp.choice, RoundChoice::suffix_wide);
            SEPPIA_TEST_CHECK(rp.draft_tokens >= 15);
        }

        for (SpecMode mode : {SpecMode::auto_pick, SpecMode::loopy, SpecMode::fixed}) {
            DraftBudget bm{};
            bm.timing = &suf_t;
            bm.stops = make_stop_config(mode, 128, 0.05f, 1.05f);
            RoundInput fast_neural{};
            fast_neural.has_neural = true;
            fast_neural.neural_supports_tree = false;
            fast_neural.can_wide_verify = true;
            fast_neural.max_decode_m = 8;
            fast_neural.max_wide_rows = 128;
            fast_neural.rem_ctx_tokens = 256;
            fast_neural.rem_gen_tokens = 256;
            fast_neural.neural_exp_tokens = 12.0f;
            fast_neural.suffix_match =
                SuffixWideMatch{.count = 6, .match_len = 8, .from_corpus = false};
            SEPPIA_TEST_EQ(pick_round(bm, fast_neural).choice, RoundChoice::neural);
        }
    }

    {
        Timing bw_t{};
        bw_t.configure(false, false);
        bw_t.observe_latency(4, 4, false, 10.0f);
        bw_t.observe_latency(4, 8, false, 16.0f);
        bw_t.observe_latency(4, 12, false, 24.0f);
        bw_t.observe_latency(4, 16, false, 22.0f);
        bw_t.observe_latency(4, 20, false, 15.0f);
        bw_t.observe_latency(4, 24, false, 30.0f);

        const std::array<float, 5> probs{0.85f, 0.75f, 0.70f, 0.65f, 0.60f};
        std::array<SlotDraftCandidate, 4> slots{};
        for (int i = 0; i < 4; ++i) {
            slots[static_cast<std::size_t>(i)] =
                SlotDraftCandidate{i, 5, 5, true, false, probs.data()};
        }
        DraftBudget b_bw{};
        b_bw.timing = &bw_t;
        b_bw.stops = make_stop_config(SpecMode::auto_pick, 24, 0.05f, 1.02f);
        const BatchWindowPlan bp = pick_batch_window(b_bw, slots, 24);
        SEPPIA_TEST_CHECK(bp.use_spec);
        SEPPIA_TEST_EQ(bp.verify_bucket_rows, 20);

        const std::array<float, 4> low_floor_probs{0.20f, 0.20f, 0.02f, 0.02f};
        std::array<SlotDraftCandidate, 2> floor_slots{
            SlotDraftCandidate{0, 4, 4, true, false, low_floor_probs.data()},
            SlotDraftCandidate{1, 4, 4, true, false, low_floor_probs.data()},
        };
        DraftBudget b_loopy{};
        b_loopy.timing = &bw_t;
        b_loopy.stops = make_stop_config(SpecMode::loopy, 16, 0.50f);
        const BatchWindowPlan fp = pick_batch_window(b_loopy, floor_slots, 16);
        SEPPIA_TEST_CHECK(fp.use_spec);
        SEPPIA_TEST_EQ(fp.chosen_drafts[0], k_spec_min_draft_tokens);
        SEPPIA_TEST_EQ(fp.chosen_drafts[1], k_spec_min_draft_tokens);
    }
}

void test_resident_solo_breakeven_cooldown_reprobe_and_no_double_draft() {
    RoundInput in{};
    in.has_neural = true;
    in.neural_supports_tree = false;
    in.can_wide_verify = false;
    in.stochastic = false;
    in.max_decode_m = 4;
    in.max_wide_rows = 4;
    in.rem_ctx_tokens = 256;
    in.rem_gen_tokens = 256;

    {
        Timing mock_t{};
        mock_t.configure(false, false);
        DraftBudget mock_b{};
        mock_b.timing = &mock_t;
        mock_b.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        for (int i = 0; i < 12; ++i) {
            SEPPIA_TEST_EQ(pick_round(mock_b, in).choice, RoundChoice::neural);
            observe_round(mock_b, RoundObs{.slots = 1,
                                           .verify_rows = 4,
                                           .draft_tokens = 3,
                                           .accepted_tokens = 1,
                                           .round_ms = 0.0f,
                                           .verify_ms = 0.0f});
        }
        SEPPIA_TEST_EQ(mock_b.cooldown_rounds, 0);
    }

    {
        Timing bw{};
        bw.configure(false, false);
        bw.observe_latency(1, 1, false, 1.3f);
        DraftBudget b_fast{};
        b_fast.timing = &bw;
        b_fast.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        for (int i = 0; i < 6; ++i) {
            observe_round(b_fast, RoundObs{.slots = 1,
                                           .verify_rows = 8,
                                           .draft_tokens = 7,
                                           .accepted_tokens = 3,
                                           .round_ms = 3.2f,
                                           .verify_ms = 2.8f,
                                           .draft_ms = 0.0f});
        }
        const float overhead_before = bw.extra_overhead_ms;
        for (int i = 0; i < 2; ++i) {
            observe_round(b_fast, RoundObs{.slots = 1,
                                           .verify_rows = 8,
                                           .draft_tokens = 7,
                                           .accepted_tokens = 3,
                                           .round_ms = 12.8f,
                                           .verify_ms = 2.8f,
                                           .draft_ms = 0.0f});
        }
        SEPPIA_TEST_CHECK(bw.extra_overhead_ms < overhead_before * 2.0f);
        SEPPIA_TEST_EQ(b_fast.cooldown_rounds, 0);
        SEPPIA_TEST_EQ(b_fast.breakeven_low_streak, 0);
    }

    Timing res{};
    res.configure(false, false);
    DraftBudget b{};
    b.timing = &res;
    b.reset_slot(SpecMode::auto_pick, 16, 0.05f);

    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 8,
                                  .draft_tokens = 3,
                                  .accepted_tokens = 1,
                                  .round_ms = 10.0f,
                                  .verify_ms = 10.0f,
                                  .draft_ms = 0.0f});
    }
    const RoundPlan deferred_probe = pick_round(b, in);
    SEPPIA_TEST_EQ(deferred_probe.choice, RoundChoice::plain);
    SEPPIA_TEST_CHECK(deferred_probe.commit_neural_only);
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 1,
                              .draft_tokens = 0,
                              .accepted_tokens = 0,
                              .round_ms = 5.0f,
                              .verify_ms = 5.0f});
    SEPPIA_TEST_CHECK(res.latency.is_measured({1, 1, false, false}));

    {
        DraftBudget b_guard = b;
        observe_round(b_guard, RoundObs{.slots = 1,
                                        .verify_rows = 1,
                                        .draft_tokens = 3,
                                        .accepted_tokens = 3,
                                        .round_ms = 20.0f,
                                        .verify_ms = 20.0f,
                                        .draft_ms = 0.0f});
        SEPPIA_TEST_CHECK(std::fabs(res.latency.lookup({1, 1, false, false}) - 5.0f) < 1e-5f);
        SEPPIA_TEST_CHECK(res.latency.lookup({1, 2, false, false}) > 15.0f);
    }

    const int64_t rc_even = res.latency.round_count;
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 1,
                              .round_ms = 10.0f,
                              .verify_ms = 10.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(res.latency.round_count, rc_even + 1);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 0);
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);

    for (int i = 0; i < 6; ++i) {
        res.observe_latency(1, 8, false, 14.0f);
    }
    for (int i = 1; i <= 3; ++i) {
        const int64_t rc_before = res.latency.round_count;
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 8,
                                  .draft_tokens = 3,
                                  .accepted_tokens = 1,
                                  .round_ms = 14.0f,
                                  .verify_ms = 14.0f,
                                  .draft_ms = 0.0f});
        SEPPIA_TEST_EQ(res.latency.round_count, rc_before + 1);
        SEPPIA_TEST_EQ(b.breakeven_low_streak, i);
        SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    }

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 1,
                              .round_ms = 14.0f,
                              .verify_ms = 14.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 64);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 0);

    for (int i = 0; i < 64; ++i) {
        const RoundPlan rp = pick_round(b, in);
        SEPPIA_TEST_EQ(rp.choice, RoundChoice::plain);
        SEPPIA_TEST_CHECK(rp.commit_neural_only);
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 1,
                                  .draft_tokens = 0,
                                  .accepted_tokens = 0,
                                  .round_ms = 5.0f,
                                  .verify_ms = 5.0f});
    }
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(b.reprobe_neural);

    SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 1,
                              .round_ms = 14.0f,
                              .verify_ms = 14.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(!b.reprobe_neural);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 2);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 1,
                              .round_ms = 14.0f,
                              .verify_ms = 14.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 3);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 1,
                              .round_ms = 14.0f,
                              .verify_ms = 14.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 64);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 0);

    for (int i = 0; i < 64; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 1,
                                  .draft_tokens = 0,
                                  .accepted_tokens = 0,
                                  .round_ms = 5.0f,
                                  .verify_ms = 5.0f});
    }
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(b.reprobe_neural);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 0,
                              .round_ms = 14.0f,
                              .verify_ms = 14.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 64);

    for (int i = 0; i < 64; ++i) {
        observe_round(b, RoundObs{.slots = 1,
                                  .verify_rows = 1,
                                  .draft_tokens = 0,
                                  .accepted_tokens = 0,
                                  .round_ms = 5.0f,
                                  .verify_ms = 5.0f});
    }
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(b.reprobe_neural);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 3,
                              .accepted_tokens = 2,
                              .round_ms = 8.0f,
                              .verify_ms = 8.0f,
                              .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(!b.reprobe_neural);
    SEPPIA_TEST_EQ(pick_round(b, in).choice, RoundChoice::neural);
}

void test_batch_window_c1_and_c2_offloaded_step_up() {
    const std::array<float, 6> hi_p{0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f};
    const std::array<SlotDraftCandidate, 1> s1{
        SlotDraftCandidate{0, 6, 6, true, false, hi_p.data()},
    };
    for (bool offloaded : {false, true}) {
        Timing t{};
        t.configure(offloaded, offloaded);
        DraftBudget b{};
        b.timing = &t;
        b.stops = make_stop_config(SpecMode::auto_pick, 32, 0.05f, 1.02f);

        SEPPIA_TEST_CHECK(!pick_batch_window(b, s1, 32).use_spec);
        t.observe_latency(1, 1, false, 6.0f);
        const BatchWindowPlan warm = pick_batch_window(b, s1, 32);
        SEPPIA_TEST_CHECK(warm.use_spec);
        SEPPIA_TEST_CHECK(warm.chosen_drafts[0] >= 1);
    }

    Timing off2{};
    off2.configure(true, true);
    DraftBudget b2{};
    b2.timing = &off2;
    b2.stops = make_stop_config(SpecMode::auto_pick, 32, 0.05f, 1.02f);
    const std::array<SlotDraftCandidate, 2> s2{
        SlotDraftCandidate{0, 6, 6, true, false, hi_p.data()},
        SlotDraftCandidate{1, 6, 6, true, false, hi_p.data()},
    };
    SEPPIA_TEST_CHECK(!pick_batch_window(b2, s2, 32).use_spec);

    off2.observe_latency(2, 2, false, 10.0f);
    const BatchWindowPlan step1 = pick_batch_window(b2, s2, 32);
    SEPPIA_TEST_CHECK(step1.use_spec);
    SEPPIA_TEST_EQ(step1.verify_bucket_rows, 4);

    off2.observe_latency(2, 4, false, 11.0f);
    const BatchWindowPlan step2 = pick_batch_window(b2, s2, 32);
    SEPPIA_TEST_CHECK(step2.use_spec);
    SEPPIA_TEST_EQ(step2.verify_bucket_rows, 6);

    off2.observe_latency(2, 6, false, 11.5f);
    const BatchWindowPlan step3 = pick_batch_window(b2, s2, 32);
    SEPPIA_TEST_CHECK(step3.use_spec);
    SEPPIA_TEST_EQ(step3.verify_bucket_rows, 8);

    {
        Timing res4{};
        res4.configure(true, false);
        res4.observe_latency(4, 4, false, 12.8f);
        res4.observe_latency(4, 8, false, 22.0f);
        res4.observe_latency(4, 12, false, 24.5f);
        DraftBudget b4{};
        b4.timing = &res4;
        b4.stops = make_stop_config(SpecMode::auto_pick, 16, 0.05f, 1.05f);
        const std::array<float, 2> mtp_p{0.70f, 0.40f};
        std::array<SlotDraftCandidate, 4> s4{};
        for (int i = 0; i < 4; ++i) {
            s4[static_cast<std::size_t>(i)] =
                SlotDraftCandidate{i, 2, 2, true, false, mtp_p.data()};
        }
        const BatchWindowPlan plan4 = pick_batch_window(b4, s4, 16, 4);
        SEPPIA_TEST_CHECK(plan4.use_spec);
        SEPPIA_TEST_EQ(plan4.verify_bucket_rows, 12);
    }
}

void test_batch_tree_warm_graph_closure_no_rows12_slots4() {
    const CanonicalBatchTreeWidths c3 = canonical_batch_tree_widths(3, 32, 8);
    SEPPIA_TEST_CHECK(c3.count >= 2);
    for (int i = 0; i < c3.count; ++i) {
        SEPPIA_TEST_CHECK(c3.widths[static_cast<std::size_t>(i)] >= 5);
        SEPPIA_TEST_CHECK(c3.buckets[static_cast<std::size_t>(i)] >= 16);
    }
    SEPPIA_TEST_EQ(canonical_batch_tree_widths(3, 12, 8).count, 0);

    Timing t{};
    t.configure(false, false);
    t.observe_latency(4, 4, false, 10.0f);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(3, 4), 0);
    const int k3 = t.pick_batch_tree_nodes(3, 8);
    SEPPIA_TEST_CHECK(k3 >= 5);
    SEPPIA_TEST_CHECK(mem::pick_verify_bucket_rows(3 * k3) >= 16);

    const mem::WarmGraphPlan wplan{
        .flags = mem::k_warm_graphs_enabled | mem::k_warm_pool_ready | mem::k_warm_record_taps |
                 mem::k_warm_trees | mem::k_warm_fast_head | mem::k_warm_topk_verify,
        .max_slots = 4,
        .max_verify_rows = 32,
        .max_decode_m = 8,
    };
    const std::array<int, 3> slot_buckets{1, 2, 4};
    std::vector<std::pair<int, int>> warmed_trees;
    auto record_warm = [&](const mem::WarmBatch& wb) {
        if (wb.use_tree) warmed_trees.emplace_back(wb.slots, wb.rows);
    };
    mem::for_each_warm_graph(wplan, slot_buckets, mem::k_verify_bucket_rows, record_warm);
    for (int active : {2, 3, 4}) {
        const int sb = mem::pick_slot_bucket(active, 4);
        const CanonicalBatchTreeWidths cw = canonical_batch_tree_widths(active, 32, 8);
        for (int i = 0; i < cw.count; ++i) {
            const int rows = cw.buckets[static_cast<std::size_t>(i)];
            const bool found =
                std::find(warmed_trees.begin(), warmed_trees.end(), std::pair<int, int>{sb, rows}) !=
                warmed_trees.end();
            SEPPIA_TEST_CHECK(found);
        }
    }
}

void test_linear_walk_tree_cut_no_tree_cap_and_draft_cost() {
    Timing t{};
    t.configure(false, false);
    for (int i = 0; i < 4; ++i) {
        t.observe_latency(1, 1, false, 5.0f);
        t.observe_latency(1, 2, false, 5.5f);
        t.observe_latency(1, 8, false, 7.0f);
    }
    t.observe_draft_ms(8, false, 8.0f);

    DraftBudget b{};
    b.timing = &t;
    b.stops = make_stop_config(SpecMode::auto_pick, 64, 0.05f, 1.05f);

    const TreeCut lin = pick_tree_cut(b, VerifyCaps::none, false, 64);
    SEPPIA_TEST_EQ(lin.target_nodes, 0);
    SEPPIA_TEST_EQ(lin.alt_nodes, 0);
    SEPPIA_TEST_EQ(lin.temperature, 0.0f);
    SEPPIA_TEST_CHECK(lin.walk_step_cost >= 0.01f && lin.walk_step_cost <= 0.50f);
    SEPPIA_TEST_CHECK(lin.walk_c0 >= 0.10f && lin.walk_c0 < 0.50f);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (float bad_d : {qnan, -1.0f}) {
        Timing bad_t = t;
        bad_t.draft_pass_ms = bad_d;
        DraftBudget bad_b = b;
        bad_b.timing = &bad_t;
        const TreeCut safe_cut = pick_tree_cut(bad_b, VerifyCaps::none, false, 64);
        SEPPIA_TEST_EQ(safe_cut.target_nodes, 0);
        SEPPIA_TEST_CHECK(std::isfinite(safe_cut.walk_step_cost) &&
                          safe_cut.walk_step_cost >= 0.01f && safe_cut.walk_step_cost <= 0.50f);
        SEPPIA_TEST_CHECK(std::isfinite(safe_cut.walk_c0) && safe_cut.walk_c0 >= 0.10f &&
                          safe_cut.walk_c0 <= 0.99f);
    }

    DraftBudget cool = b;
    cool.cooldown_rounds = 3;
    const TreeCut cool_cut = pick_tree_cut(cool, VerifyCaps::none, false, 64);
    SEPPIA_TEST_EQ(cool_cut.target_nodes, 0);
    SEPPIA_TEST_EQ(cool_cut.walk_step_cost, 0.0f);
    SEPPIA_TEST_EQ(cool_cut.walk_c0, 0.0f);
}

void test_reset_slot_clears_breakeven_and_cooldown_state() {
    DraftBudget b{};
    b.cooldown_rounds = 16;
    b.reprobe_neural = true;
    b.breakeven_low_streak = 2;
    b.neural_accept_ema = 0.25f;
    b.low_accept_streak = 6;
    b.spec_rounds = 12;

    b.reset_slot(SpecMode::auto_pick, 64, 0.05f);
    SEPPIA_TEST_EQ(b.cooldown_rounds, 0);
    SEPPIA_TEST_CHECK(!b.reprobe_neural);
    SEPPIA_TEST_EQ(b.breakeven_low_streak, 0);
    SEPPIA_TEST_CHECK(std::fabs(b.neural_accept_ema - 1.5f) < 1e-5f);
    SEPPIA_TEST_EQ(b.low_accept_streak, 0);
    SEPPIA_TEST_EQ(b.spec_rounds, 0);
}

void test_concurrent_tsan() {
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
                Timing local{};
                local.configure((t % 2) != 0, false);
                DraftBudget budget{};
                budget.timing = &local;
                budget.stops = make_stop_config(SpecMode::auto_pick, 64);
                for (int r = 0; r < 64; ++r) {
                    const TreeCut cut = pick_tree_cut(budget, VerifyCaps::tree_greedy,
                                                      (t % 3) == 0, 32, 5, 4);
                    SEPPIA_TEST_CHECK(cut.target_nodes >= 4 && cut.target_nodes <= 32);
                    observe_round(budget, RoundObs{.slots = 1,
                                                   .verify_rows = cut.target_nodes,
                                                   .draft_tokens = cut.target_nodes - 1,
                                                   .accepted_tokens = 2,
                                                   .verify_ms = 10.0f});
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

void test_loopy_breakeven_vs_fixed_mode() {
    RoundInput in{};
    in.has_neural = true;
    in.max_decode_m = 4;
    in.rem_ctx_tokens = 256;
    in.rem_gen_tokens = 256;

    Timing t_loopy{};
    t_loopy.configure(true, true);
    DraftBudget b_loopy{};
    b_loopy.timing = &t_loopy;
    b_loopy.stops = make_stop_config(SpecMode::loopy, 32, 0.05f);

    const RoundPlan cold = pick_round(b_loopy, in);
    SEPPIA_TEST_EQ(cold.choice, RoundChoice::plain);
    SEPPIA_TEST_CHECK(cold.commit_neural_only);
    observe_round(b_loopy, RoundObs{.slots = 1,
                                    .verify_rows = 1,
                                    .draft_tokens = 0,
                                    .accepted_tokens = 0,
                                    .round_ms = 10.0f,
                                    .verify_ms = 10.0f,
                                    .kind = RoundKind::plain});
    SEPPIA_TEST_EQ(pick_round(b_loopy, in).choice, RoundChoice::neural);

    for (int r = 0; r < 6; ++r) {
        observe_round(b_loopy, RoundObs{.slots = 1,
                                        .verify_rows = 4,
                                        .draft_tokens = 3,
                                        .accepted_tokens = 1,
                                        .round_ms = 35.0f,
                                        .verify_ms = 32.0f,
                                        .draft_ms = 3.0f,
                                        .kind = RoundKind::neural_linear});
    }
    SEPPIA_TEST_CHECK(b_loopy.cooldown_rounds > 0);
    SEPPIA_TEST_EQ(pick_round(b_loopy, in).choice, RoundChoice::plain);
    while (b_loopy.cooldown_rounds > 0) {
        observe_round(b_loopy, RoundObs{.slots = 1,
                                        .verify_rows = 1,
                                        .draft_tokens = 0,
                                        .accepted_tokens = 0,
                                        .round_ms = 10.0f,
                                        .verify_ms = 10.0f,
                                        .kind = RoundKind::plain});
    }
    SEPPIA_TEST_CHECK(b_loopy.reprobe_neural);
    SEPPIA_TEST_EQ(pick_round(b_loopy, in).choice, RoundChoice::neural);
    observe_round(b_loopy, RoundObs{.slots = 1,
                                    .verify_rows = 4,
                                    .draft_tokens = 3,
                                    .accepted_tokens = 3,
                                    .round_ms = 22.0f,
                                    .verify_ms = 20.0f,
                                    .draft_ms = 2.0f,
                                    .kind = RoundKind::neural_linear});
    SEPPIA_TEST_EQ(b_loopy.cooldown_rounds, 0);

    Timing t_fixed{};
    t_fixed.configure(true, true);
    DraftBudget b_fixed{};
    b_fixed.timing = &t_fixed;
    b_fixed.stops = make_stop_config(SpecMode::fixed, 32, 0.99f, 5.0f);
    SEPPIA_TEST_EQ(pick_round(b_fixed, in).choice, RoundChoice::neural);
    t_fixed.observe_latency(1, 1, false, 10.0f);
    for (int r = 0; r < 10; ++r) {
        observe_round(b_fixed, RoundObs{.slots = 1,
                                        .verify_rows = 4,
                                        .draft_tokens = 3,
                                        .accepted_tokens = 1,
                                        .round_ms = 40.0f,
                                        .verify_ms = 36.0f,
                                        .draft_ms = 4.0f,
                                        .kind = RoundKind::neural_linear});
    }
    SEPPIA_TEST_EQ(b_fixed.cooldown_rounds, 0);
}

void test_timing_greedy_stochastic_isolation_and_reset() {
    Timing t{};
    t.configure(false, false);
    const std::array<float, 2> high_p{0.92f, 0.92f};
    const std::array<float, 2> mixed_p{0.55f, 0.92f};

    for (int i = 0; i < 16; ++i) {
        t.observe_chain(high_p, 2, 1.0f, false);
        t.observe_chain(high_p, 0, 1.0f, true);
        t.observe_chain(mixed_p, 1, 1.0f, true);
    }
    SEPPIA_TEST_CHECK(t.chain_chance_rate(0, 0.92f, false) > 0.85f);
    SEPPIA_TEST_CHECK(t.chain_chance_rate(0, 0.92f, true) < 0.45f);
    SEPPIA_TEST_CHECK(t.best_chained_rate(false) > t.best_chained_rate(true));

    t.observe_latency(4, 4, false, 10.0f);
    t.observe_latency(4, 16, true, 12.0f);
    t.observe_latency(4, 32, true, 24.0f);
    for (int i = 0; i < 6; ++i) {
        t.observe_batch_tree_accept(4, 0.5f, false);
        t.observe_batch_tree_accept(8, 6.0f, false);
        t.observe_batch_tree_accept(4, 2.5f, true);
        t.observe_batch_tree_accept(8, 2.5f, true);
    }
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 8);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, true), 4);

    for (int i = 0; i < 10; ++i) {
        t.observe_cascade_gain(6, false);
        t.observe_cascade_gain(0, true);
    }
    SEPPIA_TEST_CHECK(t.cascade_expected_gain(4.0f, false) >
                      t.cascade_expected_gain(4.0f, true) + 2.0f);

    t.reset();
    SEPPIA_TEST_CHECK(std::fabs(t.chain_chance_rate(0, 0.92f, false) -
                                t.chain_chance_rate(0, 0.92f, true)) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(t.cascade_expected_gain(4.0f, false) -
                                t.cascade_expected_gain(4.0f, true)) < 1e-6f);
    SEPPIA_TEST_EQ(t.tree_accept_samples[0][0], 0.0f);
    SEPPIA_TEST_EQ(t.tree_accept_samples[1][0], 0.0f);
}

void test_round_kind_draft_delivery_and_constrain_round() {
    Timing t{};
    t.configure(false, false);
    DraftBudget b{};
    b.timing = &t;
    b.reset_slot(SpecMode::auto_pick, 128, 0.05f);
    b.wide_suffix_cap = 63;

    const float ema_before = b.neural_accept_ema;
    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 8,
                              .draft_tokens = 7,
                              .accepted_tokens = 7,
                              .round_ms = 10.0f,
                              .verify_ms = 10.0f,
                              .kind = RoundKind::suffix_short});
    SEPPIA_TEST_CHECK(std::fabs(b.neural_accept_ema - ema_before) < 1e-6f);
    SEPPIA_TEST_EQ(b.wide_suffix_cap, 63);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 16,
                              .draft_tokens = 15,
                              .accepted_tokens = 4,
                              .round_ms = 14.0f,
                              .verify_ms = 13.0f,
                              .kind = RoundKind::neural_tree});
    SEPPIA_TEST_CHECK(t.latency.is_measured({1, 16, true, false}));
    SEPPIA_TEST_CHECK(!t.latency.is_measured({1, 16, false, false}));

    SEPPIA_TEST_CHECK(DraftDelivery::host != DraftDelivery::device_handoff);
    SEPPIA_TEST_CHECK(DraftDelivery::device_handoff != DraftDelivery::device_overlap);
    struct ToggleConstraint final : TokenConstraint {
        bool active = false;
        bool is_active() const noexcept override { return active; }
        bool fill_bitmask(uint32_t*, int) override { return true; }
        bool try_accept(int32_t) override { return true; }
        void accept(int32_t) override {}
        int checkpoint() const override { return 0; }
        void rollback_to(int) override {}
        void commit() override {}
    };
    ToggleConstraint tc{};
    VerifyStepRequest req{};
    SEPPIA_TEST_CHECK(!req.constrain_round());
    req.constraint = &tc;
    SEPPIA_TEST_CHECK(!req.constrain_round());
    tc.active = true;
    SEPPIA_TEST_CHECK(req.constrain_round());
    tc.active = false;
    SEPPIA_TEST_CHECK(!req.constrain_round());
}

void test_solo_breakeven_unbiased_ema_and_resident_probe() {
    const RoundInput in{
        .has_neural = true,
        .max_decode_m = 16,
        .rem_ctx_tokens = 512,
        .rem_gen_tokens = 128,
    };

    Timing timing{};
    timing.configure(false, false);
    DraftBudget budget{};
    budget.timing = &timing;
    budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);

    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_EQ(pick_round(budget, in).choice, RoundChoice::neural);
        observe_round(budget, RoundObs{.slots = 1,
                                       .verify_rows = 16,
                                       .draft_tokens = 15,
                                       .accepted_tokens = 4,
                                       .round_ms = 27.0f,
                                       .verify_ms = 27.0f,
                                       .draft_ms = 0.0f});
    }
    SEPPIA_TEST_CHECK(budget.neural_accept_ema > 3.5f);
    SEPPIA_TEST_EQ(pick_round(budget, in).choice, RoundChoice::plain);

    observe_round(budget, RoundObs{.slots = 1,
                                   .verify_rows = 1,
                                   .draft_tokens = 0,
                                   .accepted_tokens = 0,
                                   .round_ms = 0.0f,
                                   .verify_ms = 0.0f,
                                   .kind = RoundKind::plain});
    SEPPIA_TEST_CHECK(!timing.latency.is_measured({1, 1, false, false}));
    SEPPIA_TEST_EQ(pick_round(budget, in).choice, RoundChoice::plain);

    observe_round(budget, RoundObs{.slots = 1,
                                   .verify_rows = 1,
                                   .draft_tokens = 0,
                                   .accepted_tokens = 0,
                                   .round_ms = 5.0f,
                                   .verify_ms = 5.0f,
                                   .kind = RoundKind::plain});
    SEPPIA_TEST_CHECK(timing.latency.is_measured({1, 1, false, false}));

    for (int i = 0; i < 2; ++i) {
        observe_round(budget, RoundObs{.slots = 1,
                                       .verify_rows = 16,
                                       .draft_tokens = 15,
                                       .accepted_tokens = 4,
                                       .round_ms = 27.0f,
                                       .verify_ms = 27.0f,
                                       .draft_ms = 0.0f});
    }
    SEPPIA_TEST_EQ(budget.breakeven_low_streak, 2);

    observe_round(budget, RoundObs{.slots = 1,
                                   .verify_rows = 16,
                                   .draft_tokens = 15,
                                   .accepted_tokens = 4,
                                   .round_ms = 24.4f,
                                   .verify_ms = 24.4f,
                                   .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(budget.breakeven_low_streak, 3);
    SEPPIA_TEST_EQ(budget.cooldown_rounds, 0);

    observe_round(budget, RoundObs{.slots = 1,
                                   .verify_rows = 16,
                                   .draft_tokens = 15,
                                   .accepted_tokens = 4,
                                   .round_ms = 27.0f,
                                   .verify_ms = 27.0f,
                                   .draft_ms = 0.0f});
    SEPPIA_TEST_EQ(budget.cooldown_rounds, 64);
    SEPPIA_TEST_EQ(budget.breakeven_low_streak, 0);

    LatencyTable drop_tbl{};
    for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(drop_tbl.observe({1, 4, false, true}, 50.0f));
    SEPPIA_TEST_CHECK(drop_tbl.observe({1, 4, false, true}, 8.0f));
    SEPPIA_TEST_CHECK(drop_tbl.observe({1, 4, false, true}, 8.0f));
    SEPPIA_TEST_CHECK(drop_tbl.lookup({1, 4, false, true}) < 15.0f);

    auto run_breakeven_case = [](float verify_ms, bool stochastic, int rounds) {
        Timing timing{};
        timing.configure(false, false);
        timing.observe_latency(1, 1, false, 5.0f);
        DraftBudget budget{};
        budget.timing = &timing;
        budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        for (int i = 0; i < rounds; ++i) {
            observe_round(budget, RoundObs{.slots = 1,
                                           .verify_rows = 16,
                                           .draft_tokens = 15,
                                           .accepted_tokens = 4,
                                           .round_ms = verify_ms,
                                           .verify_ms = verify_ms,
                                           .stochastic = stochastic});
        }
        return budget;
    };
    SEPPIA_TEST_EQ(run_breakeven_case(25.8f, false, 6).cooldown_rounds, 16);
    SEPPIA_TEST_EQ(run_breakeven_case(29.5f, false, 6).cooldown_rounds, 64);
    const DraftBudget sto_budget = run_breakeven_case(25.8f, true, 12);
    SEPPIA_TEST_EQ(sto_budget.breakeven_low_streak, 0);
    SEPPIA_TEST_EQ(sto_budget.cooldown_rounds, 0);
}

struct TrajectoryStats {
    double tps = 0.0;
    int spec_rounds = 0;
    int cooldowns = 0;
    int first_cooldown = -1;
    int width_flips = 0;
};

uint64_t next_u64(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float unit_f32(uint64_t& state) noexcept {
    return static_cast<float>(next_u64(state) >> 40) * (1.0f / 16777216.0f);
}

float jitter_ms(float base_ms, float frac, uint64_t& state) noexcept {
    const float signed_u = 2.0f * unit_f32(state) - 1.0f;
    return base_ms * (1.0f + frac * signed_u);
}

int sample_cdf(std::span<const float> weights, uint64_t& state) noexcept {
    const float u = unit_f32(state);
    float acc = 0.0f;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        acc += weights[i];
        if (u < acc) return static_cast<int>(i);
    }
    return static_cast<int>(weights.size()) - 1;
}

template <class AcceptFn>
TrajectoryStats run_solo_trajectory(DraftBudget& budget, const RoundInput& input, int rounds,
                                    float plain_ms, float verify_ms, float draft_ms,
                                    int verify_rows, RoundKind spec_kind, float jitter_frac,
                                    int spike_period, float spike_mult, uint64_t& rng,
                                    AcceptFn&& draw_accept) {
    TrajectoryStats out{};
    double total_tokens = 0.0;
    double total_ms = 0.0;
    bool prev_was_plain = false;
    bool was_in_cooldown = budget.cooldown_rounds > 0;

    for (int r = 0; r < rounds; ++r) {
        const RoundPlan plan = pick_round(budget, input);
        const bool is_spike = (spike_period > 0) && ((r + 1) % spike_period == 0);
        const float spike = is_spike ? spike_mult : 1.0f;

        if (plan.choice == RoundChoice::plain) {
            const float step_ms = jitter_ms(plain_ms, jitter_frac, rng) * spike;
            const float obs_ms = prev_was_plain ? step_ms : 0.0f;
            observe_round(budget, RoundObs{.slots = 1,
                                           .verify_rows = 1,
                                           .draft_tokens = 0,
                                           .accepted_tokens = 0,
                                           .round_ms = obs_ms,
                                           .verify_ms = obs_ms,
                                           .kind = RoundKind::plain,
                                           .stochastic = input.stochastic});
            prev_was_plain = true;
            total_tokens += 1.0;
            total_ms += static_cast<double>(step_ms);
        } else {
            const int draft_tokens = std::max(1, plan.draft_tokens);
            const int accepted = std::clamp(draw_accept(r, plan, rng), 0, draft_tokens);
            const float v_ms = jitter_ms(verify_ms, jitter_frac, rng) * spike;
            const float d_ms =
                (plan.choice == RoundChoice::suffix_wide || plan.choice == RoundChoice::suffix_short)
                    ? 0.0f
                    : jitter_ms(draft_ms, jitter_frac, rng);
            const float step_ms = v_ms + d_ms;
            const RoundKind kind = (plan.choice == RoundChoice::suffix_wide)
                                       ? RoundKind::suffix_wide
                                       : ((plan.choice == RoundChoice::suffix_short)
                                              ? RoundKind::suffix_short
                                              : spec_kind);
            const int obs_rows = (plan.choice == RoundChoice::neural) ? verify_rows : plan.verify_rows;
            observe_round(budget, RoundObs{.slots = 1,
                                           .verify_rows = obs_rows,
                                           .draft_tokens = draft_tokens,
                                           .accepted_tokens = accepted,
                                           .round_ms = step_ms,
                                           .verify_ms = v_ms,
                                           .draft_ms = d_ms,
                                           .kind = kind,
                                           .stochastic = input.stochastic});
            prev_was_plain = false;
            ++out.spec_rounds;
            total_tokens += static_cast<double>(1 + accepted);
            total_ms += static_cast<double>(step_ms);
        }

        const bool in_cooldown = budget.cooldown_rounds > 0;
        if (in_cooldown && !was_in_cooldown) {
            ++out.cooldowns;
            if (out.first_cooldown < 0) out.first_cooldown = r;
        }
        was_in_cooldown = in_cooldown;
    }

    out.tps = total_ms > 0.0 ? (1000.0 * total_tokens / total_ms) : 0.0;
    return out;
}

void test_traj_marginal_loser_converges() {
    {
        Timing timing{};
        timing.configure(true, true);
        DraftBudget budget{};
        budget.timing = &timing;
        budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        const RoundInput input{
            .has_neural = true,
            .max_decode_m = 8,
            .rem_ctx_tokens = 4096,
            .rem_gen_tokens = 1024,
        };
        uint64_t rng = 0x1111222233334444ULL;
        const std::array<float, 4> acc_cdf{0.15f, 0.35f, 0.35f, 0.15f};
        const TrajectoryStats stats = run_solo_trajectory(
            budget, input, 200, 5.05f, 12.8f, 1.5f, 8, RoundKind::neural_linear, 0.08f, 23, 1.40f,
            rng, [&](int, const RoundPlan&, uint64_t& s) { return sample_cdf(acc_cdf, s); });
        const double spiked_plain_ms = 5.05 * (1.0 + 0.40 * static_cast<double>(200 / 23) / 200.0);
        const double plain_tps = 1000.0 / spiked_plain_ms;
        SEPPIA_TEST_CHECK(stats.tps >= 0.95 * plain_tps);
        SEPPIA_TEST_CHECK(stats.spec_rounds <= 50);
        SEPPIA_TEST_CHECK(stats.first_cooldown >= 0 && stats.first_cooldown <= 16);
    }

    {
        Timing timing{};
        timing.configure(false, false);
        DraftBudget budget{};
        budget.timing = &timing;
        budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        const RoundInput input{
            .has_neural = true,
            .neural_supports_tree = true,
            .max_decode_m = 16,
            .rem_ctx_tokens = 4096,
            .rem_gen_tokens = 1024,
        };
        uint64_t rng = 0x5555666677778888ULL;
        const std::array<float, 5> acc_cdf{0.0f, 0.0f, 0.15f, 0.60f, 0.25f};
        const TrajectoryStats stats = run_solo_trajectory(
            budget, input, 200, 5.05f, 22.0f, 1.5f, 16, RoundKind::neural_tree, 0.08f, 23, 1.40f,
            rng, [&](int, const RoundPlan&, uint64_t& s) { return sample_cdf(acc_cdf, s); });
        const double spiked_plain_ms = 5.05 * (1.0 + 0.40 * static_cast<double>(200 / 23) / 200.0);
        const double plain_tps = 1000.0 / spiked_plain_ms;
        SEPPIA_TEST_CHECK(stats.tps >= 0.95 * plain_tps);
        SEPPIA_TEST_CHECK(stats.spec_rounds <= 50);
        SEPPIA_TEST_CHECK(stats.first_cooldown >= 0 && stats.first_cooldown <= 16);
    }

    {
        Timing timing{};
        timing.configure(false, false);
        DraftBudget budget{};
        budget.timing = &timing;
        budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        const RoundInput input{
            .has_neural = true,
            .max_decode_m = 8,
            .rem_ctx_tokens = 4096,
            .rem_gen_tokens = 1024,
        };
        uint64_t rng = 0x1111222233334444ULL;
        const std::array<float, 4> acc_cdf{0.15f, 0.35f, 0.35f, 0.15f};
        bool injected_reprobe_spike = false;
        const TrajectoryStats stats = run_solo_trajectory(
            budget, input, 200, 5.05f, 12.8f, 1.5f, 8, RoundKind::neural_linear, 0.08f, 23, 1.40f,
            rng, [&](int, const RoundPlan&, uint64_t& s) {
                if (budget.reprobe_neural && !injected_reprobe_spike) {
                    injected_reprobe_spike = true;
                    return 5;
                }
                return sample_cdf(acc_cdf, s);
            });
        const double spiked_plain_ms = 5.05 * (1.0 + 0.40 * static_cast<double>(200 / 23) / 200.0);
        const double plain_tps = 1000.0 / spiked_plain_ms;
        SEPPIA_TEST_CHECK(injected_reprobe_spike);
        SEPPIA_TEST_CHECK(stats.tps >= 0.95 * plain_tps);
        SEPPIA_TEST_CHECK(stats.spec_rounds <= 55);
        SEPPIA_TEST_CHECK(stats.first_cooldown >= 0 && stats.first_cooldown <= 16);
    }
}

void test_traj_noisy_winning_t06_no_false_cooldown() {
    Timing timing{};
    timing.configure(false, false);
    DraftBudget budget{};
    budget.timing = &timing;
    budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
    const RoundInput input{
        .has_neural = true,
        .neural_supports_tree = true,
        .stochastic = true,
        .max_decode_m = 8,
        .rem_ctx_tokens = 4096,
        .rem_gen_tokens = 1024,
    };
    const std::array<float, 6> bimodal_cdf{0.28f, 0.10f, 0.12f, 0.18f, 0.16f, 0.16f};
    uint64_t rng = 0x9999aaaabbbbccccULL;
    const TrajectoryStats stats = run_solo_trajectory(
        budget, input, 200, 5.0f, 9.5f, 1.5f, 8, RoundKind::neural_tree, 0.08f, 0, 1.0f, rng,
        [&](int, const RoundPlan&, uint64_t& s) { return sample_cdf(bimodal_cdf, s); });
    const double oracle_spec_tps = 1000.0 * (1.0 + 2.32) / (9.5 + 1.5);
    SEPPIA_TEST_CHECK(stats.tps >= 0.93 * oracle_spec_tps);
    SEPPIA_TEST_CHECK(stats.cooldowns <= 1);
    SEPPIA_TEST_CHECK(200 - stats.spec_rounds <= 16);

    {
        Timing mtp_timing{};
        mtp_timing.configure(true, false);
        DraftBudget mtp_budget{};
        mtp_budget.timing = &mtp_timing;
        mtp_budget.reset_slot(SpecMode::auto_pick, 8, 0.05f);
        const RoundInput mtp_input{
            .has_neural = true,
            .neural_supports_tree = false,
            .stochastic = true,
            .max_decode_m = 5,
            .rem_ctx_tokens = 4096,
            .rem_gen_tokens = 1024,
        };
        const std::array<float, 5> mtp_cdf{0.35f, 0.25f, 0.20f, 0.12f, 0.08f};
        uint64_t mtp_rng = 0x1020304050607005ULL;
        const TrajectoryStats mtp_stats = run_solo_trajectory(
            mtp_budget, mtp_input, 200, 7.27f, 11.5f, 3.5f, 5, RoundKind::neural_linear, 0.08f, 0,
            1.0f, mtp_rng, [&](int, const RoundPlan&, uint64_t& s) { return sample_cdf(mtp_cdf, s); });
        const double mtp_oracle_tps = 1000.0 * (1.0 + 1.33) / (11.5 + 3.5);
        SEPPIA_TEST_EQ(mtp_stats.cooldowns, 0);
        SEPPIA_TEST_CHECK(mtp_stats.tps >= 0.96 * mtp_oracle_tps);
    }

    {
        Timing reprobe_timing{};
        reprobe_timing.configure(false, false);
        reprobe_timing.observe_latency(1, 1, false, 5.0f);
        reprobe_timing.observe_latency(1, 8, true, 12.0f);

        DraftBudget sampled_budget{};
        sampled_budget.timing = &reprobe_timing;
        sampled_budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        sampled_budget.spec_rounds = 10;
        sampled_budget.neural_accept_ema = 1.0f;
        sampled_budget.reprobe_neural = true;
        observe_round(sampled_budget, RoundObs{.slots = 1,
                                               .verify_rows = 8,
                                               .draft_tokens = 7,
                                               .accepted_tokens = 0,
                                               .round_ms = 12.0f,
                                               .verify_ms = 12.0f,
                                               .kind = RoundKind::neural_tree,
                                               .stochastic = true});
        SEPPIA_TEST_EQ(sampled_budget.cooldown_rounds, 0);
        SEPPIA_TEST_EQ(sampled_budget.breakeven_low_streak, 4);

        DraftBudget greedy_budget{};
        greedy_budget.timing = &reprobe_timing;
        greedy_budget.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        greedy_budget.spec_rounds = 10;
        greedy_budget.neural_accept_ema = 1.0f;
        greedy_budget.reprobe_neural = true;
        observe_round(greedy_budget, RoundObs{.slots = 1,
                                              .verify_rows = 8,
                                              .draft_tokens = 7,
                                              .accepted_tokens = 0,
                                              .round_ms = 12.0f,
                                              .verify_ms = 12.0f,
                                              .kind = RoundKind::neural_tree,
                                              .stochastic = false});
        SEPPIA_TEST_EQ(greedy_budget.cooldown_rounds, 64);
    }
}

void test_traj_batch_c4_stability_and_tree_width() {
    {
        Timing timing{};
        timing.configure(true, false);
        timing.observe_latency(4, 4, false, 10.0f);
        uint64_t rng = 0x13572468ace01357ULL;
        const std::array<float, 4> acc4_cdf{0.25f, 0.35f, 0.35f, 0.05f};
        const std::array<float, 6> acc8_cdf{0.25f, 0.10f, 0.15f, 0.15f, 0.20f, 0.15f};

        double total_tokens = 0.0;
        double total_ms = 0.0;
        int cooldowns = 0;
        bool was_paused = false;
        int width8_after_warmup = 0;
        int width_flips = 0;
        int prev_width = 0;

        for (int r = 0; r < 200; ++r) {
            const int nodes = timing.pick_batch_tree_nodes(4, 8, true);
            const bool is_spike = ((r + 1) % 19 == 0);
            const float spike = is_spike ? 1.50f : 1.0f;
            if (nodes == 0) {
                const float ms = jitter_ms(10.0f, 0.08f, rng) * spike;
                timing.observe_latency(4, 4, false, ms);
                timing.observe_batch_round(4, 4, false, ms);
                total_tokens += 4.0;
                total_ms += static_cast<double>(ms);
            } else {
                if (r >= 12) {
                    if (nodes == 8) ++width8_after_warmup;
                    if (prev_width != 0 && prev_width != nodes) ++width_flips;
                    prev_width = nodes;
                }
                const int bucket = (nodes == 4) ? 16 : 32;
                const float base_ms = (nodes == 4) ? 12.5f : 15.0f;
                const float ms = jitter_ms(base_ms, 0.08f, rng) * spike;
                int sum_acc = 0;
                for (int s = 0; s < 4; ++s) {
                    sum_acc += (nodes == 4) ? sample_cdf(acc4_cdf, rng) : sample_cdf(acc8_cdf, rng);
                }
                const float mean_acc = static_cast<float>(sum_acc) / 4.0f;
                timing.observe_latency(4, bucket, true, ms);
                timing.observe_batch_tree_accept(nodes, mean_acc, true);
                timing.observe_batch_round(4, 4 + sum_acc, true, ms);
                total_tokens += static_cast<double>(4 + sum_acc);
                total_ms += static_cast<double>(ms);
            }
            const bool paused = timing.is_batch_spec_paused();
            if (paused && !was_paused) ++cooldowns;
            was_paused = paused;
        }
        const double realized_tps = 1000.0 * total_tokens / total_ms;
        const double oracle_tree8_tps = 1000.0 * (4.0 * (1.0 + 2.4)) / 15.0;
        SEPPIA_TEST_CHECK(realized_tps >= 0.92 * oracle_tree8_tps);
        SEPPIA_TEST_EQ(cooldowns, 0);
        SEPPIA_TEST_CHECK(width8_after_warmup >= 160);
        SEPPIA_TEST_CHECK(width_flips <= 3);
    }

    {
        Timing timing{};
        timing.configure(true, false);
        timing.observe_latency(4, 4, false, 10.0f);
        uint64_t rng = 0x2468000000000009ULL;
        const std::array<float, 2> low_cdf{0.75f, 0.25f};

        double total_tokens = 0.0;
        double total_ms = 0.0;
        int first_pause = -1;
        int pause_transitions = 0;
        bool was_paused = false;

        for (int r = 0; r < 200; ++r) {
            const int nodes = timing.pick_batch_tree_nodes(4, 8, false);
            if (nodes == 0) {
                const float ms = jitter_ms(10.0f, 0.06f, rng);
                timing.observe_latency(4, 4, false, ms);
                timing.observe_batch_round(4, 4, false, ms);
                total_tokens += 4.0;
                total_ms += static_cast<double>(ms);
            } else {
                const int bucket = (nodes == 4) ? 16 : 32;
                const float ms = jitter_ms(14.0f, 0.06f, rng);
                int sum_acc = 0;
                for (int s = 0; s < 4; ++s) sum_acc += sample_cdf(low_cdf, rng);
                timing.observe_latency(4, bucket, true, ms);
                timing.observe_batch_tree_accept(nodes, static_cast<float>(sum_acc) / 4.0f, false);
                timing.observe_batch_round(4, 4 + sum_acc, true, ms);
                total_tokens += static_cast<double>(4 + sum_acc);
                total_ms += static_cast<double>(ms);
            }
            const bool paused = timing.is_batch_spec_paused();
            if (paused && !was_paused) {
                ++pause_transitions;
                if (first_pause < 0) first_pause = r;
            }
            was_paused = paused;
        }
        const double realized_tps = 1000.0 * total_tokens / total_ms;
        const double plain_tps = 1000.0 * 4.0 / 10.0;
        SEPPIA_TEST_CHECK(realized_tps >= 0.94 * plain_tps);
        SEPPIA_TEST_CHECK(first_pause >= 0 && first_pause <= 12);
        SEPPIA_TEST_CHECK(pause_transitions <= 6);
    }
}

void test_traj_regime_switch_prose_code_prose() {
    Timing timing{};
    timing.configure(false, false);
    timing.observe_latency(1, 1, false, 5.0f);
    timing.observe_latency(1, 16, true, 9.5f);
    timing.observe_latency(1, 16, false, 9.5f);
    timing.observe_latency(1, 32, false, 11.0f);
    timing.observe_latency(1, 64, false, 13.0f);
    timing.observe_draft_ms(16, true, 1.5f);

    DraftBudget budget{};
    budget.timing = &timing;
    budget.reset_slot(SpecMode::auto_pick, 128, 0.05f);

    uint64_t rng = 0xfedcba9876543210ULL;
    const double plain_tps = 1000.0 / 5.0;

    RoundInput base{
        .has_neural = true,
        .neural_supports_tree = true,
        .can_wide_verify = true,
        .stochastic = false,
        .max_decode_m = 16,
        .max_wide_rows = 64,
        .rem_ctx_tokens = 4096,
        .rem_gen_tokens = 1024,
        .neural_exp_tokens = 3.5f,
    };

    const TrajectoryStats p1 = run_solo_trajectory(
        budget, base, 80, 5.0f, 9.5f, 1.5f, 16, RoundKind::neural_tree, 0.06f, 0, 1.0f, rng,
        [](int, const RoundPlan&, uint64_t&) { return 1; });
    SEPPIA_TEST_CHECK(p1.tps >= 0.92 * plain_tps);
    SEPPIA_TEST_CHECK(budget.cooldown_rounds > 0);

    RoundInput p2_input = base;
    p2_input.suffix_match = SuffixWideMatch{.count = 32, .match_len = 16, .support = 1, .total_ties = 1};
    int p2_exit_round = -1;
    double p2_tokens = 0.0;
    double p2_ms = 0.0;
    for (int r = 0; r < 80; ++r) {
        const RoundPlan plan = pick_round(budget, p2_input);
        if (plan.choice == RoundChoice::plain) {
            const float step_ms = jitter_ms(5.0f, 0.06f, rng);
            observe_round(budget, RoundObs{.slots = 1,
                                           .verify_rows = 1,
                                           .draft_tokens = 0,
                                           .accepted_tokens = 0,
                                           .round_ms = step_ms,
                                           .verify_ms = step_ms,
                                           .kind = RoundKind::plain});
            p2_tokens += 1.0;
            p2_ms += static_cast<double>(step_ms);
        } else {
            if (p2_exit_round < 0) p2_exit_round = r;
            const int draft_k = std::max(1, plan.draft_tokens);
            const bool is_wide = (plan.choice == RoundChoice::suffix_wide);
            const int acc = is_wide ? draft_k : 5;
            const float v_ms = jitter_ms(is_wide ? 11.0f : 9.5f, 0.06f, rng);
            const float d_ms = is_wide ? 0.0f : jitter_ms(1.5f, 0.06f, rng);
            observe_round(budget, RoundObs{.slots = 1,
                                           .verify_rows = is_wide ? plan.verify_rows : 16,
                                           .draft_tokens = draft_k,
                                           .accepted_tokens = acc,
                                           .round_ms = v_ms + d_ms,
                                           .verify_ms = v_ms,
                                           .draft_ms = d_ms,
                                           .kind = is_wide ? RoundKind::suffix_wide
                                                           : RoundKind::neural_tree});
            p2_tokens += static_cast<double>(1 + acc);
            p2_ms += static_cast<double>(v_ms + d_ms);
        }
    }
    const double p2_tps = 1000.0 * p2_tokens / p2_ms;
    SEPPIA_TEST_CHECK(p2_exit_round >= 0 && p2_exit_round <= 66);
    SEPPIA_TEST_CHECK(p2_tps >= 2.0 * plain_tps);
    SEPPIA_TEST_CHECK(budget.wide_suffix_warm);

    RoundInput p3_input = base;
    p3_input.suffix_match = SuffixWideMatch{.count = 16, .match_len = 6, .support = 1, .total_ties = 1};
    const TrajectoryStats p3 = run_solo_trajectory(
        budget, p3_input, 80, 5.0f, 9.5f, 1.5f, 16, RoundKind::neural_tree, 0.06f, 0, 1.0f, rng,
        [](int, const RoundPlan& plan, uint64_t&) {
            return (plan.choice == RoundChoice::suffix_wide) ? 0 : 1;
        });
    SEPPIA_TEST_CHECK(p3.first_cooldown >= 0 && p3.first_cooldown <= 16);
    SEPPIA_TEST_CHECK(p3.tps >= 0.92 * plain_tps);
    SEPPIA_TEST_CHECK(!budget.wide_suffix_warm);
}

void test_traj_mixed_greedy_and_sampled_shared_timing() {
    Timing shared{};
    shared.configure(false, false);
    shared.observe_latency(1, 1, false, 5.0f);
    shared.observe_latency(1, 8, true, 9.5f);
    shared.observe_draft_ms(8, true, 1.5f);

    DraftBudget slot_a{};
    slot_a.timing = &shared;
    slot_a.reset_slot(SpecMode::auto_pick, 16, 0.05f);

    DraftBudget slot_b{};
    slot_b.timing = &shared;
    slot_b.reset_slot(SpecMode::auto_pick, 16, 0.05f);

    const RoundInput greedy_in{
        .has_neural = true,
        .neural_supports_tree = true,
        .stochastic = false,
        .max_decode_m = 8,
        .rem_ctx_tokens = 4096,
        .rem_gen_tokens = 1024,
    };
    const RoundInput sampled_in{
        .has_neural = true,
        .neural_supports_tree = true,
        .stochastic = true,
        .max_decode_m = 8,
        .rem_ctx_tokens = 4096,
        .rem_gen_tokens = 1024,
    };

    uint64_t rng = 0x0102030405060708ULL;
    const std::array<float, 3> loser_cdf{0.60f, 0.30f, 0.10f};
    double a_tokens = 0.0;
    double a_ms = 0.0;
    int a_cooldowns = 0;

    for (int r = 0; r < 200; ++r) {
        const RoundPlan plan_a = pick_round(slot_a, greedy_in);
        if (plan_a.choice == RoundChoice::plain) {
            const float step_ms = jitter_ms(5.0f, 0.06f, rng);
            observe_round(slot_a, RoundObs{.slots = 1,
                                           .verify_rows = 1,
                                           .draft_tokens = 0,
                                           .accepted_tokens = 0,
                                           .round_ms = step_ms,
                                           .verify_ms = step_ms,
                                           .kind = RoundKind::plain,
                                           .stochastic = false});
            a_tokens += 1.0;
            a_ms += static_cast<double>(step_ms);
        } else {
            const float v_ms = jitter_ms(9.5f, 0.06f, rng);
            const float d_ms = jitter_ms(1.5f, 0.06f, rng);
            const int acc = 4;
            observe_round(slot_a, RoundObs{.slots = 1,
                                           .verify_rows = 8,
                                           .draft_tokens = 7,
                                           .accepted_tokens = acc,
                                           .round_ms = v_ms + d_ms,
                                           .verify_ms = v_ms,
                                           .draft_ms = d_ms,
                                           .kind = RoundKind::neural_tree,
                                           .stochastic = false});
            a_tokens += static_cast<double>(1 + acc);
            a_ms += static_cast<double>(v_ms + d_ms);
        }
        if (slot_a.cooldown_rounds > 0) ++a_cooldowns;

        const RoundPlan plan_b = pick_round(slot_b, sampled_in);
        if (plan_b.choice == RoundChoice::plain) {
            const float step_ms = jitter_ms(5.0f, 0.06f, rng);
            observe_round(slot_b, RoundObs{.slots = 1,
                                           .verify_rows = 1,
                                           .draft_tokens = 0,
                                           .accepted_tokens = 0,
                                           .round_ms = step_ms,
                                           .verify_ms = step_ms,
                                           .kind = RoundKind::plain,
                                           .stochastic = true});
        } else {
            const float v_ms = jitter_ms(9.5f, 0.06f, rng);
            const float d_ms = jitter_ms(1.5f, 0.06f, rng);
            const int acc = sample_cdf(loser_cdf, rng);
            observe_round(slot_b, RoundObs{.slots = 1,
                                           .verify_rows = 8,
                                           .draft_tokens = 7,
                                           .accepted_tokens = acc,
                                           .round_ms = v_ms + d_ms,
                                           .verify_ms = v_ms,
                                           .draft_ms = d_ms,
                                           .kind = RoundKind::neural_tree,
                                           .stochastic = true});
        }
    }

    const double greedy_oracle_tps = 1000.0 * (1.0 + 4.0) / (9.5 + 1.5);
    const double slot_a_tps = 1000.0 * a_tokens / a_ms;
    SEPPIA_TEST_CHECK(slot_a_tps >= 0.95 * greedy_oracle_tps);
    SEPPIA_TEST_EQ(a_cooldowns, 0);
}

void test_batch_breakeven_margin_and_2sample_tree_probe() {
    Timing t{};
    t.configure(true, false);

    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 4);
    t.observe_latency(4, 16, true, 12.0f);
    t.observe_batch_tree_accept(4, 2.0f, false);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 4);
    t.observe_batch_tree_accept(4, 2.0f, false);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 8);
    t.observe_latency(4, 32, true, 24.0f);
    t.observe_batch_tree_accept(8, 3.0f, false);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 8);
    t.observe_batch_tree_accept(8, 3.0f, false);
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 4);

    t.observe_latency(4, 4, false, 10.0f);
    for (int i = 0; i < 8; ++i) {
        t.observe_batch_round(4, 4, true, 10.0f);
    }
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    for (int i = 0; i < 8; ++i) {
        t.observe_batch_round(4, 4, true, 10.3f);
    }
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    for (int i = 0; i < 16; ++i) {
        t.observe_batch_round(4, 4, true, 10.8f);
    }
    SEPPIA_TEST_CHECK(t.is_batch_spec_paused());
    SEPPIA_TEST_EQ(t.pick_batch_tree_nodes(4, 8, false), 0);
}

void test_pick_batch_window_no_permanent_lockout_on_noisy_latency() {
    {
        Timing t{};
        t.configure(false, false);
        t.observe_latency(1, 1, false, 6.0f);
        t.observe_latency(1, 2, false, 22.0f);
        t.observe_latency(1, 4, false, 24.0f);
        DraftBudget b{};
        b.timing = &t;
        b.stops = make_stop_config(SpecMode::auto_pick, 8, 0.05f, 1.05f);
        const std::array<float, 3> probs{0.65f, 0.45f, 0.25f};
        const std::array<SlotDraftCandidate, 1> s1{
            SlotDraftCandidate{0, 3, 3, true, false, probs.data()},
        };
        const BatchWindowPlan bp = pick_batch_window(b, s1, 4);
        SEPPIA_TEST_CHECK(bp.use_spec);
        SEPPIA_TEST_EQ(bp.verify_bucket_rows, 4);
        SEPPIA_TEST_EQ(bp.chosen_drafts[0], 3);
    }

    {
        Timing t{};
        t.configure(true, false);
        t.observe_latency(4, 4, false, 10.0f);
        t.observe_latency(4, 6, false, 25.0f);
        t.observe_latency(4, 8, false, 25.0f);
        t.observe_latency(4, 12, false, 26.0f);
        t.observe_latency(4, 16, false, 50.0f);
        DraftBudget b{};
        b.timing = &t;
        b.stops = make_stop_config(SpecMode::auto_pick, 16, 0.05f, 1.05f);
        const std::array<float, 3> probs{0.60f, 0.40f, 0.25f};
        std::array<SlotDraftCandidate, 4> s4{};
        for (int i = 0; i < 4; ++i) {
            s4[static_cast<std::size_t>(i)] =
                SlotDraftCandidate{i, 3, 3, true, false, probs.data()};
        }
        const BatchWindowPlan bp = pick_batch_window(b, s4, 16);
        SEPPIA_TEST_CHECK(bp.use_spec);
        SEPPIA_TEST_EQ(bp.verify_bucket_rows, 12);
    }
}

void test_batch_bayesian_breakeven_hysteresis_reprobe_and_slot_isolation() {
    Timing t{};
    t.configure(true, false);
    t.observe_latency(4, 4, false, 10.0f);
    t.observe_latency(2, 2, false, 8.0f);

    t.observe_batch_round(4, 4, true, 14.5f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());
    t.observe_batch_round(4, 4, true, 14.5f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    t.reset();
    t.configure(true, false);
    t.observe_latency(4, 4, false, 10.0f);
    t.observe_latency(2, 2, false, 8.0f);
    int pause_round = -1;
    for (int r = 0; r < 10; ++r) {
        t.observe_batch_round(4, 4, true, 12.5f);
        if (t.is_batch_spec_paused()) {
            pause_round = r;
            break;
        }
    }
    SEPPIA_TEST_CHECK(pause_round >= 2 && pause_round <= 7);

    for (int i = 0; i < 31; ++i) {
        t.observe_batch_round(4, 4, false, 10.0f);
        SEPPIA_TEST_CHECK(t.is_batch_spec_paused());
    }
    t.observe_batch_round(4, 4, false, 10.0f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    t.observe_batch_round(4, 4, true, 12.5f);
    SEPPIA_TEST_CHECK(t.is_batch_spec_paused());

    for (int i = 0; i < 32; ++i) t.observe_batch_round(4, 4, false, 10.0f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    t.observe_batch_round(4, 8, true, 12.5f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());
    t.observe_batch_round(4, 4, true, 12.5f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());

    for (int r = 0; r < 10 && !t.is_batch_spec_paused(); ++r) {
        t.observe_batch_round(4, 4, true, 12.5f);
    }
    SEPPIA_TEST_CHECK(t.is_batch_spec_paused());

    t.observe_batch_round(2, 2, false, 8.0f);
    SEPPIA_TEST_CHECK(!t.is_batch_spec_paused());
    SEPPIA_TEST_EQ(t.batch_rate_slots, 2);
    SEPPIA_TEST_CHECK(t.batch_rate_ratio_den == 0.0f);
}

void test_wide_suffix_cold_gate_and_warm_relaxation() {
    Timing t{};
    t.configure(false, false);
    t.observe_latency(1, 1, false, 10.0f);
    t.observe_latency(1, 16, true, 11.0f);
    t.observe_latency(1, 16, false, 11.0f);
    t.observe_latency(1, 32, false, 12.0f);
    t.observe_draft_ms(16, true, 1.0f);

    DraftBudget b{};
    b.timing = &t;
    b.reset_slot(SpecMode::auto_pick, 128, 0.05f);
    SEPPIA_TEST_CHECK(!b.wide_suffix_warm);

    RoundInput base{
        .has_neural = true,
        .neural_supports_tree = true,
        .can_wide_verify = true,
        .stochastic = false,
        .max_decode_m = 16,
        .max_wide_rows = 64,
        .rem_ctx_tokens = 1024,
        .rem_gen_tokens = 256,
        .neural_exp_tokens = 3.5f,
    };

    RoundInput cold_m8 = base;
    cold_m8.suffix_match = SuffixWideMatch{.count = 16, .match_len = 8, .support = 1, .total_ties = 1};
    SEPPIA_TEST_EQ(pick_round(b, cold_m8).choice, RoundChoice::neural);

    RoundInput cold_m12 = base;
    cold_m12.suffix_match =
        SuffixWideMatch{.count = 16, .match_len = 12, .support = 1, .total_ties = 1};
    SEPPIA_TEST_EQ(pick_round(b, cold_m12).choice, RoundChoice::suffix_wide);

    observe_round(b, RoundObs{.slots = 1,
                              .verify_rows = 16,
                              .draft_tokens = 15,
                              .accepted_tokens = 15,
                              .round_ms = 11.0f,
                              .verify_ms = 11.0f,
                              .kind = RoundKind::suffix_wide});
    SEPPIA_TEST_CHECK(b.wide_suffix_warm);

    RoundInput warm_m6 = base;
    warm_m6.suffix_match = SuffixWideMatch{.count = 16, .match_len = 6, .support = 1, .total_ties = 1};
    SEPPIA_TEST_EQ(pick_round(b, warm_m6).choice, RoundChoice::suffix_wide);

    b.reset_slot(SpecMode::auto_pick, 128, 0.05f);
    SEPPIA_TEST_CHECK(!b.wide_suffix_warm);
    SEPPIA_TEST_EQ(pick_round(b, warm_m6).choice, RoundChoice::neural);
}

void test_parta_batch_window_suffix_short_and_offloaded_stochastic_breakeven() {
    {
        Timing dense{};
        dense.configure(false, false);
        for (int r : {1, 4, 8, 12, 16}) {
            dense.observe_latency(1, r, false, 10.0f);
        }
        DraftBudget b{};
        b.timing = &dense;
        b.stops = make_stop_config(SpecMode::auto_pick, 16, 0.05f, 1.05f);
        std::array<float, 15> flat_probs{};
        flat_probs.fill(0.65f);
        const std::array<SlotDraftCandidate, 1> slots{
            SlotDraftCandidate{0, 15, 15, true, false, flat_probs.data()},
        };
        const BatchWindowPlan bp = pick_batch_window(b, slots, 16);
        SEPPIA_TEST_CHECK(bp.use_spec);
        SEPPIA_TEST_EQ(bp.verify_bucket_rows, 16);
        SEPPIA_TEST_EQ(bp.chosen_drafts[0], 15);

        DraftBudget loopy{};
        loopy.stops = make_stop_config(SpecMode::loopy, 16, 0.05f, 1.05f);
        const BatchWindowPlan lp = pick_batch_window(loopy, slots, 16);
        SEPPIA_TEST_CHECK(lp.use_spec);
        SEPPIA_TEST_CHECK(lp.chosen_drafts[0] < 15);
    }

    {
        Timing mtp{};
        mtp.configure(true, true);
        mtp.observe_latency(1, 1, false, 8.0f);
        mtp.observe_latency(1, 3, false, 10.0f);
        mtp.observe_latency(1, 4, false, 10.5f);
        mtp.observe_latency(1, 6, false, 11.5f);
        mtp.observe_latency(1, 7, false, 12.0f);
        mtp.observe_latency(1, 8, false, 12.5f);
        mtp.observe_draft_ms(3, false, 1.5f);
        DraftBudget b{};
        b.timing = &mtp;
        b.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        const RoundInput in{
            .has_neural = true,
            .neural_supports_tree = false,
            .can_wide_verify = false,
            .stochastic = false,
            .max_decode_m = 3,
            .max_suffix_k = 7,
            .max_wide_rows = 3,
            .rem_ctx_tokens = 256,
            .rem_gen_tokens = 256,
            .neural_exp_tokens = 2.0f,
            .suffix_match = SuffixWideMatch{.count = 6, .match_len = 8, .support = 3, .total_ties = 3},
        };
        const RoundPlan rp = pick_round(b, in);
        SEPPIA_TEST_EQ(rp.choice, RoundChoice::suffix_short);
        SEPPIA_TEST_CHECK(rp.draft_tokens > 2 && rp.draft_tokens <= 6);
        SEPPIA_TEST_CHECK(rp.commit_neural_only);
    }

    {
        LatencyTable tbl{};
        const LatencyKey off_plain{1, 1, false, true};
        const LatencyKey res_plain{1, 1, false, false};
        SEPPIA_TEST_CHECK(tbl.observe(off_plain, 18.0f, false, 0.65f));
        SEPPIA_TEST_CHECK(tbl.observe(res_plain, 5.0f, false, -1.0f));
        SEPPIA_TEST_CHECK(tbl.is_measured(off_plain, 0.62f));
        SEPPIA_TEST_CHECK(!tbl.is_measured(off_plain, 0.40f));

        SEPPIA_TEST_CHECK(tbl.observe(off_plain, 11.0f, false, 0.40f));
        SEPPIA_TEST_CHECK(std::fabs(tbl.lookup(off_plain, 0.40f) - 11.0f) < 1e-4f);
        for (int i = 0; i < LatencyTable::k_stale_rounds + 2; ++i) {
            (void)tbl.observe(LatencyKey{1, 4, false, true}, 15.0f, false, 0.40f);
        }
        SEPPIA_TEST_CHECK(!tbl.is_measured(off_plain, 0.40f));
        SEPPIA_TEST_CHECK(tbl.is_measured(res_plain));

        Timing sto{};
        sto.configure(true, true);
        sto.observe_latency(1, 1, false, 10.0f, false, 0.40f);
        sto.observe_latency(1, 4, false, 24.0f, false, 0.40f);
        DraftBudget sb{};
        sb.timing = &sto;
        sb.spill_miss_rate = 0.40f;
        sb.reset_slot(SpecMode::auto_pick, 16, 0.05f);
        for (int r = 0; r < 6; ++r) {
            observe_round(sb, RoundObs{.slots = 1,
                                       .verify_rows = 4,
                                       .draft_tokens = 2,
                                       .accepted_tokens = 1,
                                       .round_ms = 24.0f,
                                       .verify_ms = 24.0f,
                                       .draft_ms = 1.0f,
                                       .spill_miss_rate = 0.40f,
                                       .kind = RoundKind::neural_linear,
                                       .stochastic = true});
        }
        int first_cooldown = 0;
        for (int r = 0; r < 24; ++r) {
            const int acc = (r == 3) ? 2 : 1;
            observe_round(sb, RoundObs{.slots = 1,
                                       .verify_rows = 4,
                                       .draft_tokens = 2,
                                       .accepted_tokens = acc,
                                       .round_ms = 24.0f,
                                       .verify_ms = 24.0f,
                                       .draft_ms = 1.0f,
                                       .spill_miss_rate = 0.40f,
                                       .kind = RoundKind::neural_linear,
                                       .stochastic = true});
            if (sb.cooldown_rounds > 0) {
                first_cooldown = sb.cooldown_rounds;
                break;
            }
        }
        SEPPIA_TEST_EQ(first_cooldown, 16);

        for (int i = 0; i < 16; ++i) {
            observe_round(sb, RoundObs{.slots = 1,
                                       .verify_rows = 1,
                                       .draft_tokens = 0,
                                       .accepted_tokens = 0,
                                       .round_ms = 10.0f,
                                       .verify_ms = 10.0f,
                                       .spill_miss_rate = 0.40f,
                                       .kind = RoundKind::plain,
                                       .stochastic = true});
        }
        SEPPIA_TEST_CHECK(sb.reprobe_neural);
        int second_cooldown = 0;
        for (int r = 0; r < 4; ++r) {
            observe_round(sb, RoundObs{.slots = 1,
                                       .verify_rows = 4,
                                       .draft_tokens = 2,
                                       .accepted_tokens = 1,
                                       .round_ms = 24.0f,
                                       .verify_ms = 24.0f,
                                       .draft_ms = 1.0f,
                                       .spill_miss_rate = 0.40f,
                                       .kind = RoundKind::neural_linear,
                                       .stochastic = true});
            if (sb.cooldown_rounds > 0) {
                second_cooldown = sb.cooldown_rounds;
                break;
            }
        }
        SEPPIA_TEST_EQ(second_cooldown, 64);
    }
}

}  // namespace

int main() {
    return seppia::test::run("spec_plan", [] {
        test_stop_config_valid_and_fail_closed();
        test_nan_and_inf_fail_closed();
        test_cold_verify_ratio_monotone();
        test_t0_adapts_to_measured_latency_and_spill();
        test_fixed_graph_tree_cut_and_measured_evict();
        test_auto_spec_budget_above_16();
        test_suffix_vs_neural_timing_routing();
        test_spec_mode_parse_and_low_accept_preserves_tree_width();
        test_timing_cold_start_and_nan_inf_hygiene();
        test_latency_table_lru_eviction_staleness_and_neighbors();
        test_pick_tree_cut_boundaries_and_walk_params();
        test_draft_budget_online_adaptation_and_cooldown();
        test_pick_round_suffix_vs_neural_crossover_and_boundaries();
        test_pick_batch_window_caps_and_offload_probing();
        test_offloaded_solo_breakeven_cold_probe_cooldown_and_recovery();
        test_stop_list_unification_mutations_and_mode_matrix();
        test_resident_solo_breakeven_cooldown_reprobe_and_no_double_draft();
        test_batch_window_c1_and_c2_offloaded_step_up();
        test_batch_tree_warm_graph_closure_no_rows12_slots4();
        test_linear_walk_tree_cut_no_tree_cap_and_draft_cost();
        test_reset_slot_clears_breakeven_and_cooldown_state();
        test_loopy_breakeven_vs_fixed_mode();
        test_timing_greedy_stochastic_isolation_and_reset();
        test_round_kind_draft_delivery_and_constrain_round();
        test_solo_breakeven_unbiased_ema_and_resident_probe();
        test_batch_breakeven_margin_and_2sample_tree_probe();
        test_pick_batch_window_no_permanent_lockout_on_noisy_latency();
        test_batch_bayesian_breakeven_hysteresis_reprobe_and_slot_isolation();
        test_wide_suffix_cold_gate_and_warm_relaxation();
        test_parta_batch_window_suffix_short_and_offloaded_stochastic_breakeven();
        test_traj_marginal_loser_converges();
        test_traj_noisy_winning_t06_no_false_cooldown();
        test_traj_batch_c4_stability_and_tree_width();
        test_traj_regime_switch_prose_code_prose();
        test_traj_mixed_greedy_and_sampled_shared_timing();
        test_concurrent_tsan();
    });
}
