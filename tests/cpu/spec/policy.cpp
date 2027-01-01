#include "nn/batch.h"
#include "nn/dispatch.h"
#include "spec/dflash2/config.h"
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

DraftBudget make_budget(Timing* timing, int max_width = k_max_spec_step_rows,
                        float min_prob = 0.05f,
                        SpecMode mode = SpecMode::auto_pick) {
    DraftBudget b{};
    b.timing = timing;
    b.stops = make_stop_config(mode, max_width, min_prob, 1.02f);
    return b;
}

void test_verify_bucket_coarse_and_pro6000() {
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(1), 1);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(2), 2);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(3), 4);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(4), 4);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(5), 6);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(6), 6);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(7), 8);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(8), 8);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(9), 12);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(12), 12);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(13), 16);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(20), 20);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(24), 24);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(25), 32);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(33), 48);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(48), 48);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(64), 64);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(80), 80);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(96), 96);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(112), 112);
    SEPPIA_TEST_EQ(mem::pick_verify_bucket_rows(128), 128);
    SEPPIA_TEST_EQ(mem::floor_verify_bucket_rows(31), 24);
    SEPPIA_TEST_EQ(mem::floor_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(mem::floor_verify_bucket_rows(20), 20);
}

void test_offloaded_moe_guard_and_batch_window() {
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(1, 48, 8, false), 8);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(2, 48, 8, false), 8);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(2, 32, 8, true), 7);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(3, 48, 8, false), 8);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(4, 48, 8, false), 7);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(4, 32, 8, true), 5);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(3, 32, 8, true), 6);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(5, 48, 8, false), 6);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(5, 32, 8, true), 4);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(8, 48, 8, false), 6);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(8, 32, 8, true), 4);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(9, 48, 8, false), 4);
    SEPPIA_TEST_EQ(spec::dflash2::batch_block_size(9, 32, 8, true), 3);

    SEPPIA_TEST_EQ(effective_verify_row_cap(1, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, false), 32);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, true), 20);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(8, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(32, 64, false), 64);
    SEPPIA_TEST_EQ(effective_verify_row_cap(32, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(64, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, true), 20);

    const WarmVerifyCaps res_caps = plan_warm_verify_caps(4, 128, false);
    SEPPIA_TEST_EQ(res_caps.solo_rows, 128);
    SEPPIA_TEST_EQ(res_caps.batch_rows, 128);
    const WarmVerifyCaps off_caps_4 = plan_warm_verify_caps(4, 128, true);
    SEPPIA_TEST_EQ(off_caps_4.solo_rows, 128);
    SEPPIA_TEST_EQ(off_caps_4.batch_rows, 20);
    const WarmVerifyCaps off_caps_8 = plan_warm_verify_caps(8, 128, true);
    SEPPIA_TEST_EQ(off_caps_8.solo_rows, 128);
    SEPPIA_TEST_EQ(off_caps_8.batch_rows, 32);
    const WarmVerifyCaps off_caps_2 = plan_warm_verify_caps(2, 48, true);
    SEPPIA_TEST_EQ(off_caps_2.solo_rows, 48);
    SEPPIA_TEST_EQ(off_caps_2.batch_rows, 12);
    const WarmVerifyCaps off_caps_1 = plan_warm_verify_caps(1, 128, true);
    SEPPIA_TEST_EQ(off_caps_1.solo_rows, 128);
    SEPPIA_TEST_EQ(off_caps_1.batch_rows, 128);

    const std::array<float, 7> high_probs = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
    std::array<SlotDraftCandidate, 4> resident_slots = {
        SlotDraftCandidate{0, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{3, 7, 7, true, false, high_probs.data()},
    };

    Timing res_timing{};
    res_timing.configure(false, false);
    const DraftBudget res_budget = make_budget(&res_timing, 32, 0.15f, SpecMode::loopy);
    const BatchWindowPlan resident_plan = pick_batch_window(res_budget, resident_slots, 32);
    SEPPIA_TEST_CHECK(resident_plan.use_spec);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(resident_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 7);
    }
    SEPPIA_TEST_EQ(resident_plan.total_rows, 32);
    SEPPIA_TEST_EQ(resident_plan.verify_bucket_rows, 32);

    Timing off_timing{};
    off_timing.configure(true, true);
    const DraftBudget off_budget = make_budget(&off_timing, 32, 0.15f, SpecMode::loopy);
    const BatchWindowPlan offloaded_plan = pick_batch_window(off_budget, resident_slots, 32);
    SEPPIA_TEST_CHECK(offloaded_plan.use_spec);
    SEPPIA_TEST_EQ(offloaded_plan.total_rows, 20);
    SEPPIA_TEST_EQ(offloaded_plan.verify_bucket_rows, 20);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(offloaded_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 4);
    }
}

void test_batch_tree_widths_and_cooldown() {
    const CanonicalBatchTreeWidths c4 = canonical_batch_tree_widths(4, 32, 8);
    SEPPIA_TEST_CHECK(c4.count >= 2);
    SEPPIA_TEST_EQ(c4.floor_width(8), 8);
    SEPPIA_TEST_EQ(c4.floor_width(5), 5);
    SEPPIA_TEST_EQ(c4.floor_width(3), 0);

    Timing timing{};
    timing.configure(true, false);
    SEPPIA_TEST_CHECK(timing.pick_batch_tree_nodes(4, 8) >= 4);
    timing.observe_latency(4, 4, false, 10.0f);
    SEPPIA_TEST_CHECK(timing.pick_batch_tree_nodes(4, 8) >= 4);
    for (int i = 0; i < 4; ++i) {
        timing.observe_batch_round(4, 4, true, 12.0f);
    }
    SEPPIA_TEST_CHECK(timing.is_batch_spec_paused());
    SEPPIA_TEST_EQ(timing.pick_batch_tree_nodes(4, 8), 0);
    for (int i = 0; i < 32; ++i) {
        timing.observe_batch_round(4, 4, false, 10.0f);
    }
    SEPPIA_TEST_CHECK(!timing.is_batch_spec_paused());
    SEPPIA_TEST_CHECK(timing.pick_batch_tree_nodes(4, 8) >= 4);
}

void test_solo_tree_evict_and_cascade_cost() {
    Timing timing{};
    timing.configure(true, true);
    for (int i = 0; i < 4; ++i) {
        timing.observe_latency(1, 5, true, 10.0f);
        timing.observe_latency(1, 8, true, 20.0f);
        timing.observe_latency(1, 16, false, 24.0f);
    }
    SEPPIA_TEST_EQ(timing.pick_solo_tree_rows(3.4f, 3.5f, 5, 8), 5);
    SEPPIA_TEST_EQ(timing.pick_solo_tree_rows(2.0f, 5.0f, 5, 8), 8);

    const DraftBudget b_cas = make_budget(&timing, 32, 0.05f, SpecMode::auto_pick);
    SEPPIA_TEST_CHECK(should_try_cascade(b_cas, 0.65f, 4.0f, 8, 16));
    SEPPIA_TEST_CHECK(!should_try_cascade(b_cas, 0.02f, 4.0f, 8, 16));
    SEPPIA_TEST_CHECK(should_commit_cascade(b_cas, 4.0f, 6.5f, 8, 16));
    SEPPIA_TEST_CHECK(!should_commit_cascade(b_cas, 4.0f, 4.2f, 8, 16));
}

void test_chain_calibration_and_tsan() {
    Timing timing{};
    timing.configure(false, false);
    const std::array<float, 3> probs{0.92f, 0.85f, 0.40f};
    for (int i = 0; i < 10; ++i) {
        timing.observe_chain(probs, 2, 0.8f);
    }
    SEPPIA_TEST_CHECK(timing.chain_chance_rate(0, 0.92f) > 0.85f);
    SEPPIA_TEST_CHECK(timing.chain_chance_rate(1, 0.40f) < 0.45f);
    SEPPIA_TEST_CHECK(timing.best_chained_rate() > 0.70f);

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
                Timing local = timing;
                DraftBudget b = make_budget(&local, 64, 0.05f);
                for (int r = 0; r < 64; ++r) {
                    const TreeCut cut =
                        pick_tree_cut(b, VerifyCaps::tree_greedy, true, 16, 5, 4);
                    SEPPIA_TEST_CHECK(cut.target_nodes >= 4 && cut.target_nodes <= 16);
                    observe_round(b, RoundObs{.slots = 1,
                                              .verify_rows = 8,
                                              .draft_tokens = 7,
                                              .accepted_tokens = 3,
                                              .verify_ms = 12.0f,
                                              .kind = RoundKind::neural_tree});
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

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_verify_bucket_coarse_and_pro6000();
        test_offloaded_moe_guard_and_batch_window();
        test_batch_tree_widths_and_cooldown();
        test_solo_tree_evict_and_cascade_cost();
        test_chain_calibration_and_tsan();
    });
}
