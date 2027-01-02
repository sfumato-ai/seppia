#include "spec/plan/timing.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::spec;
using namespace seppia::spec;

constexpr std::array formats{weights::QuantFormat::bf16, weights::QuantFormat::int8,
                             weights::QuantFormat::int4};

AutoSpecInput make_base_dflash(int block, int cap, weights::QuantFormat format) {
    AutoSpecInput in{};
    in.drafter_kind = Kind::hybrid;
    in.has_dflash2_checkpoint = true;
    in.checkpoint_block_size = block;
    in.model_max_verify_nodes = cap;
    in.drafter_format = format;
    return in;
}

void test_format_candidates() {
    for (std::size_t i = 0; i < formats.size(); ++i) {
        const auto automatic = dflash2_formats(formats[i], false);
        const auto forced = dflash2_formats(formats[i], true);
        SEPPIA_TEST_EQ(automatic.size(), formats.size() - i);
        SEPPIA_TEST_EQ(forced.size(), 1u);
        SEPPIA_TEST_EQ(forced.front(), formats[i]);
        for (std::size_t j = 0; j < automatic.size(); ++j) {
            SEPPIA_TEST_EQ(automatic[j], formats[i + j]);
        }
    }
    for (const bool forced : {false, true}) {
        SEPPIA_TEST_CHECK(dflash2_formats(weights::QuantFormat::exl3, forced).empty());
    }
}

void test_width_format_matrix() {
    constexpr int max = std::numeric_limits<int>::max();
    for (const auto format : formats) {
        for (int cap = 2; cap <= 16; ++cap) {
            for (int block = 2; block <= 16; ++block) {
                for (int passes : {1, 2, 3, max}) {
                    AutoSpecInput in = make_base_dflash(block, cap, format);
                    in.max_dflash2_cascade_passes = passes;
                    const AutoSpecPlan automatic = plan_auto_spec_budget(in);
                    SEPPIA_TEST_CHECK(automatic.is_auto);
                    SEPPIA_TEST_EQ(automatic.max_verify_nodes,
                                   std::min<int64_t>(cap, int64_t{block} * passes));
                    SEPPIA_TEST_EQ(automatic.drafter_format, format);
                    SEPPIA_TEST_CHECK(automatic.summary_label.find("Suffix") != std::string::npos);
                    in.max_tokens_explicit = true;
                    for (int limit = 1; limit <= 17; ++limit) {
                        in.explicit_max_tokens = limit == 17 ? max : limit;
                        const AutoSpecPlan forced = plan_auto_spec_budget(in);
                        SEPPIA_TEST_CHECK(!forced.is_auto);
                        SEPPIA_TEST_EQ(forced.max_verify_nodes, std::min(limit + 1, cap));
                        SEPPIA_TEST_EQ(forced.drafter_format, format);
                        SEPPIA_TEST_EQ(forced.initial_mtp_depth, 0);
                    }
                }
            }
        }
    }
}

void test_mtp_and_user_overrides() {
    AutoSpecInput mtp_res{};
    mtp_res.drafter_format = weights::QuantFormat::int4;
    mtp_res.drafter_kind = Kind::hybrid;
    mtp_res.has_dflash2_checkpoint = false;
    mtp_res.model_max_verify_nodes = 8;
    mtp_res.model_max_mtp_depth = 3;

    const AutoSpecPlan p_mtp_auto = plan_auto_spec_budget(mtp_res);
    SEPPIA_TEST_CHECK(p_mtp_auto.is_auto);
    SEPPIA_TEST_CHECK(p_mtp_auto.initial_mtp_depth >= 1 && p_mtp_auto.initial_mtp_depth <= 3);
    SEPPIA_TEST_EQ(p_mtp_auto.max_verify_nodes, 4);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("Adaptive MTP-") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("q4") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("auto") != std::string::npos);

    AutoSpecInput mtp_depth6 = mtp_res;
    mtp_depth6.model_max_mtp_depth = 6;
    const AutoSpecPlan p_mtp6 = plan_auto_spec_budget(mtp_depth6);
    SEPPIA_TEST_EQ(p_mtp6.max_verify_nodes, 7);

    AutoSpecInput mtp_user = mtp_res;
    mtp_user.max_tokens_explicit = true;
    mtp_user.explicit_max_tokens = 3;
    mtp_user.weight_format_explicit = true;
    mtp_user.drafter_format = weights::QuantFormat::bf16;
    const AutoSpecPlan p_mtp_user = plan_auto_spec_budget(mtp_user);
    SEPPIA_TEST_CHECK(!p_mtp_user.is_auto);
    SEPPIA_TEST_EQ(p_mtp_user.initial_mtp_depth, 3);
    SEPPIA_TEST_EQ(p_mtp_user.drafter_format, weights::QuantFormat::bf16);
    SEPPIA_TEST_CHECK(p_mtp_user.summary_label.find("user") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_user.summary_label.find("bf16") != std::string::npos);

    AutoSpecInput df_user = make_base_dflash(16, 8, weights::QuantFormat::int8);
    df_user.weight_format_explicit = true;
    df_user.drafter_format = weights::QuantFormat::bf16;
    df_user.max_tokens_explicit = true;
    df_user.explicit_max_tokens = 5;
    const AutoSpecPlan p_df_user = plan_auto_spec_budget(df_user);
    SEPPIA_TEST_CHECK(!p_df_user.is_auto);
    SEPPIA_TEST_EQ(p_df_user.drafter_format, weights::QuantFormat::bf16);
    SEPPIA_TEST_EQ(p_df_user.max_verify_nodes, 6);
    SEPPIA_TEST_CHECK(p_df_user.summary_label.find("T<=6 user") != std::string::npos);

    AutoSpecInput none_in = df_user;
    none_in.drafter_kind = Kind::none;
    const AutoSpecPlan p_none = plan_auto_spec_budget(none_in);
    SEPPIA_TEST_EQ(p_none.max_verify_nodes, 1);
    SEPPIA_TEST_CHECK(p_none.summary_label.empty());

    AutoSpecInput suf_in = mtp_res;
    suf_in.drafter_kind = Kind::suffix;
    const AutoSpecPlan p_suf = plan_auto_spec_budget(suf_in);
    SEPPIA_TEST_EQ(p_suf.summary_label, std::string("Suffix (auto)"));
}

void test_dflash2_cascade_passes_capability() {
    AutoSpecInput single_pass = make_base_dflash(8, 16, weights::QuantFormat::int8);
    single_pass.model_max_verify_nodes = 16;
    single_pass.max_dflash2_cascade_passes = 1;
    const AutoSpecPlan p1 = plan_auto_spec_budget(single_pass);
    SEPPIA_TEST_EQ(p1.max_verify_nodes, 8);

    AutoSpecInput two_pass = single_pass;
    two_pass.max_dflash2_cascade_passes = 2;
    const AutoSpecPlan p2 = plan_auto_spec_budget(two_pass);
    SEPPIA_TEST_EQ(p2.max_verify_nodes, 16);
    SEPPIA_TEST_CHECK(p2.summary_label.find("T<=16") != std::string::npos);

    AutoSpecInput clamped = two_pass;
    clamped.model_max_verify_nodes = 12;
    const AutoSpecPlan p_clamp = plan_auto_spec_budget(clamped);
    SEPPIA_TEST_EQ(p_clamp.max_verify_nodes, 12);

    AutoSpecInput explicit_override = two_pass;
    explicit_override.max_tokens_explicit = true;
    explicit_override.explicit_max_tokens = 5;
    const AutoSpecPlan p_exp = plan_auto_spec_budget(explicit_override);
    SEPPIA_TEST_EQ(p_exp.max_verify_nodes, 6);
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
                for (int r = 0; r < 64; ++r) {
                    const std::size_t i = static_cast<std::size_t>(t + r) % formats.size();
                    const auto choices = dflash2_formats(formats[i], false);
                    const auto in = make_base_dflash(2 + (t + r) % 15, 16, choices.front());
                    const AutoSpecPlan p = plan_auto_spec_budget(in);
                    SEPPIA_TEST_CHECK(p.max_verify_nodes >= 2 &&
                                      p.max_verify_nodes <= in.model_max_verify_nodes);
                    SEPPIA_TEST_CHECK(!p.summary_label.empty());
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
    return seppia::test::run("spec_auto_budget", [] {
        test_format_candidates();
        test_width_format_matrix();
        test_mtp_and_user_overrides();
        test_dflash2_cascade_passes_capability();
        test_concurrent_tsan();
    });
}
