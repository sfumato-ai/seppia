#include "models/common/spec/auto_budget.h"
#include "test_support.h"

#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::draft;

constexpr std::size_t gib(std::size_t g) noexcept { return g << 30; }
constexpr std::size_t mib(std::size_t m) noexcept { return m << 20; }

AutoSpecInput make_base_dflash(std::size_t vram_gb, double bw_gbps, int experts, int top_k,
                               double resident_ratio, int block_size = 8) {
    AutoSpecInput in{};
    in.mem_bw_gbps = bw_gbps;
    in.pcie_bw_gbps = 25.0;
    in.vram_total_bytes = gib(vram_gb);
    in.vram_headroom_bytes = (vram_gb >= 48) ? gib(20) : (vram_gb >= 24 ? gib(4) : mib(900));
    in.num_experts = experts;
    in.top_k = top_k;
    in.expert_bytes = (experts > 0) ? mib(88) : 0;
    in.dense_bytes = (experts > 0) ? gib(3) : gib(16);
    in.resident_ratio = resident_ratio;
    in.is_spill_active = (experts > 1 && resident_ratio < 0.999);
    in.drafter_kind = Kind::hybrid;
    in.has_dflash2_checkpoint = true;
    in.checkpoint_block_size = block_size;
    in.model_max_verify_nodes = (experts > 256) ? 8 : 16;
    in.drafter_bf16_bytes = mib(1758);
    in.drafter_int8_bytes = mib(626);
    in.preferred_format = weights::DenseFormat::int8;
    return in;
}

void test_unique_experts_and_step_cost() {
    SEPPIA_TEST_EQ(expected_unique_experts(0, 0, 8), 0.0);
    SEPPIA_TEST_EQ(expected_unique_experts(1, 1, 8), 0.0);
    SEPPIA_TEST_CHECK(std::abs(expected_unique_experts(256, 8, 1) - 8.0) < 1e-9);
    SEPPIA_TEST_CHECK(std::abs(expected_unique_experts(512, 10, 1) - 10.0) < 1e-9);

    const double e4_skew = expected_unique_experts(512, 10, 4, 0.72);
    const double e8_skew = expected_unique_experts(512, 10, 8, 0.72);
    const double e8_iid = expected_unique_experts(512, 10, 8, 1.0);
    SEPPIA_TEST_CHECK(e4_skew > 10.0 && e8_skew > e4_skew);
    SEPPIA_TEST_CHECK(e8_skew < e8_iid);

    const AutoSpecInput res = make_base_dflash(96, 1792.0, 512, 10, 1.0, 16);
    const AutoSpecInput spl = make_base_dflash(24, 1008.0, 512, 10, 0.30, 16);
    SEPPIA_TEST_CHECK(estimate_verify_step_ms(res, 8) > estimate_verify_step_ms(res, 1));
    SEPPIA_TEST_CHECK(estimate_verify_step_ms(spl, 8) > estimate_verify_step_ms(res, 8));
}

void test_hardware_vram_residency_matrix() {
    constexpr std::array<std::size_t, 7> k_vrams = {12, 16, 24, 32, 48, 80, 96};
    constexpr std::array<double, 6> k_bws = {255.0, 504.0, 760.0, 1008.0, 1555.0, 1792.0};
    constexpr std::array<double, 5> k_res = {0.20, 0.40, 0.60, 0.80, 1.00};
    struct Geom {
        int experts;
        int top_k;
        int block;
    };
    constexpr std::array<Geom, 3> k_geoms = {{
        {0, 0, 16},
        {128, 8, 8},
        {512, 10, 16},
    }};

    for (std::size_t vram : k_vrams) {
        for (double bw : k_bws) {
            for (double r : k_res) {
                for (const Geom& g : k_geoms) {
                    const AutoSpecInput in =
                        make_base_dflash(vram, bw, g.experts, g.top_k, r, g.block);
                    const AutoSpecPlan p = solve_auto_spec_budget(in);
                    SEPPIA_TEST_CHECK(p.is_auto);
                    SEPPIA_TEST_CHECK(p.max_verify_nodes >= 2 &&
                                      p.max_verify_nodes <= in.model_max_verify_nodes);
                    SEPPIA_TEST_CHECK(p.summary_label.find("auto") != std::string::npos);
                    SEPPIA_TEST_CHECK(p.summary_label.find("Suffix") != std::string::npos);
                    if (g.experts > 1 && r < 0.999) {
                        SEPPIA_TEST_EQ(p.drafter_format, weights::DenseFormat::int4);
                    }
                    if (vram <= 16 && g.experts > 1) {
                        SEPPIA_TEST_CHECK(p.max_verify_nodes <= 6);
                    }
                }
            }
        }
    }

    const AutoSpecInput dense_32g = make_base_dflash(32, 1792.0, 0, 0, 1.0, 16);
    const AutoSpecPlan p_dense = solve_auto_spec_budget(dense_32g);
    SEPPIA_TEST_CHECK(p_dense.max_verify_nodes >= 8);

    AutoSpecInput moe256_24g = make_base_dflash(24, 1008.0, 256, 8, 1.0, 8);
    moe256_24g.expert_bytes = mib(65);
    moe256_24g.dense_bytes = gib(3);
    moe256_24g.drafter_int8_bytes = mib(336);
    const AutoSpecPlan p_res256 = solve_auto_spec_budget(moe256_24g);
    SEPPIA_TEST_EQ(p_res256.max_verify_nodes, 8);

    AutoSpecInput moe512_96g = make_base_dflash(96, 1792.0, 512, 10, 1.0, 16);
    moe512_96g.expert_bytes = mib(89);
    moe512_96g.dense_bytes = gib(5);
    moe512_96g.drafter_int8_bytes = mib(918);
    const AutoSpecPlan p_res512 = solve_auto_spec_budget(moe512_96g);
    AutoSpecInput moe512_24g_spill = make_base_dflash(24, 1008.0, 512, 10, 0.36, 16);
    moe512_24g_spill.expert_bytes = mib(89);
    moe512_24g_spill.dense_bytes = gib(5);
    moe512_24g_spill.drafter_int8_bytes = mib(918);
    const AutoSpecPlan p_spl512 = solve_auto_spec_budget(moe512_24g_spill);
    SEPPIA_TEST_CHECK(p_res512.max_verify_nodes > p_spl512.max_verify_nodes);
    SEPPIA_TEST_EQ(p_res512.max_verify_nodes, 5);
    SEPPIA_TEST_EQ(p_spl512.max_verify_nodes, 3);
    SEPPIA_TEST_EQ(p_res512.drafter_format, weights::DenseFormat::int8);
    SEPPIA_TEST_EQ(p_spl512.drafter_format, weights::DenseFormat::int4);

    AutoSpecInput bf16_dense = make_base_dflash(48, 1008.0, 0, 0, 1.0, 16);
    bf16_dense.preferred_format = weights::DenseFormat::bf16;
    const AutoSpecPlan p_bf16 = solve_auto_spec_budget(bf16_dense);
    SEPPIA_TEST_EQ(p_bf16.drafter_format, weights::DenseFormat::bf16);
    SEPPIA_TEST_CHECK(p_bf16.summary_label.find("bf16") != std::string::npos);
}

void test_mtp_and_user_overrides() {
    AutoSpecInput mtp_res{};
    mtp_res.mem_bw_gbps = 1792.0;
    mtp_res.vram_total_bytes = gib(96);
    mtp_res.vram_headroom_bytes = gib(24);
    mtp_res.num_experts = 512;
    mtp_res.top_k = 10;
    mtp_res.expert_bytes = mib(88);
    mtp_res.dense_bytes = gib(3);
    mtp_res.resident_ratio = 1.0;
    mtp_res.drafter_kind = Kind::hybrid;
    mtp_res.has_dflash2_checkpoint = false;
    mtp_res.model_max_verify_nodes = 8;
    mtp_res.model_max_mtp_depth = 3;

    const AutoSpecPlan p_mtp_auto = solve_auto_spec_budget(mtp_res);
    SEPPIA_TEST_CHECK(p_mtp_auto.is_auto);
    SEPPIA_TEST_CHECK(p_mtp_auto.initial_mtp_depth >= 1 && p_mtp_auto.initial_mtp_depth <= 3);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("Adaptive MTP-") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("q4") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_auto.summary_label.find("auto") != std::string::npos);

    AutoSpecInput mtp_user = mtp_res;
    mtp_user.max_tokens_explicit = true;
    mtp_user.explicit_max_tokens = 3;
    mtp_user.weight_format_explicit = true;
    mtp_user.explicit_weight_format = weights::DenseFormat::bf16;
    const AutoSpecPlan p_mtp_user = solve_auto_spec_budget(mtp_user);
    SEPPIA_TEST_CHECK(!p_mtp_user.is_auto);
    SEPPIA_TEST_EQ(p_mtp_user.initial_mtp_depth, 3);
    SEPPIA_TEST_EQ(p_mtp_user.drafter_format, weights::DenseFormat::bf16);
    SEPPIA_TEST_CHECK(p_mtp_user.summary_label.find("user") != std::string::npos);
    SEPPIA_TEST_CHECK(p_mtp_user.summary_label.find("bf16") != std::string::npos);

    AutoSpecInput df_user = make_base_dflash(24, 1008.0, 512, 10, 0.30, 16);
    df_user.weight_format_explicit = true;
    df_user.explicit_weight_format = weights::DenseFormat::bf16;
    df_user.max_tokens_explicit = true;
    df_user.explicit_max_tokens = 5;
    const AutoSpecPlan p_df_user = solve_auto_spec_budget(df_user);
    SEPPIA_TEST_CHECK(!p_df_user.is_auto);
    SEPPIA_TEST_EQ(p_df_user.drafter_format, weights::DenseFormat::bf16);
    SEPPIA_TEST_EQ(p_df_user.max_verify_nodes, 6);
    SEPPIA_TEST_CHECK(p_df_user.summary_label.find("T<=6 user") != std::string::npos);

    AutoSpecInput none_in = df_user;
    none_in.drafter_kind = Kind::none;
    const AutoSpecPlan p_none = solve_auto_spec_budget(none_in);
    SEPPIA_TEST_EQ(p_none.max_verify_nodes, 1);
    SEPPIA_TEST_CHECK(p_none.summary_label.empty());

    AutoSpecInput suf_in = mtp_res;
    suf_in.drafter_kind = Kind::suffix;
    const AutoSpecPlan p_suf = solve_auto_spec_budget(suf_in);
    SEPPIA_TEST_EQ(p_suf.summary_label, std::string("Suffix (auto)"));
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
                    const double bw = 255.0 + 200.0 * ((t + r) % 8);
                    const double res = 0.20 + 0.20 * ((t + r) % 5);
                    const int exps = ((t + r) % 3 == 0) ? 0 : (((t + r) % 3 == 1) ? 128 : 512);
                    const AutoSpecInput in =
                        make_base_dflash(16u + 16u * ((t + r) % 5), bw, exps, exps > 0 ? 8 : 0, res,
                                         16);
                    const AutoSpecPlan p = solve_auto_spec_budget(in);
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
        test_unique_experts_and_step_cost();
        test_hardware_vram_residency_matrix();
        test_mtp_and_user_overrides();
        test_concurrent_tsan();
    });
}
