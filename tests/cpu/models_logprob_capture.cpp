#include "models/common/logprob_math.h"

#include "test_support.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace seppia;

void test_log_softmax_accuracy() {
    const std::vector<float> row = {1.0f, 2.0f, 3.0f};
    const std::vector<int32_t> tokens = {2};
    const TokenLogprob tl = models::compute_token_logprob(row.data(), 3, tokens, 2);

    double m = 3.0;
    double sum = std::exp(1.0 - m) + std::exp(2.0 - m) + std::exp(3.0 - m);
    const double lse = m + std::log(sum);
    SEPPIA_TEST_EQ(tl.token_id, 2);
    SEPPIA_TEST_NEAR(tl.logprob, 3.0 - lse, 1e-5);
    SEPPIA_TEST_EQ(tl.top.size(), std::size_t{2});
    SEPPIA_TEST_EQ(tl.top[0].token_id, 2);
    SEPPIA_TEST_EQ(tl.top[1].token_id, 1);
    SEPPIA_TEST_NEAR(tl.top[0].logprob, 3.0 - lse, 1e-5);
    SEPPIA_TEST_NEAR(tl.top[1].logprob, 2.0 - lse, 1e-5);
    SEPPIA_TEST_CHECK(tl.top[0].logprob <= 0.0f);
    SEPPIA_TEST_CHECK(tl.top[0].logprob >= tl.top[1].logprob);
}

void test_chosen_differs_from_argmax() {
    const std::vector<float> row = {0.5f, 9.0f, 0.25f, 3.0f, 8.0f, 1.0f};
    const std::vector<int32_t> tokens = {3};
    const TokenLogprob tl = models::compute_token_logprob(row.data(), 6, tokens, 3);
    SEPPIA_TEST_EQ(tl.token_id, 3);
    SEPPIA_TEST_EQ(tl.top[0].token_id, 1);
    SEPPIA_TEST_CHECK(tl.logprob < tl.top[0].logprob);
    const std::vector<int32_t> stop = {1};
    const TokenLogprob ts = models::compute_token_logprob(row.data(), 6, stop, 3);
    SEPPIA_TEST_NEAR(ts.logprob, ts.top[0].logprob, 1e-6);
}

void test_top_k_zero_keeps_chosen_logprob() {
    const std::vector<float> row = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<int32_t> tokens = {2};
    const TokenLogprob tl = models::compute_token_logprob(row.data(), 4, tokens, 0);
    SEPPIA_TEST_EQ(tl.top.size(), std::size_t{0});
    SEPPIA_TEST_EQ(tl.token_id, 2);
    double m = 4.0;
    double sum = 0.0;
    for (float v : row) sum += std::exp(static_cast<double>(v) - m);
    SEPPIA_TEST_NEAR(tl.logprob, 3.0 - (m + std::log(sum)), 1e-5);
}

void test_tie_breaking_is_deterministic() {
    const std::vector<float> row = {5.0f, 5.0f, 5.0f, 1.0f};
    const std::vector<int32_t> tokens = {3};
    const TokenLogprob a = models::compute_token_logprob(row.data(), 4, tokens, 3);
    const TokenLogprob b = models::compute_token_logprob(row.data(), 4, tokens, 3);
    SEPPIA_TEST_EQ(a.top.size(), std::size_t{3});
    SEPPIA_TEST_EQ(b.top.size(), std::size_t{3});
    for (std::size_t i = 0; i < a.top.size(); ++i) {
        SEPPIA_TEST_EQ(a.top[i].token_id, b.top[i].token_id);
    }
    SEPPIA_TEST_EQ(a.top[0].token_id, 0);
    SEPPIA_TEST_EQ(a.top[1].token_id, 1);
    SEPPIA_TEST_EQ(a.top[2].token_id, 2);
}

void test_nan_inf_safety() {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const std::vector<float> row = {neg_inf, 2.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
    const std::vector<int32_t> tokens = {1};
    const TokenLogprob tl = models::compute_token_logprob(row.data(), 4, tokens, 4);
    for (const TokenLogprob::Alt& alt : tl.top) {
        SEPPIA_TEST_CHECK(std::isfinite(alt.logprob));
    }
    SEPPIA_TEST_CHECK(std::isfinite(tl.logprob));
    SEPPIA_TEST_EQ(tl.top.size(), std::size_t{2});
    const std::vector<float> all_nan = {std::numeric_limits<float>::quiet_NaN(),
                                        std::numeric_limits<float>::infinity()};
    const TokenLogprob t2 = models::compute_token_logprob(all_nan.data(), 2, tokens, 2);
    SEPPIA_TEST_EQ(t2.top.size(), std::size_t{0});
    SEPPIA_TEST_EQ(t2.token_id, 0);
    SEPPIA_TEST_CHECK(t2.logprob == 0.0f);
}

void test_out_of_range_token_id() {
    const std::vector<float> row = {1.0f, 2.0f};
    const std::vector<int32_t> neg = {-1};
    const TokenLogprob t1 = models::compute_token_logprob(row.data(), 2, neg, 1);
    SEPPIA_TEST_EQ(t1.token_id, 0);
    SEPPIA_TEST_CHECK(t1.logprob == 0.0f);
    SEPPIA_TEST_EQ(t1.top.size(), std::size_t{1});
    const std::vector<int32_t> big = {99};
    const TokenLogprob t2 = models::compute_token_logprob(row.data(), 2, big, 1);
    SEPPIA_TEST_EQ(t2.token_id, 0);
    SEPPIA_TEST_CHECK(t2.logprob == 0.0f);
    const TokenLogprob t3 = models::compute_token_logprob(nullptr, 2, neg, 1);
    SEPPIA_TEST_EQ(t3.top.size(), std::size_t{0});
    const TokenLogprob t4 = models::compute_token_logprob(row.data(), 2, {}, 1);
    SEPPIA_TEST_EQ(t4.top.size(), std::size_t{0});
}

void test_tie_eviction_keeps_lower_index() {
    const std::vector<float> row = {5.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<int32_t> tokens = {0};
    const TokenLogprob tl = models::compute_token_logprob(row.data(), 4, tokens, 2);
    SEPPIA_TEST_EQ(tl.top.size(), std::size_t{2});
    SEPPIA_TEST_EQ(tl.top[0].token_id, 3);
    SEPPIA_TEST_EQ(tl.top[1].token_id, 0);
}

}  // namespace

int main() {
    return seppia::test::run("models_logprob_capture", [] {
        test_log_softmax_accuracy();
        test_chosen_differs_from_argmax();
        test_top_k_zero_keeps_chosen_logprob();
        test_tie_breaking_is_deterministic();
        test_tie_eviction_keeps_lower_index();
        test_nan_inf_safety();
        test_out_of_range_token_id();
    });
}
