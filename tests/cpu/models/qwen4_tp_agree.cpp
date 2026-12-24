#include "models/qwen4/tp_agree.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

namespace q4 = seppia::models::qwen4;

void test_followers_see_publish_order() {
    constexpr int k_values = 2000;
    q4::TpAgree agree(3);
    std::vector<std::vector<std::uint64_t>> seen(3);
    std::vector<std::thread> followers;
    for (int r = 1; r < 3; ++r) {
        followers.emplace_back([&, r] {
            auto& out = seen[static_cast<std::size_t>(r)];
            for (int i = 0; i < k_values; ++i) out.push_back(agree.follow(r));
        });
    }
    for (int i = 0; i < k_values; ++i) agree.publish(static_cast<std::uint64_t>(i) * 7U + 1U);
    for (auto& t : followers) t.join();
    for (int r = 1; r < 3; ++r) {
        const auto& v = seen[static_cast<std::size_t>(r)];
        SEPPIA_TEST_EQ(v.size(), static_cast<std::size_t>(k_values));
        for (int i = 0; i < k_values; ++i) {
            SEPPIA_TEST_EQ(v[static_cast<std::size_t>(i)], static_cast<std::uint64_t>(i) * 7U + 1U);
        }
    }
}

void test_abort_wakes_blocked_follower() {
    q4::TpAgree agree(2);
    std::atomic<bool> threw{false};
    std::thread follower([&] {
        try {
            (void)agree.follow(1);
        } catch (const q4::TpAborted&) {
            threw.store(true);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    agree.abort();
    follower.join();
    SEPPIA_TEST_CHECK(threw.load());
}

void test_abort_discards_pending_and_clear_rearms() {
    q4::TpAgree agree(2);
    agree.publish(11);
    agree.abort();
    SEPPIA_TEST_THROWS((void)agree.follow(1), q4::TpAborted);
    agree.clear();
    agree.publish(22);
    SEPPIA_TEST_EQ(agree.follow(1), std::uint64_t{22});
}

void test_rank_bounds() {
    q4::TpAgree two(2);
    SEPPIA_TEST_THROWS((void)two.follow(0), std::runtime_error);
    SEPPIA_TEST_THROWS((void)two.follow(2), std::runtime_error);

    q4::TpAgree clamped(9);
    clamped.publish(5);
    SEPPIA_TEST_EQ(clamped.follow(q4::k_tp_max_ranks - 1), std::uint64_t{5});
    SEPPIA_TEST_THROWS((void)clamped.follow(q4::k_tp_max_ranks), std::runtime_error);

    q4::TpAgree solo(0);
    solo.publish(1);
    SEPPIA_TEST_THROWS((void)solo.follow(1), std::runtime_error);
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4_tp_agree", [] {
        test_followers_see_publish_order();
        test_abort_wakes_blocked_follower();
        test_abort_discards_pending_and_clear_rearms();
        test_rank_bounds();
    });
}
