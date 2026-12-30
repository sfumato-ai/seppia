#include "contract_runtime.h"
#include "engine/idle_clock.h"
#include "engine/loop.h"
#include "test_support.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace {

using namespace seppia;
using namespace std::chrono_literals;

void test_idle_clock_schedule() {
    const std::chrono::steady_clock::time_point t0{1h};

    engine::IdleClock off{};
    off.on_work(t0);
    SEPPIA_TEST_CHECK(!off.until_pulse(t0).has_value());

    engine::IdleClock clock{};
    clock.hold = 10s;
    SEPPIA_TEST_CHECK(!clock.until_pulse(t0).has_value());

    clock.on_work(t0);
    SEPPIA_TEST_CHECK(clock.until_pulse(t0) == engine::IdleClock::k_settle);
    SEPPIA_TEST_CHECK(clock.until_pulse(t0 + 1s) == 0ms);

    clock.on_pulse(t0 + 1s, true);
    SEPPIA_TEST_CHECK(clock.until_pulse(t0 + 1s) == engine::IdleClock::k_period);

    clock.on_work(t0 + 2s);
    SEPPIA_TEST_CHECK(clock.until_pulse(t0 + 2s) == 2000ms);
    clock.on_work(t0 + 3900ms);
    SEPPIA_TEST_CHECK(clock.until_pulse(t0 + 3900ms) == engine::IdleClock::k_settle);

    SEPPIA_TEST_CHECK(clock.until_pulse(t0 + 13s) == 0ms);
    SEPPIA_TEST_CHECK(!clock.until_pulse(t0 + 14s).has_value());

    clock.on_work(t0 + 20s);
    clock.on_pulse(t0 + 29s, true);
    SEPPIA_TEST_CHECK(!clock.until_pulse(t0 + 29s).has_value());

    clock.on_work(t0 + 40s);
    clock.release();
    SEPPIA_TEST_CHECK(!clock.until_pulse(t0 + 41s).has_value());

    clock.on_work(t0 + 50s);
    clock.on_pulse(t0 + 51s, false);
    clock.on_work(t0 + 52s);
    SEPPIA_TEST_CHECK(!clock.until_pulse(t0 + 60s).has_value());
}

struct PulseState {
    std::mutex mu;
    std::condition_variable cv;
    int pulses = 0;
    int overlaps = 0;
    bool is_generating = false;
};

struct PulseDevice final : engine::LoopDevice {
    PulseState& state;
    bool is_raised;

    PulseDevice(PulseState& shared, bool raised) : state(shared), is_raised(raised) {}

    bool pulse_clock() noexcept override {
        {
            std::lock_guard lock(state.mu);
            ++state.pulses;
            if (state.is_generating) ++state.overlaps;
        }
        state.cv.notify_all();
        return is_raised;
    }
};

struct PulseLoop {
    PulseState state{};
    test::ContractRuntime runtime;
    engine::Loop loop;

    PulseLoop(const test::ContractConfig& cfg, int hold_ms, bool is_raised)
        : runtime(cfg),
          loop(runtime, nullptr, nullptr, engine::LoopConfig{.idle_clock_hold_ms = hold_ms},
               std::make_unique<PulseDevice>(state, is_raised)) {}

    int pulses() {
        std::lock_guard lock(state.mu);
        return state.pulses;
    }

    bool wait_for_pulses(int count, std::chrono::milliseconds timeout) {
        std::unique_lock lock(state.mu);
        return state.cv.wait_for(lock, timeout, [&] { return state.pulses >= count; });
    }
};

struct BusyStream final : TokenStream {
    PulseState& state;
    int remaining;

    BusyStream(PulseState& shared, int count) : state(shared), remaining(count) {}

    void on_prefill(int, int) override {
        std::lock_guard lock(state.mu);
        state.is_generating = true;
    }
    bool on_tokens(std::span<const int32_t> tokens) override {
        remaining -= static_cast<int>(tokens.size());
        std::lock_guard lock(state.mu);
        state.is_generating = remaining > 0;
        return true;
    }
};

void test_worker_pulses_only_while_idle() {
    test::ContractConfig cfg{};
    cfg.token_delay_s = 0.1;
    PulseLoop run(cfg, 60000, true);

    const std::vector<int32_t> ids{1, 2, 3, 4};
    Prompt prompt{};
    prompt.ids = ids;
    BusyStream sink(run.state, 8);
    const GenerateStats stats = run.loop.generate(prompt, 8, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(stats.generated_tokens, 8);
    SEPPIA_TEST_CHECK(run.wait_for_pulses(run.pulses() + 1, 10s));
    run.loop.stop();
    SEPPIA_TEST_EQ(run.state.overlaps, 0);
}

void test_worker_stops_after_release_or_failure() {
    PulseLoop off(test::ContractConfig{}, 0, true);
    PulseLoop released(test::ContractConfig{}, 60000, true);
    released.loop.clear_caches(tier::TierMask::l1_vram);
    const int pulses_at_release = released.pulses();
    PulseLoop failing(test::ContractConfig{}, 60000, false);
    SEPPIA_TEST_CHECK(failing.wait_for_pulses(1, 10s));
    SEPPIA_TEST_CHECK(!failing.wait_for_pulses(2, 3500ms));
    SEPPIA_TEST_EQ(off.pulses(), 0);
    SEPPIA_TEST_EQ(released.pulses(), pulses_at_release);
}

}  // namespace

int main() {
    return seppia::test::run("engine_idle_clock", [] {
        test_idle_clock_schedule();
        test_worker_pulses_only_while_idle();
        test_worker_stops_after_release_or_failure();
    });
}
