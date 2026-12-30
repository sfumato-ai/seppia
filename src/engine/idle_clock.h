#pragma once

#include <algorithm>
#include <chrono>
#include <optional>

namespace seppia::engine {

struct IdleClock {
    using TimePoint = std::chrono::steady_clock::time_point;

    static constexpr std::chrono::milliseconds k_settle{250};
    static constexpr std::chrono::milliseconds k_period{3000};

    std::chrono::milliseconds hold{0};
    TimePoint hold_until{};
    TimePoint next_pulse{};

    void on_work(TimePoint now) noexcept {
        if (hold.count() <= 0) return;
        hold_until = now + hold;
        next_pulse = std::max(next_pulse, now + k_settle);
    }

    void on_pulse(TimePoint now, bool is_raised) noexcept {
        if (is_raised) next_pulse = now + k_period;
        else hold = std::chrono::milliseconds{0};
    }

    void release() noexcept { hold_until = {}; }

    std::optional<std::chrono::milliseconds> until_pulse(TimePoint now) const noexcept {
        if (hold.count() <= 0 || std::max(now, next_pulse) >= hold_until) return std::nullopt;
        return std::max(std::chrono::ceil<std::chrono::milliseconds>(next_pulse - now),
                        std::chrono::milliseconds{0});
    }
};

}  // namespace seppia::engine
