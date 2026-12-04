#include "core/host/log.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <mutex>
#include <string>

namespace seppia::log {
namespace {

constexpr std::size_t k_ring_capacity = 200;

struct RingState {
    std::mutex mu;
    std::deque<Entry> entries;
    uint64_t next_seq = 1;
};

RingState& ring_state() {
    static RingState st;
    return st;
}

std::string format_now() {
    const auto now = std::chrono::system_clock::now();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                                tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

void push_entry(std::string_view level, std::string_view message) {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    if (st.entries.size() >= k_ring_capacity) st.entries.pop_front();
    st.entries.push_back(Entry{st.next_seq++, format_now(), std::string(level), std::string(message)});
}

spdlog::level::level_enum to_spdlog(Level level) noexcept {
    switch (level) {
        case Level::trace: return spdlog::level::trace;
        case Level::debug: return spdlog::level::debug;
        case Level::info:  return spdlog::level::info;
        case Level::warn:  return spdlog::level::warn;
        case Level::error: return spdlog::level::err;
        case Level::off:   return spdlog::level::off;
    }
    return spdlog::level::info;
}

}

void init(Level level) {
    static std::once_flag once;
    std::call_once(once, [] {
        auto logger = spdlog::stderr_color_mt("seppia");
        logger->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
        spdlog::set_default_logger(std::move(logger));
    });
    set_level(level);
}

void set_level(Level level) { spdlog::set_level(to_spdlog(level)); }

void emit(std::string_view word, std::string_view fields) {
    std::string line(word);
    if (!fields.empty()) {
        line += ' ';
        line += fields;
    }
    push_entry("info", line);
    line += '\n';
    std::fwrite(line.data(), 1, line.size(), stderr);
}

void info(std::string_view msg) {
    push_entry("info", msg);
    spdlog::info("{}", msg);
}

void warn(std::string_view msg) {
    push_entry("warn", msg);
    spdlog::warn("{}", msg);
}

void error(std::string_view msg) {
    push_entry("error", msg);
    spdlog::error("{}", msg);
}

std::vector<Entry> recent(std::size_t max_entries) {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    const std::size_t count = std::min(max_entries, st.entries.size());
    const std::size_t start = st.entries.size() - count;
    return std::vector<Entry>(st.entries.begin() + static_cast<std::ptrdiff_t>(start),
                              st.entries.end());
}

void clear_recent() {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    st.entries.clear();
}

}
