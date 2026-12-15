#include "core/log.h"

#include "core/check.h"
#include "core/os.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <deque>
#include <atomic>
#include <functional>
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

struct SinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
};

SinkState& sink_state() {
    static SinkState st;
    return st;
}

void push_entry(std::string_view level, std::string_view message) {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    if (st.entries.size() >= k_ring_capacity) st.entries.pop_front();
    st.entries.push_back(
        Entry{st.next_seq++, os::local_time_hms_ms(), std::string(level), std::string(message)});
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
    SEPPIA_UNREACHABLE();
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

void set_sink(Sink sink) {
    auto& st = sink_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) { sink_state().echo.store(enabled); }

void emit(std::string_view word, std::string_view fields) {
    std::string line(word);
    if (!fields.empty()) {
        line += ' ';
        line += fields;
    }
    push_entry("info", line);

    auto& st = sink_state();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.sink) st.sink(word, fields);
    }
    if (!st.echo.load()) return;

    line += '\n';
    std::fwrite(line.data(), 1, line.size(), stderr);
}

void progress(std::string_view word, std::string_view fields) {
    auto& st = sink_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.sink) st.sink(word, fields);
}

void info(std::string_view msg) {
    push_entry("info", msg);
    if (!sink_state().echo.load()) return;
    spdlog::info("{}", msg);
}

void warn(std::string_view msg) {
    push_entry("warn", msg);
    if (!sink_state().echo.load()) return;
    spdlog::warn("{}", msg);
}

void error(std::string_view msg) {
    push_entry("error", msg);
    if (!sink_state().echo.load()) return;
    spdlog::error("{}", msg);
}

void record(std::string_view level, std::string_view msg) { push_entry(level, msg); }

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
