#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::log {

enum class Level : uint8_t {
    trace,
    debug,
    info,
    warn,
    error,
    off,
};

struct Entry {
    uint64_t seq = 0;
    std::string time;
    std::string level;
    std::string message;
};

using Sink = std::function<void(std::string_view word, std::string_view fields)>;

void init(Level level = Level::info);
void set_sink(Sink sink);

void progress(std::string_view word, std::string_view fields);
void set_console_echo(bool enabled);
void set_level(Level level);
void emit(std::string_view word, std::string_view fields = {});
void info(std::string_view msg);
void warn(std::string_view msg);
void error(std::string_view msg);
void record(std::string_view level, std::string_view msg);

std::vector<Entry> recent(std::size_t max_entries = 200);
void clear_recent();

}
