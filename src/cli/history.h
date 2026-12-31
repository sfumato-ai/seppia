#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli::history {

enum class OpencodeSchema : uint8_t {
    none = 0,
    db_v1,
    db_v2,
    storage,
};

constexpr std::string_view name_of(OpencodeSchema schema) noexcept {
    switch (schema) {
        case OpencodeSchema::none: return "none";
        case OpencodeSchema::db_v1: return "db_v1";
        case OpencodeSchema::db_v2: return "db_v2";
        case OpencodeSchema::storage: return "storage";
    }
    return "none";
}

struct Filter {
    int64_t cutoff_ms = 0;
    bool tools = true;
    bool thinking = false;
};

struct Snippet {
    int64_t time_ms = 0;
    std::string text;
    std::string tool;
};

int64_t parse_duration_ms(std::string_view text);
int64_t parse_count(std::string_view text);
std::optional<int64_t> parse_iso8601_ms(std::string_view text);
int64_t now_ms();

constexpr int64_t clamp_cutoff_ms(int64_t now, int64_t duration_ms) noexcept {
    if (duration_ms <= 0) return now;
    if (now <= 0) {
        return (now < std::numeric_limits<int64_t>::min() + duration_ms)
                   ? std::numeric_limits<int64_t>::min()
                   : (now - duration_ms);
    }
    return duration_ms >= now ? int64_t{0} : (now - duration_ms);
}

std::string scrub(std::string_view text, std::size_t* redactions = nullptr);

std::vector<Snippet> parse_claude_line(std::string_view line, const Filter& filter);
std::optional<Snippet> parse_opencode_part(std::string_view part_json, const Filter& filter);

std::filesystem::path opencode_root();
std::filesystem::path claude_root();

OpencodeSchema probe_opencode_db(const std::filesystem::path& db);
std::vector<Snippet> read_opencode_db(const std::filesystem::path& db, const Filter& filter);
std::vector<Snippet> read_opencode_storage(const std::filesystem::path& storage,
                                           const Filter& filter);
std::vector<Snippet> read_opencode(const std::filesystem::path& root, const Filter& filter);
std::vector<Snippet> read_claude(const std::filesystem::path& projects, const Filter& filter);

}  // namespace seppia::cli::history
