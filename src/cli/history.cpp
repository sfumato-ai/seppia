#include "cli/history.h"

#include "core/os.h"
#include "core/json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace seppia::cli::history {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr std::string_view k_redacted = "[REDACTED]";
constexpr std::string_view k_blob = "[BLOB]";
constexpr std::size_t k_min_blob_bytes = 128;
constexpr std::size_t k_max_line_bytes = std::size_t{8} << 20;
constexpr int64_t k_ms_per_minute = 60'000;
constexpr int64_t k_ms_per_day = 86'400'000;

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_alnum(char c) { return is_digit(c) || is_alpha(c); }
bool is_word(char c) { return is_alnum(c) || c == '_' || c == '-'; }
bool is_b64(char c) { return is_word(c) || c == '+' || c == '/' || c == '='; }
bool is_upper_alnum(char c) { return is_digit(c) || (c >= 'A' && c <= 'Z'); }
bool is_space(char c) { return c == ' ' || c == '\t'; }
bool is_bearer(char c) { return is_b64(c) || c == '.' || c == '~'; }
bool is_value(char c) { return is_bearer(c) || c == '!' || c == '@' || c == '%'; }

std::size_t run(std::string_view s, std::size_t i, bool (*pred)(char)) {
    std::size_t n = 0;
    while (i + n < s.size() && pred(s[i + n])) ++n;
    return n;
}

bool is_mixed_alnum(std::string_view s) {
    return std::any_of(s.begin(), s.end(), is_digit) && std::any_of(s.begin(), s.end(), is_alpha);
}

struct Prefix {
    std::string_view head;
    bool (*body)(char);
    std::size_t min_body;
};

constexpr Prefix k_prefixes[] = {
    {"sk-", is_word, 20},      {"hf_", is_alnum, 20},  {"ghp_", is_alnum, 20},
    {"gho_", is_alnum, 20},    {"ghs_", is_alnum, 20}, {"ghu_", is_alnum, 20},
    {"ghr_", is_alnum, 20},    {"github_pat_", is_word, 20}, {"xoxa-", is_word, 10},
    {"xoxb-", is_word, 10},    {"xoxp-", is_word, 10}, {"xoxr-", is_word, 10},
    {"xoxs-", is_word, 10},    {"AIza", is_word, 30},
};

constexpr std::string_view k_keys[] = {
    "secret_access_key", "client_secret", "private_key", "access_key", "api_key", "api-key",
    "apikey",            "password",      "passwd",      "secret",     "token",
};

std::size_t match_prefix(std::string_view s, std::size_t i) {
    for (const Prefix& p : k_prefixes) {
        if (!s.substr(i).starts_with(p.head)) continue;
        const std::size_t n = run(s, i + p.head.size(), p.body);
        if (n >= p.min_body) return p.head.size() + n;
    }
    return 0;
}

std::size_t match_aws(std::string_view s, std::size_t i) {
    if (!s.substr(i).starts_with("AKIA") && !s.substr(i).starts_with("ASIA")) return 0;
    if (run(s, i + 4, is_upper_alnum) != 16) return 0;
    return 20;
}

std::size_t match_jwt(std::string_view s, std::size_t i) {
    std::size_t j = i;
    for (int part = 0; part < 3; ++part) {
        if (part < 2 && !s.substr(j).starts_with("eyJ")) return 0;
        const std::size_t n = run(s, j, is_word);
        if (n < 8) return 0;
        j += n;
        if (part < 2) {
            if (j >= s.size() || s[j] != '.') return 0;
            ++j;
        }
    }
    return j - i;
}

std::size_t match_pem(std::string_view s, std::size_t i) {
    if (!s.substr(i).starts_with("-----BEGIN ")) return 0;
    const std::size_t head_end = s.find("-----", i + 11);
    if (head_end == std::string_view::npos) return 0;
    if (s.substr(i, head_end - i).find("PRIVATE KEY") == std::string_view::npos) return 0;
    const std::size_t tail = s.find("-----END ", head_end + 5);
    if (tail == std::string_view::npos) return s.size() - i;
    const std::size_t tail_end = s.find("-----", tail + 9);
    if (tail_end == std::string_view::npos) return s.size() - i;
    return tail_end + 5 - i;
}

std::size_t match_data_url(std::string_view s, std::size_t i) {
    if (!parse::starts_with_icase(s.substr(i), "data:")) return 0;
    const std::size_t limit = std::min(s.size(), i + 5 + 100);
    std::size_t j = i + 5;
    while (j < limit && !is_space(s[j]) && s[j] != ',' && s[j] != '\n') ++j;
    if (j >= limit || s[j] != ',' || !s.substr(i, j - i).ends_with(";base64")) return 0;
    const std::size_t n = run(s, j + 1, is_b64);
    return n > 0 ? j + 1 + n - i : 0;
}

std::pair<std::size_t, std::size_t> match_bearer(std::string_view s, std::size_t i) {
    if (!parse::starts_with_icase(s.substr(i), "bearer")) return {0, 0};
    const std::size_t gap = run(s, i + 6, is_space);
    if (gap == 0) return {0, 0};
    const std::size_t head = 6 + gap;
    const std::size_t n = run(s, i + head, is_bearer);
    if (n < 8) return {0, 0};
    return {head, n};
}

std::pair<std::size_t, std::size_t> match_key(std::string_view s, std::size_t i) {
    for (std::string_view key : k_keys) {
        if (!parse::starts_with_icase(s.substr(i), key)) continue;
        std::size_t j = i + key.size();
        if (j < s.size() && is_word(s[j])) continue;
        if (j < s.size() && (s[j] == '"' || s[j] == '\'')) ++j;
        j += run(s, j, is_space);
        if (j >= s.size() || (s[j] != '=' && s[j] != ':')) continue;
        ++j;
        if (j < s.size() && s[j] == '=') ++j;
        j += run(s, j, is_space);
        if (j >= s.size()) continue;
        if (s[j] == '"' || s[j] == '\'') {
            const char quote = s[j];
            const std::size_t start = j + 1;
            const std::size_t end = s.find(quote, start);
            if (end == std::string_view::npos || end - start > 256) continue;
            const std::string_view value = s.substr(start, end - start);
            if (value.size() < 6 || value.find_first_of(" \t\n\\") != std::string_view::npos) continue;
            if (value[0] == '$' || value[0] == '{' || value[0] == '<' || value[0] == '%') continue;
            if (value.size() < 8 && !std::any_of(value.begin(), value.end(), is_digit)) continue;
            return {start - i, value.size()};
        }
        const std::size_t n = run(s, j, is_value);
        if (n < 6 || !is_mixed_alnum(s.substr(j, n))) continue;
        return {j - i, n};
    }
    return {0, 0};
}

int64_t days_from_civil(int64_t y, int64_t m, int64_t d) {
    y -= m <= 2 ? 1 : 0;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const int64_t yoe = y - era * 400;
    const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

bool digits(std::string_view s, std::size_t at, std::size_t n, int64_t& out) {
    if (at + n > s.size()) return false;
    out = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (!is_digit(s[at + k])) return false;
        out = out * 10 + (s[at + k] - '0');
    }
    return true;
}

std::pair<int64_t, std::string_view> split_number(std::string_view text, const char* what) {
    while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
    int64_t n = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (ec != std::errc{} || end == text.data() || n < 0) {
        throw std::invalid_argument(std::string("invalid ") + what + ": '" + std::string(text) + "'");
    }
    return {n, text.substr(static_cast<std::size_t>(end - text.data()))};
}

int64_t scaled(int64_t n, int64_t unit, std::string_view text, const char* what) {
    if (n > std::numeric_limits<int64_t>::max() / unit) {
        throw std::invalid_argument(std::string(what) + " too large: '" + std::string(text) + "'");
    }
    return n * unit;
}

std::string string_field(const Json& j, const char* key) {
    if (!j.is_object()) return {};
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

bool bool_field(const Json& j, const char* key, bool fallback = false) {
    if (!j.is_object()) return fallback;
    const auto it = j.find(key);
    return it != j.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

int64_t int64_field(const Json& j, const char* key, int64_t fallback = 0) {
    if (!j.is_object()) return fallback;
    const auto it = j.find(key);
    if (it == j.end()) return fallback;
    if (it->is_number_unsigned()) {
        const uint64_t raw = it->get<uint64_t>();
        return raw <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                   ? static_cast<int64_t>(raw)
                   : fallback;
    }
    if (it->is_number_integer()) return it->get<int64_t>();
    return fallback;
}

std::string compact_json(const Json& j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

Json parse_json_object(std::string_view text) {
    return parse::try_json_checked<Json>(text, parse::k_default_json_max_depth, k_max_line_bytes)
        .value_or(Json(Json::value_t::discarded));
}

std::string tool_text(const std::string& name, const Json* input) {
    if (!input || input->is_null()) return name;
    return name + " " + compact_json(*input);
}

std::optional<Snippet> parse_opencode_part_json(const Json& j, const Filter& filter,
                                                std::string_view fallback_type = {}) {
    if (!j.is_object()) return std::nullopt;
    std::string type = string_field(j, "type");
    if (type.empty() && !fallback_type.empty()) type = std::string(fallback_type);
    Snippet s;
    if (type == "text") {
        if (bool_field(j, "synthetic", false)) return std::nullopt;
        s.text = string_field(j, "text");
        if (s.text.empty()) s.text = string_field(j, "content");
    } else if (type == "reasoning" && filter.thinking) {
        s.text = string_field(j, "text");
        if (s.text.empty()) s.text = string_field(j, "content");
    } else if (type == "tool" && filter.tools) {
        s.tool = string_field(j, "name");
        if (s.tool.empty()) s.tool = string_field(j, "tool");
        if (s.tool.empty()) return std::nullopt;
        const Json* input = nullptr;
        if (const auto state = j.find("state"); state != j.end() && state->is_object()) {
            if (const auto in = state->find("input"); in != state->end()) input = &*in;
        } else if (const auto in = j.find("input"); in != j.end()) {
            input = &*in;
        }
        s.text = tool_text(s.tool, input);
    }
    if (s.text.empty()) return std::nullopt;
    return s;
}

void parse_opencode_message_content(const Json& msg, int64_t time_ms, const Filter& filter,
                                    std::vector<Snippet>& out) {
    if (!msg.is_object()) return;
    const auto content = msg.find("content");
    if (content == msg.end()) return;
    if (content->is_string()) {
        std::string text = content->get<std::string>();
        if (!text.empty()) out.push_back({time_ms, std::move(text), {}});
        return;
    }
    if (!content->is_array()) return;
    for (const Json& part : *content) {
        if (std::optional<Snippet> s = parse_opencode_part_json(part, filter)) {
            s->time_ms = time_ms;
            out.push_back(std::move(*s));
        }
    }
}

void newest_first(std::vector<Snippet>& snippets) {
    std::stable_sort(snippets.begin(), snippets.end(),
                     [](const Snippet& a, const Snippet& b) { return a.time_ms > b.time_ms; });
}

struct Sqlite {
    using OpenFn = int (*)(const char*, void**, int, const char*);
    using PrepareFn = int (*)(void*, const char*, int, void**, const char**);
    using BindFn = int (*)(void*, int, long long);
    using StepFn = int (*)(void*);
    using TextFn = const unsigned char* (*)(void*, int);
    using BytesFn = int (*)(void*, int);
    using Int64Fn = long long (*)(void*, int);
    using FinalizeFn = int (*)(void*);
    using CloseFn = int (*)(void*);
    using ErrmsgFn = const char* (*)(void*);
    using BusyTimeoutFn = int (*)(void*, int);

    OpenFn open = nullptr;
    PrepareFn prepare = nullptr;
    BindFn bind = nullptr;
    StepFn step = nullptr;
    TextFn text = nullptr;
    BytesFn bytes = nullptr;
    Int64Fn int64 = nullptr;
    FinalizeFn finalize = nullptr;
    CloseFn close = nullptr;
    ErrmsgFn errmsg = nullptr;
    BusyTimeoutFn busy_timeout = nullptr;

    std::string column_text(void* stmt, int col) const {
        const unsigned char* p = text(stmt, col);
        const int n = bytes(stmt, col);
        return p && n > 0 ? std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(n))
                          : std::string{};
    }
};

constexpr int k_sqlite_ok = 0;
constexpr int k_sqlite_row = 100;
constexpr int k_sqlite_done = 101;
constexpr int k_sqlite_readonly = 1;
constexpr int k_sqlite_busy_timeout_ms = 200;

template <class Fn>
bool resolve(void* lib, const char* name, Fn& fn) {
    fn = reinterpret_cast<Fn>(os::library_symbol(lib, name));
    return fn != nullptr;
}

std::optional<Sqlite> load_sqlite() {
    void* lib = os::open_library({"libsqlite3.so.0", "libsqlite3.so", "libsqlite3.dylib",
                                  "/usr/lib/libsqlite3.dylib", "winsqlite3.dll", "sqlite3.dll"});
    if (!lib) return std::nullopt;
    Sqlite s;
    const bool has_close =
        resolve(lib, "sqlite3_close_v2", s.close) || resolve(lib, "sqlite3_close", s.close);
    const bool ok = has_close && resolve(lib, "sqlite3_open_v2", s.open) &&
                    resolve(lib, "sqlite3_prepare_v2", s.prepare) &&
                    resolve(lib, "sqlite3_bind_int64", s.bind) &&
                    resolve(lib, "sqlite3_step", s.step) &&
                    resolve(lib, "sqlite3_column_text", s.text) &&
                    resolve(lib, "sqlite3_column_bytes", s.bytes) &&
                    resolve(lib, "sqlite3_column_int64", s.int64) &&
                    resolve(lib, "sqlite3_finalize", s.finalize);
    if (!ok) return std::nullopt;
    (void)resolve(lib, "sqlite3_errmsg", s.errmsg);
    (void)resolve(lib, "sqlite3_busy_timeout", s.busy_timeout);
    return s;
}

const Sqlite* sqlite() {
    static const std::optional<Sqlite> lib = load_sqlite();
    return lib ? &*lib : nullptr;
}

std::string sqlite_error(const Sqlite* api, void* conn, int rc) {
    if (api != nullptr && api->errmsg != nullptr && conn != nullptr) {
        if (const char* msg = api->errmsg(conn); msg != nullptr && msg[0] != '\0') {
            return std::string(msg) + " (sqlite rc=" + std::to_string(rc) + ")";
        }
    }
    return "sqlite error " + std::to_string(rc);
}

struct Handle {
    void* ptr = nullptr;
    int (*release)(void*) = nullptr;

    Handle() noexcept = default;
    explicit Handle(int (*fn)(void*)) noexcept : release(fn) {}
    ~Handle() noexcept { reset(); }

    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), release(std::exchange(other.release, nullptr)) {}
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = std::exchange(other.ptr, nullptr);
            release = std::exchange(other.release, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr && release != nullptr) {
            (void)release(std::exchange(ptr, nullptr));
        }
    }
};

struct PreparedOpencodeDb {
    const Sqlite* api = nullptr;
    OpencodeSchema schema = OpencodeSchema::none;
    Handle conn;
    Handle parts_stmt;
    Handle inline_stmt;
};

PreparedOpencodeDb prepare_opencode_db(const fs::path& db) {
    const std::string db_utf8 = os::path_utf8(db);
    const Sqlite* api = sqlite();
    if (!api) {
        throw std::runtime_error(db_utf8 + ": libsqlite3 not available");
    }
    std::error_code ec;
    const fs::file_status st = fs::status(db, ec);
    if (ec) {
        throw std::runtime_error(db_utf8 + ": " + ec.message());
    }
    if (!fs::is_regular_file(st)) {
        throw std::runtime_error(db_utf8 + ": not a regular file");
    }

    PreparedOpencodeDb prepared{};
    prepared.api = api;
    prepared.conn = Handle(api->close);
    const int open_rc = api->open(db_utf8.c_str(), &prepared.conn.ptr, k_sqlite_readonly, nullptr);
    if (open_rc != k_sqlite_ok || prepared.conn.ptr == nullptr) {
        const std::string detail = sqlite_error(api, prepared.conn.ptr, open_rc);
        throw std::runtime_error(db_utf8 + ": failed to open SQLite database: " + detail);
    }
    if (api->busy_timeout != nullptr) {
        (void)api->busy_timeout(prepared.conn.ptr, k_sqlite_busy_timeout_ms);
    }

    bool has_part = false;
    bool has_message = false;
    bool has_session_part = false;
    bool has_session_message = false;
    {
        Handle master_stmt(api->finalize);
        constexpr const char* k_master_query =
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')";
        const int prep_rc =
            api->prepare(prepared.conn.ptr, k_master_query, -1, &master_stmt.ptr, nullptr);
        if (prep_rc != k_sqlite_ok || master_stmt.ptr == nullptr) {
            throw std::runtime_error(db_utf8 + ": failed inspecting schema: " +
                                     sqlite_error(api, prepared.conn.ptr, prep_rc));
        }
        int step_rc = k_sqlite_ok;
        while ((step_rc = api->step(master_stmt.ptr)) == k_sqlite_row) {
            const std::string name = api->column_text(master_stmt.ptr, 0);
            if (name == "part") has_part = true;
            else if (name == "message") has_message = true;
            else if (name == "session_part") has_session_part = true;
            else if (name == "session_message") has_session_message = true;
        }
        if (step_rc != k_sqlite_done) {
            throw std::runtime_error(db_utf8 + ": failed reading sqlite_master: " +
                                     sqlite_error(api, prepared.conn.ptr, step_rc));
        }
    }

    if (has_session_part && has_session_message) {
        prepared.schema = OpencodeSchema::db_v2;
        prepared.parts_stmt = Handle(api->finalize);
        constexpr const char* k_v2_parts_query =
            "SELECT p.type, p.data, m.time_created "
            "FROM session_part p "
            "JOIN session_message m ON m.id = p.message_id "
            "WHERE m.type = 'assistant' AND m.time_created >= ?1 "
            "ORDER BY m.time_created DESC, p.session_id ASC, p.message_id ASC, p.ordinal ASC";
        const int parts_rc =
            api->prepare(prepared.conn.ptr, k_v2_parts_query, -1, &prepared.parts_stmt.ptr, nullptr);
        if (parts_rc != k_sqlite_ok || prepared.parts_stmt.ptr == nullptr) {
            throw std::runtime_error(db_utf8 + ": invalid OpenCode v2 session_part schema: " +
                                     sqlite_error(api, prepared.conn.ptr, parts_rc));
        }
        prepared.inline_stmt = Handle(api->finalize);
        constexpr const char* k_v2_inline_query =
            "SELECT m.data, m.time_created "
            "FROM session_message m "
            "WHERE m.type = 'assistant' AND m.time_created >= ?1 "
            "AND NOT EXISTS (SELECT 1 FROM session_part sp WHERE sp.message_id = m.id) "
            "ORDER BY m.time_created DESC, m.id ASC";
        const int inline_rc = api->prepare(prepared.conn.ptr, k_v2_inline_query, -1,
                                           &prepared.inline_stmt.ptr, nullptr);
        if (inline_rc != k_sqlite_ok || prepared.inline_stmt.ptr == nullptr) {
            throw std::runtime_error(db_utf8 + ": invalid OpenCode v2 session_message schema: " +
                                     sqlite_error(api, prepared.conn.ptr, inline_rc));
        }
        return prepared;
    }

    if (has_part && has_message) {
        prepared.schema = OpencodeSchema::db_v1;
        prepared.parts_stmt = Handle(api->finalize);
        constexpr const char* k_v1_query =
            "SELECT m.data, p.data, m.time_created "
            "FROM part p JOIN message m ON m.id = p.message_id "
            "WHERE m.time_created >= ?1 ORDER BY m.time_created DESC, p.id ASC";
        const int parts_rc =
            api->prepare(prepared.conn.ptr, k_v1_query, -1, &prepared.parts_stmt.ptr, nullptr);
        if (parts_rc != k_sqlite_ok || prepared.parts_stmt.ptr == nullptr) {
            throw std::runtime_error(db_utf8 + ": invalid OpenCode v1 schema: " +
                                     sqlite_error(api, prepared.conn.ptr, parts_rc));
        }
        return prepared;
    }

    throw std::runtime_error(
        db_utf8 +
        ": unrecognized OpenCode database schema (expected part+message or session_part+session_message)");
}

std::vector<fs::path> children(const fs::path& dir, bool dirs, bool allow_missing) {
    std::vector<fs::path> out;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        if (allow_missing && ec == std::errc::no_such_file_or_directory) return out;
        throw std::runtime_error(os::path_utf8(dir) + ": " + ec.message());
    }
    for (fs::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) throw std::runtime_error(os::path_utf8(dir) + ": " + ec.message());
        std::error_code entry_ec;
        const bool match = dirs ? it->is_directory(entry_ec) : it->is_regular_file(entry_ec);
        if (entry_ec) {
            if (entry_ec == std::errc::no_such_file_or_directory) continue;
            throw std::runtime_error(os::path_utf8(it->path()) + ": " + entry_ec.message());
        }
        if (match) out.push_back(it->path());
    }
    if (ec) throw std::runtime_error(os::path_utf8(dir) + ": " + ec.message());
    std::sort(out.begin(), out.end());
    return out;
}

bool is_stale(const fs::path& file, const Filter& filter) {
    std::error_code ec;
    const auto mtime = fs::last_write_time(file, ec);
    if (ec) return false;
    const int64_t age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               fs::file_time_type::clock::now() - mtime)
                               .count();
    const int64_t now = now_ms();
    if (filter.cutoff_ms > now) {
        if (filter.cutoff_ms > 0 && now < std::numeric_limits<int64_t>::min() + filter.cutoff_ms) {
            return true;
        }
        const int64_t diff = now - filter.cutoff_ms;
        return age_ms > diff + k_ms_per_day;
    }
    if (filter.cutoff_ms < 0 && now > std::numeric_limits<int64_t>::max() + filter.cutoff_ms) {
        return false;
    }
    const int64_t diff = now - filter.cutoff_ms;
    if (diff >= std::numeric_limits<int64_t>::max() - k_ms_per_day) return false;
    return age_ms > diff + k_ms_per_day;
}

}  // namespace

int64_t parse_duration_ms(std::string_view text) {
    const auto [n, unit] = split_number(text, "duration");
    int64_t ms = 0;
    if (unit == "ms") ms = 1;
    else if (unit == "s") ms = 1000;
    else if (unit == "m") ms = k_ms_per_minute;
    else if (unit == "h") ms = 60 * k_ms_per_minute;
    else if (unit == "d") ms = k_ms_per_day;
    else if (unit == "w") ms = 7 * k_ms_per_day;
    else throw std::invalid_argument("invalid duration: '" + std::string(text) + "' (use e.g. 90d, 12h, 45m, 2w)");
    return scaled(n, ms, text, "duration");
}

int64_t parse_count(std::string_view text) {
    const auto [n, unit] = split_number(text, "count");
    int64_t mult = 1;
    if (unit.empty()) mult = 1;
    else if (unit == "k" || unit == "K") mult = 1'000;
    else if (unit == "m" || unit == "M") mult = 1'000'000;
    else if (unit == "g" || unit == "G" || unit == "b" || unit == "B") mult = 1'000'000'000;
    else throw std::invalid_argument("invalid count: '" + std::string(text) + "' (use e.g. 16M, 500k)");
    return scaled(n, mult, text, "count");
}

std::optional<int64_t> parse_iso8601_ms(std::string_view s) {
    int64_t y = 0, mo = 0, d = 0, h = 0, mi = 0, sec = 0;
    if (!digits(s, 0, 4, y) || s.size() < 19 || s[4] != '-' || !digits(s, 5, 2, mo) || s[7] != '-' ||
        !digits(s, 8, 2, d) || (s[10] != 'T' && s[10] != 't' && s[10] != ' ') ||
        !digits(s, 11, 2, h) || s[13] != ':' || !digits(s, 14, 2, mi) || s[16] != ':' ||
        !digits(s, 17, 2, sec)) {
        return std::nullopt;
    }
    if (mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || sec > 60) return std::nullopt;
    std::size_t i = 19;
    int64_t frac = 0;
    if (i < s.size() && (s[i] == '.' || s[i] == ',')) {
        ++i;
        int64_t scale = 100;
        const std::size_t start = i;
        while (i < s.size() && is_digit(s[i])) {
            frac += (s[i] - '0') * scale;
            scale /= 10;
            ++i;
        }
        if (i == start) return std::nullopt;
    }
    int64_t offset_min = 0;
    if (i < s.size()) {
        if (s[i] == 'Z' || s[i] == 'z') {
            ++i;
        } else if (s[i] == '+' || s[i] == '-') {
            const int64_t sign = s[i] == '-' ? -1 : 1;
            int64_t oh = 0, om = 0;
            if (!digits(s, i + 1, 2, oh)) return std::nullopt;
            i += 3;
            if (i < s.size() && s[i] == ':') ++i;
            if (!digits(s, i, 2, om)) return std::nullopt;
            i += 2;
            offset_min = sign * (oh * 60 + om);
        } else {
            return std::nullopt;
        }
    }
    if (i != s.size()) return std::nullopt;
    const int64_t days = days_from_civil(y, mo, d);
    const int64_t secs = days * 86'400 + h * 3600 + mi * 60 + sec - offset_min * 60;
    return secs * 1000 + frac;
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string scrub(std::string_view s, std::size_t* redactions) {
    std::string out;
    out.reserve(s.size());
    std::size_t hits = 0;
    std::size_t plain_until = 0;
    std::size_t i = 0;
    while (i < s.size()) {
        const bool boundary = i == 0 || !is_alnum(s[i - 1]);
        std::size_t n = 0;
        if (boundary) {
            n = match_pem(s, i);
            if (!n) n = match_jwt(s, i);
            if (!n) n = match_prefix(s, i);
            if (!n) n = match_aws(s, i);
            if (n) {
                out += k_redacted;
                ++hits;
                i += n;
                continue;
            }
            if (const auto [head, len] = match_bearer(s, i); len) {
                out.append(s.substr(i, head));
                out += k_redacted;
                ++hits;
                i += head + len;
                continue;
            }
            if (const auto [head, len] = match_key(s, i); len) {
                out.append(s.substr(i, head));
                out += k_redacted;
                ++hits;
                i += head + len;
                continue;
            }
            if (const std::size_t url = match_data_url(s, i); url) {
                out += k_blob;
                ++hits;
                i += url;
                continue;
            }
        }
        if (i >= plain_until && is_b64(s[i]) && (i == 0 || !is_b64(s[i - 1]))) {
            n = run(s, i, is_b64);
            if (n >= k_min_blob_bytes && is_mixed_alnum(s.substr(i, n))) {
                out += k_blob;
                ++hits;
                i += n;
                continue;
            }
            plain_until = i + n;
        }
        out += s[i++];
    }
    if (redactions) *redactions += hits;
    return out;
}

std::vector<Snippet> parse_claude_line(std::string_view line, const Filter& filter) {
    std::vector<Snippet> out;
    if (line.size() > k_max_line_bytes || line.find("\"assistant\"") == std::string_view::npos) {
        return out;
    }
    const Json j = parse_json_object(line);
    if (!j.is_object() || string_field(j, "type") != "assistant") return out;
    const std::optional<int64_t> ts = parse_iso8601_ms(string_field(j, "timestamp"));
    if (!ts || *ts < filter.cutoff_ms) return out;
    const auto msg = j.find("message");
    if (msg == j.end() || !msg->is_object()) return out;
    const auto content = msg->find("content");
    if (content == msg->end()) return out;
    if (content->is_string()) {
        out.push_back({*ts, content->get<std::string>(), {}});
    } else if (content->is_array()) {
        for (const Json& block : *content) {
            const std::string type = string_field(block, "type");
            if (type == "text") {
                out.push_back({*ts, string_field(block, "text"), {}});
            } else if (type == "thinking" && filter.thinking) {
                out.push_back({*ts, string_field(block, "thinking"), {}});
            } else if (type == "tool_use" && filter.tools) {
                const std::string name = string_field(block, "name");
                const auto input = block.find("input");
                out.push_back({*ts, tool_text(name, input != block.end() ? &*input : nullptr), name});
            }
        }
    }
    std::erase_if(out, [](const Snippet& s) { return s.text.empty(); });
    return out;
}

std::optional<Snippet> parse_opencode_part(std::string_view part_json, const Filter& filter) {
    return parse_opencode_part_json(parse_json_object(part_json), filter);
}

fs::path opencode_root() {
    if (const std::string xdg = os::env_var("XDG_DATA_HOME"); !xdg.empty()) {
        return os::path_from_utf8(xdg) / "opencode";
    }
    const fs::path home = os::home_dir();
    if (home.empty()) return {};
    return home / ".local" / "share" / "opencode";
}

fs::path claude_root() {
    const fs::path home = os::home_dir();
    if (home.empty()) return {};
    return home / ".claude" / "projects";
}

OpencodeSchema probe_opencode_db(const fs::path& db) { return prepare_opencode_db(db).schema; }

std::vector<Snippet> read_opencode_db(const fs::path& db, const Filter& filter) {
    const PreparedOpencodeDb prepared = prepare_opencode_db(db);
    const Sqlite* api = prepared.api;
    const std::string db_utf8 = os::path_utf8(db);
    std::vector<Snippet> out;

    if (prepared.schema == OpencodeSchema::db_v1) {
        const int bind_rc = api->bind(prepared.parts_stmt.ptr, 1, filter.cutoff_ms);
        if (bind_rc != k_sqlite_ok) {
            throw std::runtime_error(db_utf8 + ": failed binding cutoff: " +
                                     sqlite_error(api, prepared.conn.ptr, bind_rc));
        }
        std::string last_msg;
        bool assistant = false;
        int rc = k_sqlite_ok;
        while ((rc = api->step(prepared.parts_stmt.ptr)) == k_sqlite_row) {
            std::string msg = api->column_text(prepared.parts_stmt.ptr, 0);
            if (msg != last_msg) {
                assistant = string_field(parse_json_object(msg), "role") == "assistant";
                last_msg = std::move(msg);
            }
            if (!assistant) continue;
            if (std::optional<Snippet> s =
                    parse_opencode_part(api->column_text(prepared.parts_stmt.ptr, 1), filter)) {
                s->time_ms = api->int64(prepared.parts_stmt.ptr, 2);
                out.push_back(std::move(*s));
            }
        }
        if (rc != k_sqlite_done) {
            throw std::runtime_error(db_utf8 + ": failed reading OpenCode v1 history: " +
                                     sqlite_error(api, prepared.conn.ptr, rc));
        }
        newest_first(out);
        return out;
    }

    const int bind_parts_rc = api->bind(prepared.parts_stmt.ptr, 1, filter.cutoff_ms);
    if (bind_parts_rc != k_sqlite_ok) {
        throw std::runtime_error(db_utf8 + ": failed binding v2 parts cutoff: " +
                                 sqlite_error(api, prepared.conn.ptr, bind_parts_rc));
    }
    int rc = k_sqlite_ok;
    while ((rc = api->step(prepared.parts_stmt.ptr)) == k_sqlite_row) {
        const std::string fallback_type = api->column_text(prepared.parts_stmt.ptr, 0);
        const std::string part_json = api->column_text(prepared.parts_stmt.ptr, 1);
        if (std::optional<Snippet> s =
                parse_opencode_part_json(parse_json_object(part_json), filter, fallback_type)) {
            s->time_ms = api->int64(prepared.parts_stmt.ptr, 2);
            out.push_back(std::move(*s));
        }
    }
    if (rc != k_sqlite_done) {
        throw std::runtime_error(db_utf8 + ": failed reading OpenCode v2 parts: " +
                                 sqlite_error(api, prepared.conn.ptr, rc));
    }

    const int bind_inline_rc = api->bind(prepared.inline_stmt.ptr, 1, filter.cutoff_ms);
    if (bind_inline_rc != k_sqlite_ok) {
        throw std::runtime_error(db_utf8 + ": failed binding v2 inline cutoff: " +
                                 sqlite_error(api, prepared.conn.ptr, bind_inline_rc));
    }
    while ((rc = api->step(prepared.inline_stmt.ptr)) == k_sqlite_row) {
        const Json msg = parse_json_object(api->column_text(prepared.inline_stmt.ptr, 0));
        const int64_t time_ms = api->int64(prepared.inline_stmt.ptr, 1);
        parse_opencode_message_content(msg, time_ms, filter, out);
    }
    if (rc != k_sqlite_done) {
        throw std::runtime_error(db_utf8 + ": failed reading OpenCode v2 messages: " +
                                 sqlite_error(api, prepared.conn.ptr, rc));
    }

    newest_first(out);
    return out;
}

std::vector<Snippet> read_opencode_storage(const fs::path& storage, const Filter& filter) {
    std::vector<Snippet> out;
    for (const fs::path& session : children(storage / "message", true, true)) {
        for (const fs::path& file : children(session, false, true)) {
            if (file.extension() != ".json") continue;
            Json msg;
            try {
                msg = parse_json_object(os::read_text(file));
            } catch (const std::exception&) {
                continue;
            }
            if (string_field(msg, "role") != "assistant") continue;
            int64_t created = 0;
            if (const auto t = msg.find("time"); t != msg.end() && t->is_object()) {
                created = int64_field(*t, "created", 0);
            }
            if (created < filter.cutoff_ms) continue;
            std::string id = string_field(msg, "id");
            if (id.empty()) id = os::path_utf8(file.stem());
            for (const fs::path& part :
                 children(storage / "part" / os::path_from_utf8(id), false, true)) {
                if (part.extension() != ".json") continue;
                try {
                    if (std::optional<Snippet> s =
                            parse_opencode_part(os::read_text(part), filter)) {
                        s->time_ms = created;
                        out.push_back(std::move(*s));
                    }
                } catch (const std::exception&) {
                }
            }
        }
    }
    newest_first(out);
    return out;
}

std::vector<Snippet> read_opencode(const fs::path& root, const Filter& filter) {
    const fs::path db = root / "opencode.db";
    std::error_code ec;
    const bool db_exists = fs::exists(db, ec);
    if (ec) {
        throw std::runtime_error(os::path_utf8(db) + ": " + ec.message());
    }
    if (db_exists) {
        return read_opencode_db(db, filter);
    }
    return read_opencode_storage(root / "storage", filter);
}

std::vector<Snippet> read_claude(const fs::path& projects, const Filter& filter) {
    std::vector<Snippet> out;
    for (const fs::path& project : children(projects, true, true)) {
        for (const fs::path& file : children(project, false, true)) {
            if (file.extension() != ".jsonl" || is_stale(file, filter)) continue;
            std::ifstream in(file, std::ios::binary);
            if (!in) {
                throw std::runtime_error(os::path_utf8(file) + ": cannot open");
            }
            std::string line;
            while (std::getline(in, line)) {
                for (Snippet& s : parse_claude_line(line, filter)) out.push_back(std::move(s));
            }
            if (in.bad() || (!in.eof() && in.fail())) {
                throw std::runtime_error(os::path_utf8(file) + ": read failed");
            }
        }
    }
    newest_first(out);
    return out;
}

}  // namespace seppia::cli::history
