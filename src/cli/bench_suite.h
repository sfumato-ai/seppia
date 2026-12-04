#pragma once

#include "seppia/engine.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::bench {

inline constexpr std::string_view k_suite_version = "v3.3";
inline constexpr std::string_view k_base_url =
    "https://huggingface.co/datasets/Francesco/llm-serving-bench/resolve/v3.3";
inline constexpr std::array<std::string_view, 4> k_suite_files = {
    "short.jsonl",
    "code.jsonl",
    "agent.jsonl",
    "long.jsonl",
};

struct WindowSpec {
    std::string label;
    int tokens = 0;
};

inline constexpr std::array<std::pair<std::string_view, int>, 6> k_default_windows = {{
    {"4K", 4096},
    {"8K", 8192},
    {"16K", 16384},
    {"32K", 32768},
    {"224K", 229376},
    {"512K", 512000},
}};

struct SuiteMask {
    bool smoke = false;
    bool run_short = false;
    bool run_code = false;
    bool run_agent = false;
    bool run_long = false;
};

struct ShortPrompt {
    std::string id;
    std::string category;
    std::string prompt;
    int max_tokens = 256;
};

struct AgentMessage {
    std::string role;
    std::string content;
};

struct AgentSession {
    std::string id;
    std::vector<AgentMessage> messages;
    int max_tokens = 256;
};

struct LongItem {
    std::string id;
    std::string domain;
    std::string question;
    std::vector<std::pair<std::string, std::string>> choices;
    std::string answer;
    std::string context;
    int max_tokens = 256;
};

struct SuiteData {
    std::vector<ShortPrompt> short_prompts;
    std::vector<ShortPrompt> code_prompts;
    std::vector<AgentSession> agent_sessions;
    std::vector<LongItem> long_items;
};

struct RunConfig {
    double temperature = 0.0;
    std::string effort;
    int limit = 0;
    int max_tokens_override = 0;
    int runs = 3;
    int repeat_long = 1;
    std::vector<WindowSpec> windows;
};

struct ShortCategoryStats {
    std::string category;
    int prompt_count = 0;
    double decode_tok_s = 0.0;
    double avg_tokens_per_verify = 0.0;
    double ttft_median_ms = 0.0;
    double ttft_p90_ms = 0.0;
    long spec_rounds = 0;
    long spec_accepted_tokens = 0;
};

struct ShortResult {
    std::vector<ShortCategoryStats> categories;
    int total_prompts = 0;
    double decode_tok_s = 0.0;
    double avg_tokens_per_verify = 0.0;
    double ttft_median_ms = 0.0;
    double ttft_p90_ms = 0.0;
    long spec_rounds = 0;
    long spec_accepted_tokens = 0;
};

struct AgentResult {
    int session_count = 0;
    int turn_count = 0;
    int followup_count = 0;
    double decode_tok_s = 0.0;
    double avg_tokens_per_verify = 0.0;
    double first_ttft_median_ms = 0.0;
    double followup_ttft_median_ms = 0.0;
    double followup_reused_ratio = 0.0;
    long spec_rounds = 0;
    long spec_accepted_tokens = 0;
};

struct LongWindowStats {
    std::string label;
    int target_tokens = 0;
    bool fitted = false;
    std::string status;
    int prompt_tokens = 0;
    int runs = 0;
    double prefill_tok_s = 0.0;
    double prefill_std = 0.0;
    double ttft_ms = 0.0;
    double decode_at_depth_tok_s = 0.0;
    double decode_std = 0.0;
    double followup_ttft_ms = 0.0;
    double peak_vram_mib = 0.0;
    std::string answer;
    std::optional<bool> correct;
};

struct LongResult {
    std::vector<LongWindowStats> windows;
};

struct SuiteReport {
    std::string model_id;
    std::string gpu_name;
    int max_ctx_tokens = 0;
    std::filesystem::path bench_dir;
    std::optional<ShortResult> short_result;
    std::optional<AgentResult> agent_result;
    std::optional<LongResult> long_result;
};

using DownloadFn = std::function<void(const std::string& url, const std::filesystem::path& dst)>;

std::filesystem::path cache_dir(const std::filesystem::path& explicit_dir = {});
std::filesystem::path ensure_suite(const std::filesystem::path& explicit_dir = {},
                                   const SuiteMask& mask = {false, true, true, true, true},
                                   const DownloadFn& downloader = {});
SuiteMask parse_suite(std::string_view spec);
std::vector<WindowSpec> parse_lengths(std::string_view spec);
SuiteData load_suite(const std::filesystem::path& dir,
                     const SuiteMask& mask = {false, true, true, true, true});
std::string long_prompt(const LongItem& item, int budget_chars);
std::string parse_answer(std::string_view text);

ShortResult run_short(Engine& engine, const text::ChatFormat& fmt,
                      const std::vector<ShortPrompt>& prompts, const RunConfig& cfg);
AgentResult run_agent(Engine& engine, const text::ChatFormat& fmt,
                      const std::vector<AgentSession>& sessions, const RunConfig& cfg);
LongResult run_long(Engine& engine, const text::ChatFormat& fmt, const LongItem& item,
                    const RunConfig& cfg);

void print_report(const SuiteReport& report);
nlohmann::ordered_json report_json(const SuiteReport& report);

}
