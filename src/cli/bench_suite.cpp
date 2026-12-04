#include "cli/bench_suite.h"

#include "core/host/os.h"
#include "core/host/parse.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <unordered_map>

namespace seppia::bench {
namespace {

std::vector<std::string_view> split_csv(std::string_view sv) {
    std::vector<std::string_view> out;
    std::size_t pos = 0;
    while (pos <= sv.size()) {
        const std::size_t comma = sv.find(',', pos);
        const std::string_view part =
            parse::trim_ascii(comma == std::string_view::npos ? sv.substr(pos) : sv.substr(pos, comma - pos));
        if (!part.empty()) out.push_back(part);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

std::string to_upper(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return out;
}

int parse_positive_int(std::string_view sv, std::string_view ctx) {
    const int v = parse::number<int>(ctx, sv, sv);
    if (v <= 0) parse::fail(ctx, sv, "must be a positive integer");
    return v;
}

double median_of(std::vector<double> xs) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const std::size_t n = xs.size();
    return (n % 2 == 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

double percentile_90(std::vector<double> xs) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const std::size_t idx = std::min(xs.size() - 1, static_cast<std::size_t>(0.9 * static_cast<double>(xs.size())));
    return xs[idx];
}

double mean_of(const std::vector<double>& xs) {
    if (xs.empty()) return 0.0;
    double sum = 0.0;
    for (double x : xs) sum += x;
    return sum / static_cast<double>(xs.size());
}

double stddev_of(const std::vector<double>& xs) {
    if (xs.size() < 2) return 0.0;
    const double m = mean_of(xs);
    double sq = 0.0;
    for (double x : xs) {
        const double d = x - m;
        sq += d * d;
    }
    return std::sqrt(sq / static_cast<double>(xs.size() - 1));
}

double weighted_decode_tok_s(long decode_tokens, double decode_s) noexcept {
    return (decode_tokens > 0 && decode_s > 0.0) ? static_cast<double>(decode_tokens) / decode_s : 0.0;
}

double avg_tpv(long accepted, long rounds) noexcept {
    return rounds > 0 ? static_cast<double>(accepted + rounds) / static_cast<double>(rounds) : 0.0;
}

bool file_ready(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && std::filesystem::is_regular_file(path, ec) &&
           std::filesystem::file_size(path, ec) > 0;
}

std::vector<std::string_view> required_files(const SuiteMask& mask) {
    std::vector<std::string_view> files;
    if (mask.run_short) files.push_back("short.jsonl");
    if (mask.run_code) files.push_back("code.jsonl");
    if (mask.run_agent) files.push_back("agent.jsonl");
    if (mask.run_long) files.push_back("long.jsonl");
    return files;
}

bool all_ready(const std::filesystem::path& dir, const std::vector<std::string_view>& files) {
    return std::all_of(files.begin(), files.end(),
                       [&](std::string_view f) { return file_ready(dir / f); });
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("MultiByteToWideChar failed");
    std::wstring out(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::wstring quote_win_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    for (std::size_t i = 0; i < arg.size();) {
        std::size_t slashes = 0;
        while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
        if (i == arg.size()) {
            out.append(slashes * 2, L'\\');
            break;
        }
        if (arg[i] == L'"') {
            out.append(slashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(slashes, L'\\');
            out.push_back(arg[i]);
        }
        ++i;
    }
    out.push_back(L'"');
    return out;
}
#endif

void download_curl(const std::string& url, const std::filesystem::path& dst) {
#ifdef _WIN32
    const std::vector<std::wstring> args = {
        L"curl.exe", L"-fsSL", L"--retry", L"3", L"-o", dst.wstring(), utf8_to_wide(url),
    };
    std::wstring cmdline;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmdline.push_back(L' ');
        cmdline += quote_win_arg(args[i]);
    }
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        throw std::runtime_error("CreateProcessW(curl.exe) failed while downloading " + url +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code != 0) {
        throw std::runtime_error("failed to download " + url + " (curl.exe exit " + std::to_string(code) +
                                 "; check network or pass --bench-dir)");
    }
#else
    const std::string dst_str = dst.string();
    const pid_t pid = ::fork();
    if (pid < 0) {
        throw std::runtime_error("fork failed while downloading " + url);
    }
    if (pid == 0) {
        const char* argv[] = {"curl", "-fsSL", "--retry", "3", "-o", dst_str.c_str(), url.c_str(), nullptr};
        ::execvp("curl", const_cast<char* const*>(argv));
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("waitpid failed while downloading " + url);
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        throw std::runtime_error("failed to download " + url + " (curl exit " + std::to_string(code) +
                                 "; check network or pass --bench-dir)");
    }
#endif
}

struct PromptRun {
    GenerateStats stats{};
    std::string text;
};

PromptRun run_messages(Engine& engine, const text::ChatFormat& fmt,
                       const nlohmann::ordered_json& messages, int max_tokens,
                       const RunConfig& cfg, uint64_t seed) {
    text::ChatOptions chat_opts;
    if (!cfg.effort.empty()) chat_opts.reasoning_effort = cfg.effort;
    const text::RenderedPrompt rendered = fmt.render(messages, nlohmann::ordered_json(), chat_opts);
    const int cap = cfg.max_tokens_override > 0 ? cfg.max_tokens_override : max_tokens;

    Sampling sampling;
    sampling.temperature = static_cast<float>(cfg.temperature);
    sampling.seed = seed;

    std::vector<int32_t> out_ids;
    const std::vector<int32_t> stop = fmt.stop_ids();
    const GenerateStats st = engine.generate(
        Prompt{rendered.ids, {}}, cap, sampling, stop,
        [&](std::span<const int32_t> chunk) {
            out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
            return true;
        });

    const text::Completion comp = fmt.parse(out_ids, rendered.prefill_ids);
    std::string text = comp.content;
    if (text.empty() && !out_ids.empty()) {
        text = fmt.tokenizer().decode_lossy(out_ids);
    }
    return PromptRun{st, std::move(text)};
}

std::vector<ShortPrompt> read_short_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open benchmark file: " + path.string());
    std::vector<ShortPrompt> out;
    for (std::string line; std::getline(in, line);) {
        if (parse::trim_ascii(line).empty()) continue;
        const auto j = nlohmann::json::parse(line);
        ShortPrompt item;
        item.id = j.value("id", std::string{});
        item.category = j.at("category").get<std::string>();
        item.prompt = j.at("prompt").get<std::string>();
        item.max_tokens = j.value("max_tokens", 256);
        out.push_back(std::move(item));
    }
    return out;
}

std::vector<AgentSession> read_agent_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open benchmark file: " + path.string());
    std::vector<AgentSession> out;
    for (std::string line; std::getline(in, line);) {
        if (parse::trim_ascii(line).empty()) continue;
        const auto j = nlohmann::json::parse(line);
        AgentSession sess;
        sess.id = j.value("id", std::string{});
        sess.max_tokens = j.value("max_tokens", 256);
        for (const auto& m : j.at("messages")) {
            sess.messages.push_back(AgentMessage{
                m.at("role").get<std::string>(),
                m.at("content").get<std::string>(),
            });
        }
        out.push_back(std::move(sess));
    }
    return out;
}

std::vector<LongItem> read_long_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open benchmark file: " + path.string());
    std::vector<LongItem> out;
    for (std::string line; std::getline(in, line);) {
        if (parse::trim_ascii(line).empty()) continue;
        const auto j = nlohmann::ordered_json::parse(line);
        LongItem item;
        item.id = j.value("id", std::string{});
        item.domain = j.value("domain", std::string{});
        item.question = j.at("question").get<std::string>();
        item.answer = j.value("answer", std::string{});
        item.context = j.at("context").get<std::string>();
        item.max_tokens = j.value("max_tokens", 256);
        for (const auto& [k, v] : j.at("choices").items()) {
            item.choices.emplace_back(k, v.get<std::string>());
        }
        std::sort(item.choices.begin(), item.choices.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        out.push_back(std::move(item));
    }
    return out;
}

double calibrate_tok_per_char(const text::ChatFormat& fmt, const LongItem& item, std::string_view effort) {
    text::ChatOptions opts;
    if (!effort.empty()) opts.reasoning_effort = std::string(effort);
    auto count_tokens = [&](int chars) -> int {
        const std::string p = long_prompt(item, chars);
        const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", p}}});
        return static_cast<int>(fmt.render(msgs, nlohmann::ordered_json(), opts).ids.size());
    };
    const int hi_chars = std::min<int>(static_cast<int>(item.context.size()), 12000);
    const int lo_chars = std::min<int>(static_cast<int>(item.context.size()), 4000);
    if (hi_chars > lo_chars) {
        const int diff = count_tokens(hi_chars) - count_tokens(lo_chars);
        if (diff > 0) return static_cast<double>(diff) / static_cast<double>(hi_chars - lo_chars);
    }
    return 0.3;
}

std::string format_window_label(int tokens) {
    for (const auto& [lbl, sz] : k_default_windows) {
        if (sz == tokens) return std::string(lbl);
    }
    return std::to_string(tokens);
}

}

std::filesystem::path cache_dir(const std::filesystem::path& explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    const std::string env_cache = os::env_var("LLM_SERVING_BENCH_CACHE");
    if (!env_cache.empty()) return std::filesystem::path(env_cache);
    const std::filesystem::path home = os::home_dir();
    if (home.empty()) {
        throw std::runtime_error("HOME is not set; pass --bench-dir or set LLM_SERVING_BENCH_CACHE");
    }
    return home / ".cache" / "llm-serving-bench";
}

std::filesystem::path ensure_suite(const std::filesystem::path& explicit_dir, const SuiteMask& mask,
                                   const DownloadFn& downloader) {
    const std::vector<std::string_view> files = required_files(mask);
    std::filesystem::path dir = cache_dir(explicit_dir);
    if (files.empty()) return dir;

    if (explicit_dir.empty() && os::env_var("LLM_SERVING_BENCH_CACHE").empty() && !all_ready(dir, files)) {
        const std::filesystem::path cwd = std::filesystem::current_path();
        if (all_ready(cwd, files)) return cwd;
    }

    std::filesystem::create_directories(dir);
    const DownloadFn& fetch = downloader ? downloader : DownloadFn(download_curl);

    for (const std::string_view name : files) {
        const std::filesystem::path dst = dir / name;
        if (file_ready(dst)) continue;
        const std::filesystem::path tmp =
            dir / (std::string(name) + ".part." + std::to_string(os::process_id()));
        const std::string url = std::string(k_base_url) + "/" + std::string(name);
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        try {
            fetch(url, tmp);
            if (!file_ready(tmp)) {
                throw std::runtime_error("downloaded empty file from " + url);
            }
            os::atomic_replace(tmp, dst, true);
        } catch (...) {
            std::filesystem::remove(tmp, ec);
            throw;
        }
    }
    return dir;
}

SuiteMask parse_suite(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty() || lower == "v3" || lower == "all") {
        return SuiteMask{false, true, true, true, true};
    }
    if (lower == "smoke") {
        return SuiteMask{true, false, false, false, false};
    }
    SuiteMask mask{};
    for (const std::string_view part : split_csv(lower)) {
        if (part == "short") mask.run_short = true;
        else if (part == "code") mask.run_code = true;
        else if (part == "agent") mask.run_agent = true;
        else if (part == "long") mask.run_long = true;
        else if (part == "v3" || part == "all") {
            mask.run_short = mask.run_code = mask.run_agent = mask.run_long = true;
        } else {
            throw std::invalid_argument("unknown suite '" + std::string(part) +
                                        "' (choose from v3, all, smoke, short, code, agent, long)");
        }
    }
    if (!mask.run_short && !mask.run_code && !mask.run_agent && !mask.run_long) {
        throw std::invalid_argument("empty --suite specification");
    }
    return mask;
}

std::vector<WindowSpec> parse_lengths(std::string_view spec) {
    std::vector<WindowSpec> out;
    if (parse::trim_ascii(spec).empty()) {
        for (const auto& [lbl, tok] : k_default_windows) {
            out.push_back(WindowSpec{std::string(lbl), tok});
        }
        return out;
    }
    for (const std::string_view part : split_csv(spec)) {
        const std::string up = to_upper(part);
        bool matched = false;
        for (const auto& [lbl, tok] : k_default_windows) {
            if (up == lbl) {
                out.push_back(WindowSpec{std::string(lbl), tok});
                matched = true;
                break;
            }
        }
        if (matched) continue;
        if (up.size() > 1 && up.back() == 'K') {
            const int k = parse_positive_int(up.substr(0, up.size() - 1), "--lengths");
            if (k > 2097151) throw std::invalid_argument("--lengths value overflow: " + up);
            out.push_back(WindowSpec{up, k * 1024});
            continue;
        }
        const int tokens = parse_positive_int(part, "--lengths");
        out.push_back(WindowSpec{format_window_label(tokens), tokens});
    }
    if (out.empty()) throw std::invalid_argument("empty --lengths specification");
    return out;
}

SuiteData load_suite(const std::filesystem::path& dir, const SuiteMask& mask) {
    SuiteData data;
    if (mask.run_short) data.short_prompts = read_short_file(dir / "short.jsonl");
    if (mask.run_code) data.code_prompts = read_short_file(dir / "code.jsonl");
    if (mask.run_agent) data.agent_sessions = read_agent_file(dir / "agent.jsonl");
    if (mask.run_long) data.long_items = read_long_file(dir / "long.jsonl");
    return data;
}

std::string long_prompt(const LongItem& item, int budget_chars) {
    std::string ctx = item.context;
    if (budget_chars > 0 && static_cast<int>(ctx.size()) > budget_chars) {
        const std::size_t half = static_cast<std::size_t>(budget_chars / 2);
        ctx = ctx.substr(0, half) + ctx.substr(ctx.size() - half);
    }
    std::string choices;
    for (const auto& [k, v] : item.choices) {
        choices += "\n(" + k + ") " + v;
    }
    return "Please read the following text and answer the question below.\n\n<text>\n" + ctx +
           "\n</text>\n\nWhat is the correct answer to this question: " + item.question +
           "\nChoices:" + choices +
           "\n\nFormat your response as follows: \"The correct answer is (insert answer here)\".";
}

std::string parse_answer(std::string_view text) {
    constexpr std::string_view k_prefix = "correct answer is ";
    const std::size_t pos = text.find(k_prefix);
    if (pos == std::string_view::npos) return {};
    std::size_t i = pos + k_prefix.size();
    if (i < text.size() && text[i] == '(') ++i;
    if (i < text.size() && text[i] >= 'A' && text[i] <= 'D') {
        return std::string(1, text[i]);
    }
    return {};
}

ShortResult run_short(Engine& engine, const text::ChatFormat& fmt,
                      const std::vector<ShortPrompt>& prompts, const RunConfig& cfg) {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<const ShortPrompt*>> by_cat;
    for (const ShortPrompt& p : prompts) {
        auto [it, inserted] = by_cat.emplace(p.category, std::vector<const ShortPrompt*>{});
        if (inserted) order.push_back(p.category);
        if (cfg.limit <= 0 || static_cast<int>(it->second.size()) < cfg.limit) {
            it->second.push_back(&p);
        }
    }

    ShortResult res;
    std::vector<double> all_ttfts_ms;
    long all_dec_tokens = 0;
    double all_dec_s = 0.0;

    for (const std::string& cat : order) {
        const auto& items = by_cat[cat];
        std::vector<double> ttfts_ms;
        long dec_tokens = 0;
        double dec_s = 0.0;
        long rounds = 0;
        long accepted = 0;

        for (std::size_t idx = 0; idx < items.size(); ++idx) {
            const ShortPrompt* p = items[idx];
            const nlohmann::ordered_json msgs =
                nlohmann::ordered_json::array({{{"role", "user"}, {"content", p->prompt}}});
            const PromptRun run = run_messages(engine, fmt, msgs, p->max_tokens, cfg, static_cast<uint64_t>(idx));
            const double ttft_ms = run.stats.ttft_s * 1000.0;
            ttfts_ms.push_back(ttft_ms);
            all_ttfts_ms.push_back(ttft_ms);
            if (run.stats.generated_tokens > 1 && run.stats.decode_s > 0.0) {
                dec_tokens += static_cast<long>(run.stats.generated_tokens - 1);
                dec_s += run.stats.decode_s;
            }
            rounds += run.stats.spec_rounds;
            accepted += run.stats.spec_accepted_tokens;
        }

        ShortCategoryStats cs;
        cs.category = cat;
        cs.prompt_count = static_cast<int>(items.size());
        cs.decode_tok_s = weighted_decode_tok_s(dec_tokens, dec_s);
        cs.avg_tokens_per_verify = avg_tpv(accepted, rounds);
        cs.ttft_median_ms = median_of(ttfts_ms);
        cs.ttft_p90_ms = percentile_90(ttfts_ms);
        cs.spec_rounds = rounds;
        cs.spec_accepted_tokens = accepted;

        all_dec_tokens += dec_tokens;
        all_dec_s += dec_s;
        res.spec_rounds += rounds;
        res.spec_accepted_tokens += accepted;
        res.total_prompts += cs.prompt_count;

        std::printf("%-18s %3d prompts  decode %6.1f tok/s", cs.category.c_str(), cs.prompt_count,
                    cs.decode_tok_s);
        if (cs.spec_rounds > 0) std::printf("  %4.2f tok/verify", cs.avg_tokens_per_verify);
        std::printf("  TTFT %6.1f ms\n", cs.ttft_median_ms);
        std::fflush(stdout);
        res.categories.push_back(std::move(cs));
    }

    res.decode_tok_s = weighted_decode_tok_s(all_dec_tokens, all_dec_s);
    res.avg_tokens_per_verify = avg_tpv(res.spec_accepted_tokens, res.spec_rounds);
    res.ttft_median_ms = median_of(all_ttfts_ms);
    res.ttft_p90_ms = percentile_90(all_ttfts_ms);
    return res;
}

AgentResult run_agent(Engine& engine, const text::ChatFormat& fmt,
                      const std::vector<AgentSession>& sessions, const RunConfig& cfg) {
    const std::size_t n_sessions =
        cfg.limit > 0 ? std::min<std::size_t>(sessions.size(), static_cast<std::size_t>(cfg.limit)) : sessions.size();

    AgentResult res;
    res.session_count = static_cast<int>(n_sessions);
    std::vector<double> first_ttfts_ms;
    std::vector<double> followup_ttfts_ms;
    long dec_tokens = 0;
    double dec_s = 0.0;
    long followup_prompt_tokens = 0;
    long followup_reused_tokens = 0;

    for (std::size_t si = 0; si < n_sessions; ++si) {
        const AgentSession& s = sessions[si];
        nlohmann::ordered_json prefix = nlohmann::ordered_json::array();
        int user_turn = 0;
        for (const AgentMessage& m : s.messages) {
            prefix.push_back({{"role", m.role}, {"content", m.content}});
            if (m.role != "user") continue;

            const PromptRun run =
                run_messages(engine, fmt, prefix, s.max_tokens, cfg, static_cast<uint64_t>(si * 64 + user_turn));
            const double ttft_ms = run.stats.ttft_s * 1000.0;
            if (user_turn == 0) {
                first_ttfts_ms.push_back(ttft_ms);
            } else {
                followup_ttfts_ms.push_back(ttft_ms);
                followup_prompt_tokens += run.stats.prompt_tokens;
                followup_reused_tokens += run.stats.reused_tokens;
            }
            if (run.stats.generated_tokens > 1 && run.stats.decode_s > 0.0) {
                dec_tokens += static_cast<long>(run.stats.generated_tokens - 1);
                dec_s += run.stats.decode_s;
            }
            res.spec_rounds += run.stats.spec_rounds;
            res.spec_accepted_tokens += run.stats.spec_accepted_tokens;
            ++res.turn_count;
            ++user_turn;
        }
    }

    res.followup_count = static_cast<int>(followup_ttfts_ms.size());
    res.decode_tok_s = weighted_decode_tok_s(dec_tokens, dec_s);
    res.avg_tokens_per_verify = avg_tpv(res.spec_accepted_tokens, res.spec_rounds);
    res.first_ttft_median_ms = median_of(first_ttfts_ms);
    res.followup_ttft_median_ms = median_of(followup_ttfts_ms);
    res.followup_reused_ratio = followup_prompt_tokens > 0
                                    ? static_cast<double>(followup_reused_tokens) / static_cast<double>(followup_prompt_tokens)
                                    : 0.0;

    std::printf("agent sessions     %d turns  decode %6.1f tok/s  follow-up TTFT %6.1f ms  reuse %.1f%%\n",
                res.turn_count, res.decode_tok_s, res.followup_ttft_median_ms, res.followup_reused_ratio * 100.0);
    std::fflush(stdout);
    return res;
}

LongResult run_long(Engine& engine, const text::ChatFormat& fmt, const LongItem& item,
                    const RunConfig& cfg) {
    LongResult res;
    const std::vector<WindowSpec> windows = cfg.windows.empty() ? parse_lengths({}) : cfg.windows;
    const int max_ctx = engine.max_ctx_tokens();
    const double tok_per_char = calibrate_tok_per_char(fmt, item, cfg.effort);
    const std::size_t corpus_chars = item.context.size();
    bool ran_full_corpus = false;
    int full_corpus_tokens = 0;

    for (const WindowSpec& w : windows) {
        LongWindowStats ws;
        ws.label = w.label;
        ws.target_tokens = w.tokens;
        if (w.tokens <= 0 || (max_ctx > 0 && w.tokens > max_ctx)) {
            ws.fitted = false;
            ws.status = "does not fit";
            res.windows.push_back(std::move(ws));
            continue;
        }

        const int target_prompt = w.tokens > 2048 ? (w.tokens - 2048) : (w.tokens / 2);
        int budget_chars = std::max(1, static_cast<int>(std::lround(static_cast<double>(target_prompt) / tok_per_char)));
        const bool exceeds_corpus = corpus_chars > 0 && static_cast<std::size_t>(budget_chars) >= corpus_chars;
        if (exceeds_corpus && ran_full_corpus) {
            ws.fitted = false;
            ws.status = "exceeds corpus (" + std::to_string(full_corpus_tokens) + " tok)";
            std::printf("long %-6s %s\n", ws.label.c_str(), ws.status.c_str());
            std::fflush(stdout);
            res.windows.push_back(std::move(ws));
            continue;
        }
        if (exceeds_corpus) {
            std::fprintf(stderr,
                         "seppia bench: warning: window %s (%d target tokens) exceeds loaded long corpus; "
                         "running full corpus once and skipping larger capped windows\n",
                         ws.label.c_str(), w.tokens);
        }
        const int n_runs = (w.tokens <= 32768) ? std::max(1, cfg.runs) : std::max(1, std::min(cfg.runs, cfg.repeat_long));

        std::vector<double> prefills;
        std::vector<double> ttfts_ms;
        std::vector<double> decodes;
        std::vector<double> f_ttfts_ms;
        std::size_t peak_vram_bytes = 0;

        try {
            for (int r = 0; r < n_runs; ++r) {
                const std::string tag = "[run " + std::to_string(r + 1) + " of " + std::to_string(n_runs) + "]\n";
                std::string content = tag + long_prompt(item, budget_chars);
                nlohmann::ordered_json msgs_a = nlohmann::ordered_json::array({{{"role", "user"}, {"content", content}}});

                text::ChatOptions chat_opts;
                if (!cfg.effort.empty()) chat_opts.reasoning_effort = cfg.effort;
                const auto rendered_a = fmt.render(msgs_a, nlohmann::ordered_json(), chat_opts);
                if (max_ctx > 0 && static_cast<int>(rendered_a.ids.size()) + 2 > max_ctx) {
                    const int scaled = static_cast<int>(
                        static_cast<double>(budget_chars) * static_cast<double>(std::max(1, max_ctx - 512)) /
                        static_cast<double>(rendered_a.ids.size()));
                    budget_chars = std::max(1, scaled);
                    content = tag + long_prompt(item, budget_chars);
                    msgs_a = nlohmann::ordered_json::array({{{"role", "user"}, {"content", content}}});
                }

                const PromptRun ra = run_messages(engine, fmt, msgs_a, item.max_tokens, cfg, static_cast<uint64_t>(r));
                if (r == 0) {
                    ws.prompt_tokens = ra.stats.prompt_tokens;
                    ws.answer = parse_answer(ra.text);
                    if (!ws.answer.empty() && !item.answer.empty()) {
                        ws.correct = (ws.answer == item.answer);
                    }
                }
                if (ra.stats.prefill_s > 0.0) {
                    prefills.push_back(static_cast<double>(ra.stats.prompt_tokens) / ra.stats.prefill_s);
                }
                ttfts_ms.push_back(ra.stats.ttft_s * 1000.0);
                peak_vram_bytes = std::max(peak_vram_bytes, engine.live_stats().vram_used_bytes);

                const nlohmann::ordered_json msgs_b = nlohmann::ordered_json::array({
                    {{"role", "user"}, {"content", content}},
                    {{"role", "assistant"}, {"content", ra.text}},
                    {{"role", "user"}, {"content", "Explain your answer step by step."}},
                });
                const auto rendered_b = fmt.render(msgs_b, nlohmann::ordered_json(), chat_opts);
                if (max_ctx <= 0 || static_cast<int>(rendered_b.ids.size()) + 2 <= max_ctx) {
                    const PromptRun rb =
                        run_messages(engine, fmt, msgs_b, item.max_tokens, cfg, static_cast<uint64_t>(r + 100));
                    if (rb.stats.decode_s > 0.0 && rb.stats.generated_tokens > 1) {
                        decodes.push_back(static_cast<double>(rb.stats.generated_tokens - 1) / rb.stats.decode_s);
                    }
                    f_ttfts_ms.push_back(rb.stats.ttft_s * 1000.0);
                    peak_vram_bytes = std::max(peak_vram_bytes, engine.live_stats().vram_used_bytes);
                }
            }
            if (exceeds_corpus) {
                ran_full_corpus = true;
                full_corpus_tokens = ws.prompt_tokens;
            }
            ws.fitted = true;
            ws.status = "ok";
            ws.runs = n_runs;
            ws.prefill_tok_s = mean_of(prefills);
            ws.prefill_std = stddev_of(prefills);
            ws.ttft_ms = mean_of(ttfts_ms);
            ws.decode_at_depth_tok_s = mean_of(decodes);
            ws.decode_std = stddev_of(decodes);
            ws.followup_ttft_ms = mean_of(f_ttfts_ms);
            ws.peak_vram_mib = static_cast<double>(peak_vram_bytes) / (1024.0 * 1024.0);

            std::printf("long %-6s %6d tok  prefill %7.1f tok/s  decode@depth %6.1f tok/s  VRAM %.0f MiB\n",
                        ws.label.c_str(), ws.prompt_tokens, ws.prefill_tok_s, ws.decode_at_depth_tok_s,
                        ws.peak_vram_mib);
            std::fflush(stdout);
        } catch (const std::exception& e) {
            ws.fitted = false;
            ws.status = std::string("failed: ") + e.what();
            std::printf("long %-6s %s\n", ws.label.c_str(), ws.status.c_str());
            std::fflush(stdout);
        }
        res.windows.push_back(std::move(ws));
    }
    return res;
}

void print_report(const SuiteReport& report) {
    std::printf("\nllm-serving-bench %.*s  model=%s  gpu=%s  ctx=%d\n",
                static_cast<int>(k_suite_version.size()), k_suite_version.data(),
                report.model_id.c_str(), report.gpu_name.c_str(), report.max_ctx_tokens);

    if (report.short_result) {
        const ShortResult& sr = *report.short_result;
        std::printf("\n| set | prompts | decode tok/s | tok/verify | TTFT ms (med / p90) |\n"
                    "|---|---:|---:|---:|---:|\n");
        for (const ShortCategoryStats& c : sr.categories) {
            if (c.spec_rounds > 0) {
                std::printf("| %s | %d | %.1f | %.2f | %.1f / %.1f |\n", c.category.c_str(),
                            c.prompt_count, c.decode_tok_s, c.avg_tokens_per_verify,
                            c.ttft_median_ms, c.ttft_p90_ms);
            } else {
                std::printf("| %s | %d | %.1f | - | %.1f / %.1f |\n", c.category.c_str(),
                            c.prompt_count, c.decode_tok_s, c.ttft_median_ms, c.ttft_p90_ms);
            }
        }
        if (sr.spec_rounds > 0) {
            std::printf("| all short+code | %d | %.1f | %.2f | %.1f / %.1f |\n", sr.total_prompts,
                        sr.decode_tok_s, sr.avg_tokens_per_verify, sr.ttft_median_ms, sr.ttft_p90_ms);
        } else {
            std::printf("| all short+code | %d | %.1f | - | %.1f / %.1f |\n", sr.total_prompts,
                        sr.decode_tok_s, sr.ttft_median_ms, sr.ttft_p90_ms);
        }
    }

    if (report.agent_result) {
        const AgentResult& ar = *report.agent_result;
        std::printf("\n| agent (%d sessions, %d turns) | decode tok/s | tok/verify | follow-up TTFT ms (med) | prefix reuse |\n"
                    "|---|---:|---:|---:|---:|\n",
                    ar.session_count, ar.turn_count);
        if (ar.spec_rounds > 0) {
            std::printf("| agent | %.1f | %.2f | %.1f | %.1f%% |\n", ar.decode_tok_s,
                        ar.avg_tokens_per_verify, ar.followup_ttft_median_ms,
                        ar.followup_reused_ratio * 100.0);
        } else {
            std::printf("| agent | %.1f | - | %.1f | %.1f%% |\n", ar.decode_tok_s,
                        ar.followup_ttft_median_ms, ar.followup_reused_ratio * 100.0);
        }
    }

    if (report.long_result) {
        const LongResult& lr = *report.long_result;
        std::printf("\n| window | prompt_tok | runs | prefill tok/s | TTFT ms | decode@depth tok/s | peak VRAM MiB | answer |\n"
                    "|---|---:|---:|---:|---:|---:|---:|---|\n");
        for (const LongWindowStats& w : lr.windows) {
            if (!w.fitted) {
                std::printf("| %s | - | - | %s | - | - | - | - |\n", w.label.c_str(), w.status.c_str());
                continue;
            }
            const char* verdict = !w.correct.has_value() ? "" : (*w.correct ? " ok" : " wrong");
            const char* ans = w.answer.empty() ? "-" : w.answer.c_str();
            std::printf("| %s | %d | %d | %.1f +- %.1f | %.1f | %.1f +- %.1f | %.1f | %s%s |\n",
                        w.label.c_str(), w.prompt_tokens, w.runs, w.prefill_tok_s, w.prefill_std,
                        w.ttft_ms, w.decode_at_depth_tok_s, w.decode_std, w.peak_vram_mib, ans, verdict);
        }
    }
    std::fflush(stdout);
}

nlohmann::ordered_json report_json(const SuiteReport& report) {
    nlohmann::ordered_json out;
    out["bench"] = std::string("llm-serving-bench ") + std::string(k_suite_version);
    out["model_id"] = report.model_id;
    out["gpu_name"] = report.gpu_name;
    out["max_ctx_tokens"] = report.max_ctx_tokens;
    if (!report.bench_dir.empty()) out["bench_dir"] = report.bench_dir.string();

    if (report.short_result) {
        const ShortResult& sr = *report.short_result;
        nlohmann::ordered_json cats = nlohmann::ordered_json::object();
        for (const ShortCategoryStats& c : sr.categories) {
            nlohmann::ordered_json entry;
            entry["prompt_count"] = c.prompt_count;
            entry["decode_tok_s"] = c.decode_tok_s;
            entry["ttft_median_ms"] = c.ttft_median_ms;
            entry["ttft_p90_ms"] = c.ttft_p90_ms;
            if (c.spec_rounds > 0) entry["avg_tokens_per_verify"] = c.avg_tokens_per_verify;
            cats[c.category] = std::move(entry);
        }
        nlohmann::ordered_json sjson;
        sjson["categories"] = std::move(cats);
        sjson["total_prompts"] = sr.total_prompts;
        sjson["decode_tok_s"] = sr.decode_tok_s;
        sjson["ttft_median_ms"] = sr.ttft_median_ms;
        sjson["ttft_p90_ms"] = sr.ttft_p90_ms;
        if (sr.spec_rounds > 0) sjson["avg_tokens_per_verify"] = sr.avg_tokens_per_verify;
        out["short"] = std::move(sjson);
    }

    if (report.agent_result) {
        const AgentResult& ar = *report.agent_result;
        nlohmann::ordered_json ajson;
        ajson["session_count"] = ar.session_count;
        ajson["turn_count"] = ar.turn_count;
        ajson["followup_count"] = ar.followup_count;
        ajson["decode_tok_s"] = ar.decode_tok_s;
        ajson["first_ttft_median_ms"] = ar.first_ttft_median_ms;
        ajson["followup_ttft_median_ms"] = ar.followup_ttft_median_ms;
        ajson["followup_reused_ratio"] = ar.followup_reused_ratio;
        if (ar.spec_rounds > 0) ajson["avg_tokens_per_verify"] = ar.avg_tokens_per_verify;
        out["agent"] = std::move(ajson);
    }

    if (report.long_result) {
        nlohmann::ordered_json ljson = nlohmann::ordered_json::object();
        for (const LongWindowStats& w : report.long_result->windows) {
            if (!w.fitted) {
                ljson[w.label] = w.status;
                continue;
            }
            nlohmann::ordered_json wj;
            wj["target_tokens"] = w.target_tokens;
            wj["prompt_tokens"] = w.prompt_tokens;
            wj["runs"] = w.runs;
            wj["prefill_tok_s"] = w.prefill_tok_s;
            wj["prefill_std"] = w.prefill_std;
            wj["ttft_ms"] = w.ttft_ms;
            wj["decode_at_depth_tok_s"] = w.decode_at_depth_tok_s;
            wj["decode_std"] = w.decode_std;
            wj["followup_ttft_ms"] = w.followup_ttft_ms;
            wj["peak_vram_mib"] = w.peak_vram_mib;
            if (!w.answer.empty()) wj["answer"] = w.answer;
            if (w.correct.has_value()) wj["correct"] = *w.correct;
            ljson[w.label] = std::move(wj);
        }
        out["long"] = std::move(ljson);
    }
    return out;
}

}
