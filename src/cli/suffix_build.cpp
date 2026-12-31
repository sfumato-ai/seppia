#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "core/os.h"
#include "spec/suffix.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_max_source_file_bytes = std::size_t{4} << 20;
constexpr std::size_t k_min_snippet_tokens = 4;
constexpr std::size_t k_top_tools = 10;
constexpr int64_t k_max_budget_tokens = int64_t{1} << 31;

enum class SourceMode : uint8_t {
    off = 0,
    auto_pick,
    explicit_pick,
};

bool skip_dir_name(const fs::path& p) {
    const std::string name = os::path_utf8(p.filename());
    return name.empty() || name[0] == '.' || name.starts_with("build") || name == "node_modules";
}

void collect_files(const fs::path& root, std::vector<fs::path>& out) {
    std::error_code ec;
    const fs::file_status st = fs::status(root, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) {
            throw std::runtime_error("--input path not found: " + os::path_utf8(root));
        }
        throw std::runtime_error(os::path_utf8(root) + ": " + ec.message());
    }
    if (fs::is_regular_file(st)) {
        out.push_back(root);
        return;
    }
    if (!fs::is_directory(st)) {
        throw std::runtime_error("--input is neither a regular file nor a directory: " +
                                 os::path_utf8(root));
    }
    for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec),
         end;
         it != end && !ec; it.increment(ec)) {
        std::error_code entry_ec;
        if (it->is_directory(entry_ec)) {
            if (!entry_ec && skip_dir_name(it->path())) it.disable_recursion_pending();
            continue;
        }
        if (entry_ec || !it->is_regular_file(entry_ec) || entry_ec) continue;
        const std::uintmax_t sz = it->file_size(entry_ec);
        if (!entry_ec && sz > 0 && sz <= k_max_source_file_bytes) out.push_back(it->path());
    }
    if (ec) {
        throw std::runtime_error(os::path_utf8(root) + ": " + ec.message());
    }
}

struct Tally {
    std::string name;
    std::size_t found = 0;
    std::size_t kept = 0;
    std::size_t tokens = 0;
    std::size_t dupes = 0;
    std::size_t short_ = 0;
    std::size_t redactions = 0;
    std::map<std::string, std::size_t> tools;
};

class Corpus {
  public:
    Corpus(const text::Tokenizer& tok, std::size_t budget_tokens)
        : tok_(tok), budget_tokens_(budget_tokens) {}

    bool is_full() const noexcept { return full_; }
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    void add(std::string_view raw, const std::string& tool, Tally& tally) {
        if (full_) return;
        ++tally.found;
        const std::string text = history::scrub(raw, &tally.redactions);
        if (!seen_.insert(std::hash<std::string>{}(text)).second) {
            ++tally.dupes;
            return;
        }
        const std::vector<int32_t> ids = tok_.encode(text, false);
        if (ids.size() < k_min_snippet_tokens) {
            ++tally.short_;
            return;
        }
        if (tokens_.size() + ids.size() + 1 > budget_tokens_) {
            full_ = true;
            return;
        }
        tokens_.insert(tokens_.end(), ids.begin(), ids.end());
        tokens_.push_back(-1);
        ++tally.kept;
        tally.tokens += ids.size();
        if (!tool.empty()) ++tally.tools[tool];
    }

  private:
    const text::Tokenizer& tok_;
    std::size_t budget_tokens_;
    std::vector<int32_t> tokens_;
    std::unordered_set<std::size_t> seen_;
    bool full_ = false;
};

struct Tagged {
    history::Snippet snippet;
    Tally* tally;
};

void print_tally(std::ostream& out, const Tally& t, bool stats) {
    out << "suffix-build: " << std::left << std::setw(8) << t.name << std::right << " " << t.kept
        << " snippets, " << t.tokens << " tokens\n";
    if (!stats) return;
    out << "  found " << t.found << ", duplicates " << t.dupes << ", under " << k_min_snippet_tokens
        << " tokens " << t.short_ << ", redactions " << t.redactions << "\n";
    if (t.tools.empty()) return;
    std::vector<std::pair<std::string, std::size_t>> top(t.tools.begin(), t.tools.end());
    std::stable_sort(top.begin(), top.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    if (top.size() > k_top_tools) top.resize(k_top_tools);
    out << "  top tools:";
    for (const auto& [name, count] : top) out << " " << name << "=" << count;
    out << "\n";
}

std::string format_corpus_mib(std::uintmax_t bytes) {
    char buf[64];
    const int n =
        std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(bytes) / (1024.0 * 1024.0));
    if (n <= 0) return "0.00";
    return std::string(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1));
}

}  // namespace

int run_suffix_build(const SuffixBuildFlags& flags, std::ostream& out, std::ostream& err) {
    try {
        check_flags(flags);
        if (flags.model.empty()) {
            throw std::invalid_argument("MODEL path is required");
        }
        if (flags.out_path.empty()) {
            throw std::invalid_argument("--out PATH is required");
        }
        SourceMode opencode_mode = SourceMode::off;
        SourceMode claude_mode = SourceMode::off;
        if (flags.sources.empty() && flags.inputs.empty()) {
            opencode_mode = SourceMode::auto_pick;
            claude_mode = SourceMode::auto_pick;
        }
        for (const std::string& s : flags.sources) {
            if (s == "opencode") {
                opencode_mode = SourceMode::explicit_pick;
            } else if (s == "claude") {
                claude_mode = SourceMode::explicit_pick;
            } else if (s == "auto") {
                if (opencode_mode == SourceMode::off) opencode_mode = SourceMode::auto_pick;
                if (claude_mode == SourceMode::off) claude_mode = SourceMode::auto_pick;
            }
        }

        history::Filter filter;
        filter.cutoff_ms =
            history::clamp_cutoff_ms(history::now_ms(), history::parse_duration_ms(flags.since));
        filter.tools = !flags.no_tools;
        filter.thinking = flags.thinking;

        const int64_t budget_tokens = history::parse_count(flags.max_tokens);
        if (budget_tokens <= 0 || budget_tokens > k_max_budget_tokens) {
            throw std::invalid_argument("--max-tokens must be between 1 and " +
                                        std::to_string(k_max_budget_tokens));
        }

        const text::Tokenizer tok = text::Tokenizer::load(os::path_from_utf8(flags.model));
        Corpus corpus(tok, static_cast<std::size_t>(budget_tokens));
        std::vector<Tally> tallies;
        tallies.reserve(3);

        if (!flags.inputs.empty()) {
            Tally& tally = tallies.emplace_back(Tally{.name = "input"});
            std::vector<fs::path> files;
            for (const std::string& in : flags.inputs) {
                collect_files(os::path_from_utf8(in), files);
            }
            std::sort(files.begin(), files.end());
            for (const fs::path& file : files) {
                const std::string text = os::read_text(file);
                if (text.find('\0') != std::string::npos) continue;
                corpus.add(text, {}, tally);
            }
        }

        std::vector<Tagged> history_snippets;
        const auto gather = [&](const char* name, SourceMode mode, const fs::path& root, auto read) {
            if (mode == SourceMode::off) return;
            Tally& tally = tallies.emplace_back(Tally{.name = name});
            if (root.empty()) {
                if (mode == SourceMode::explicit_pick) {
                    throw std::runtime_error(std::string(name) +
                                             " history path unavailable (HOME is not set)");
                }
                out << "suffix-build: " << std::left << std::setw(8) << name << std::right
                    << " not found (HOME is not set)\n";
                return;
            }
            std::error_code ec;
            const bool exists = fs::exists(root, ec);
            if (ec) {
                throw std::runtime_error(os::path_utf8(root) + ": " + ec.message());
            }
            if (!exists) {
                if (mode == SourceMode::explicit_pick) {
                    throw std::runtime_error(std::string(name) + " history not found at " +
                                             os::path_utf8(root));
                }
                out << "suffix-build: " << std::left << std::setw(8) << name << std::right
                    << " not found at " << os::path_utf8(root) << "\n";
                return;
            }
            for (history::Snippet& s : read(root, filter)) {
                history_snippets.push_back({std::move(s), &tally});
            }
        };
        gather("opencode", opencode_mode, history::opencode_root(), history::read_opencode);
        gather("claude", claude_mode, history::claude_root(), history::read_claude);
        std::stable_sort(history_snippets.begin(), history_snippets.end(),
                         [](const Tagged& a, const Tagged& b) {
                             return a.snippet.time_ms > b.snippet.time_ms;
                         });
        for (const Tagged& t : history_snippets) {
            if (corpus.is_full()) break;
            corpus.add(t.snippet.text, t.snippet.tool, *t.tally);
        }

        if (corpus.tokens().empty()) {
            for (const Tally& t : tallies) print_tally(out, t, flags.stats);
            throw std::runtime_error("no tokens collected for suffix corpus; refusing to write " +
                                     flags.out_path);
        }

        const fs::path out_path = os::path_from_utf8(flags.out_path);
        spec::SuffixIndex::write_corpus_file(out_path, corpus.tokens());
        const std::uintmax_t out_bytes = fs::file_size(out_path);
        std::size_t snippets = 0;
        std::size_t redactions = 0;
        for (const Tally& t : tallies) {
            print_tally(out, t, flags.stats);
            snippets += t.kept;
            redactions += t.redactions;
        }
        out << "suffix-build: total    " << snippets << " snippets, " << corpus.tokens().size()
            << " tokens" << (corpus.is_full() ? " (budget reached)" : "") << ", " << redactions
            << " redactions -> " << flags.out_path << " (" << format_corpus_mib(out_bytes)
            << " MiB)\n";
        return 0;
    } catch (const std::exception& e) {
        err << "seppia suffix-build: " << e.what() << "\n";
        return 1;
    }
}

int cmd_suffix_build(int argc, char** argv) {
    SuffixBuildFlags flags;
    ArgParser ap("seppia suffix-build", "Build read-only mmap Tier-2 suffix corpus cache (.bin)");
    add_flags(ap, flags);
    ap.parse(argc, argv);
    return run_suffix_build(flags, std::cout, std::cerr);
}

}  // namespace seppia::cli
