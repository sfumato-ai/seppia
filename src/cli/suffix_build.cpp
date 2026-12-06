#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "core/host/os.h"
#include "models/common/suffix.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_max_source_file_bytes = std::size_t{4} << 20;
constexpr std::size_t k_min_snippet_tokens = 4;
constexpr std::size_t k_top_tools = 10;

bool skip_dir_name(const fs::path& p) {
    const std::string name = p.filename().string();
    return name.empty() || name[0] == '.' || name.starts_with("build") || name == "node_modules";
}

void collect_files(const fs::path& root, std::vector<fs::path>& out) {
    if (fs::is_regular_file(root)) {
        out.push_back(root);
        return;
    }
    if (!fs::is_directory(root)) return;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec),
         end;
         it != end && !ec; it.increment(ec)) {
        if (it->is_directory(ec)) {
            if (skip_dir_name(it->path())) it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file(ec)) continue;
        const std::uintmax_t sz = it->file_size(ec);
        if (!ec && sz > 0 && sz <= k_max_source_file_bytes) out.push_back(it->path());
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

void print_tally(const Tally& t, bool stats) {
    std::printf("suffix-build: %-8s %zu snippets, %zu tokens\n", t.name.c_str(), t.kept, t.tokens);
    if (!stats) return;
    std::printf("  found %zu, duplicates %zu, under %zu tokens %zu, redactions %zu\n", t.found,
                t.dupes, k_min_snippet_tokens, t.short_, t.redactions);
    if (t.tools.empty()) return;
    std::vector<std::pair<std::string, std::size_t>> top(t.tools.begin(), t.tools.end());
    std::stable_sort(top.begin(), top.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    if (top.size() > k_top_tools) top.resize(k_top_tools);
    std::printf("  top tools:");
    for (const auto& [name, count] : top) std::printf(" %s=%zu", name.c_str(), count);
    std::printf("\n");
}

}  // namespace

int suffix_build(int argc, char** argv) {
    ArgParser ap("seppia suffix-build", "Build read-only mmap Tier-2 suffix corpus cache (.bin)");
    std::string model;
    std::string out_path;
    std::vector<std::string> inputs;
    std::vector<std::string> sources;
    std::string since = "90d";
    std::string max_tokens = "16M";
    bool include_tools = false;
    bool no_tools = false;
    bool thinking = false;
    bool stats = false;
    ap.positional("MODEL", "model directory or GGUF path (for tokenizer)", &model, true);
    ap.option("--out", "PATH", "output suffix corpus binary path", &out_path, {}, true);
    ap.alias("-o", "--out");
    ap.option("--from", "SOURCE", "agent history: opencode, claude or auto (repeatable)", &sources);
    ap.option("--since", "DURATION", "only history newer than this, e.g. 90d, 12h, 2w (default 90d)",
              &since);
    ap.option("--input", "PATH", "source file or directory to index (repeatable)", &inputs);
    ap.flag("--include-tools", "include tool calls and their inputs (default)", &include_tools);
    ap.flag("--no-tools", "drop tool calls", &no_tools);
    ap.exclusive({"--include-tools", "--no-tools"});
    ap.flag("--include-thinking", "include reasoning / thinking blocks", &thinking);
    ap.option("--max-tokens", "N", "corpus token budget, e.g. 16M, 500k (default 16M)", &max_tokens);
    ap.flag("--stats", "print per-source counts, redactions and top tools", &stats);
    ap.parse(argc, argv);

    try {
        bool want_opencode = sources.empty() && inputs.empty();
        bool want_claude = want_opencode;
        for (const std::string& s : sources) {
            if (s == "opencode") want_opencode = true;
            else if (s == "claude") want_claude = true;
            else if (s == "auto") want_opencode = want_claude = true;
            else throw std::invalid_argument("--from: unknown source '" + s + "' (opencode, claude, auto)");
        }
        history::Filter filter;
        filter.cutoff_ms = history::now_ms() - history::parse_duration_ms(since);
        filter.tools = !no_tools;
        filter.thinking = thinking;
        const int64_t budget_tokens = history::parse_count(max_tokens);

        const text::Tokenizer tok = text::Tokenizer::load(model);
        Corpus corpus(tok, static_cast<std::size_t>(budget_tokens));
        std::vector<Tally> tallies;
        tallies.reserve(3);

        if (!inputs.empty()) {
            Tally& tally = tallies.emplace_back(Tally{.name = "input"});
            std::vector<fs::path> files;
            for (const std::string& in : inputs) collect_files(in, files);
            std::sort(files.begin(), files.end());
            for (const fs::path& file : files) {
                const std::string text = os::read_text(file);
                if (text.find('\0') != std::string::npos) continue;
                corpus.add(text, {}, tally);
            }
        }

        std::vector<Tagged> history_snippets;
        const auto gather = [&](const char* name, const fs::path& root, auto read) {
            Tally& tally = tallies.emplace_back(Tally{.name = name});
            std::error_code ec;
            if (!fs::exists(root, ec)) {
                std::printf("suffix-build: %-8s not found at %s\n", name, root.string().c_str());
                return;
            }
            for (history::Snippet& s : read(root, filter)) history_snippets.push_back({std::move(s), &tally});
        };
        if (want_opencode) gather("opencode", history::opencode_root(), history::read_opencode);
        if (want_claude) gather("claude", history::claude_root(), history::read_claude);
        std::stable_sort(history_snippets.begin(), history_snippets.end(),
                         [](const Tagged& a, const Tagged& b) {
                             return a.snippet.time_ms > b.snippet.time_ms;
                         });
        for (const Tagged& t : history_snippets) {
            if (corpus.is_full()) break;
            corpus.add(t.snippet.text, t.snippet.tool, *t.tally);
        }

        draft::SuffixIndex::build_corpus_file(out_path, corpus.tokens());
        const std::uintmax_t out_bytes = fs::file_size(out_path);
        std::size_t snippets = 0;
        std::size_t redactions = 0;
        for (const Tally& t : tallies) {
            print_tally(t, stats);
            snippets += t.kept;
            redactions += t.redactions;
        }
        std::printf("suffix-build: total    %zu snippets, %zu tokens%s, %zu redactions -> %s (%.2f MiB)\n",
                    snippets, corpus.tokens().size(), corpus.is_full() ? " (budget reached)" : "",
                    redactions, out_path.c_str(), static_cast<double>(out_bytes) / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia suffix-build: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
