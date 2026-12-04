#include "cli/args.h"
#include "cli/commands.h"
#include "core/host/os.h"
#include "models/common/suffix.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace seppia::cli {
namespace {

constexpr std::size_t k_max_source_file_bytes = std::size_t{4} << 20;

bool skip_dir_name(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    return name.empty() || name[0] == '.' || name.starts_with("build") || name == "node_modules";
}

void collect_files(const std::filesystem::path& root, std::vector<std::filesystem::path>& out) {
    namespace fs = std::filesystem;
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

}  // namespace

int suffix_build(int argc, char** argv) {
    ArgParser ap("seppia suffix-build", "Build read-only mmap Tier-2 suffix corpus cache (.bin)");
    std::string model;
    std::string out_path;
    std::vector<std::string> inputs;
    ap.positional("MODEL", "model directory or GGUF path (for tokenizer)", &model, true);
    ap.option("--out", "PATH", "output suffix corpus binary path", &out_path, {}, true);
    ap.option("--input", "PATH", "source file or directory to index (repeatable)", &inputs, true);
    ap.parse(argc, argv);

    try {
        const text::Tokenizer tok = text::Tokenizer::load(model);
        std::vector<std::filesystem::path> files;
        for (const std::string& in : inputs) collect_files(in, files);
        std::sort(files.begin(), files.end());

        std::vector<int32_t> corpus;
        std::size_t indexed_files = 0;
        for (const std::filesystem::path& file : files) {
            const std::string text = os::read_text(file);
            if (text.find('\0') != std::string::npos) continue;
            const std::vector<int32_t> ids = tok.encode(text, false);
            if (ids.size() < 4) continue;
            corpus.insert(corpus.end(), ids.begin(), ids.end());
            corpus.push_back(-1);
            ++indexed_files;
        }
        draft::SuffixIndex::build_corpus_file(out_path, corpus);
        const std::uintmax_t out_bytes = std::filesystem::file_size(out_path);
        std::printf("suffix-build: %zu files, %zu tokens -> %s (%.2f MiB)\n", indexed_files,
                    corpus.size(), out_path.c_str(),
                    static_cast<double>(out_bytes) / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia suffix-build: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
