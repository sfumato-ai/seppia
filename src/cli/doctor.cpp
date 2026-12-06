#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "core/host/os.h"
#include "core/host/parse.h"
#include "models/common/qcache.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_listed_files = 5;

std::string format_gib(std::uintmax_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(1ull << 30));
    return buf;
}

void print_row(const char* label, const std::string& value, bool ok = true) {
    std::printf("  %-14s %s %s\n", label, ok ? "ok  " : "--  ", value.c_str());
}

struct Listing {
    std::vector<std::pair<fs::path, std::uintmax_t>> files;
    std::uintmax_t bytes = 0;
};

Listing list_files(const fs::path& dir, std::string_view extension) {
    Listing out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    auto visit = [&](const fs::directory_entry& e) {
        if (!e.is_regular_file(ec) || e.path().extension() != extension) return;
        const std::uintmax_t sz = e.file_size(ec);
        out.files.emplace_back(e.path(), sz);
        out.bytes += sz;
    };
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) visit(*it);
    std::sort(out.files.begin(), out.files.end());
    return out;
}

void print_listing(const char* label, const fs::path& dir, const Listing& l) {
    print_row(label, dir.string() + "  " + std::to_string(l.files.size()) + " files, " + format_gib(l.bytes),
        !l.files.empty());
    for (std::size_t i = 0; i < l.files.size() && i < k_listed_files; ++i) {
        std::printf("  %-14s      %s (%.1f MiB)\n", "", l.files[i].first.filename().string().c_str(),
                    static_cast<double>(l.files[i].second) / (1024.0 * 1024.0));
    }
}

std::optional<fs::path> find_mmproj(const fs::path& model) {
    std::error_code ec;
    const fs::path dir = fs::is_directory(model, ec) ? model : model.parent_path();
    for (const fs::path& root : {dir, dir.parent_path()}) {
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = parse::ascii_lower(it->path().filename().string());
            if (name.starts_with("mmproj") && name.ends_with(".gguf")) return it->path();
        }
        ec.clear();
    }
    return std::nullopt;
}

void check_gpu(int device) {
    std::printf("gpu\n");
    try {
        const gpu::Facts f = gpu::read(device);
        print_row("device", std::to_string(device) + "  " + std::string(f.name.data()) + "  sm_" +
                          std::to_string(f.cc_major) + std::to_string(f.cc_minor) + "  " +
                          std::to_string(f.sms) + " SMs  " + format_gib(f.vram_bytes));
        print_row("cuda", "runtime " + std::to_string(f.cuda_runtime_version) + "  driver " +
                        std::to_string(f.cuda_driver_version));
    } catch (const std::exception& e) {
        print_row("device", e.what(), false);
    }
}

void check_model(const std::string& model) {
    std::printf("model\n");
    std::error_code ec;
    const fs::path path(model);
    if (!fs::exists(path, ec)) {
        print_row("path", model + " not found", false);
        return;
    }
    const bool gguf = parse::ascii_lower(path.extension().string()) == ".gguf";
    print_row("path", fs::absolute(path, ec).string() + (gguf ? "  (gguf)" : "  (safetensors)"));
    if (!gguf) {
        print_row("config", "config.json", fs::is_regular_file(path / "config.json", ec));
        print_row("tokenizer", "tokenizer.json", fs::is_regular_file(path / "tokenizer.json", ec));
        print_row("template", "chat_template.jinja", fs::is_regular_file(path / "chat_template.jinja", ec));
        print_row("mtp", "mtp.safetensors (native MTP drafter)", fs::is_regular_file(path / "mtp.safetensors", ec));
    }
    const std::optional<fs::path> dflash2 = find_dflash2(path);
    print_row("dflash2", dflash2 ? dflash2->string() : "none (looked for <MODEL>/dflash2 and <MODEL>-DFlash2)",
        dflash2.has_value());
    const std::optional<fs::path> mmproj = find_mmproj(path);
    print_row("mmproj", mmproj ? mmproj->string() : "none (vision sidecar optional)", mmproj.has_value());
    const std::string ple = os::env_var("SEPPIA_PLE_PATH");
    print_row("ple", ple.empty() ? "built into checkpoint (override with --ple-path)" : ple);
}

void check_caches() {
    std::printf("caches\n");
    const fs::path kv_dir = default_kv_disk_dir();
    print_listing("kv disk", kv_dir, list_files(kv_dir, ".kv"));
    const fs::path qdir = qcache::default_dir();
    print_listing("qcache", qdir, list_files(qdir, ".qcache"));
    const fs::path suffix_dir = os::home_dir() / ".cache" / "seppia";
    print_listing("suffix", suffix_dir, list_files(suffix_dir, ".bin"));
    if (const std::string corpus = os::env_var("SEPPIA_SUFFIX_CORPUS"); !corpus.empty()) {
        std::error_code ec;
        print_row("corpus env", corpus, fs::is_regular_file(corpus, ec));
    }
}

void check_history() {
    std::printf("agent history (seppia suffix-build --from ...)\n");
    std::error_code ec;
    const fs::path oc = history::opencode_root();
    const bool has_db = fs::is_regular_file(oc / "opencode.db", ec);
    const bool has_storage = fs::is_directory(oc / "storage" / "part", ec);
    print_row("opencode", oc.string() + (has_db ? "  opencode.db" : "") + (has_storage ? "  storage/" : "") +
                        (has_db && !history::sqlite_available() ? "  (libsqlite3 not loadable)" : ""),
        has_db || has_storage);
    const fs::path claude = history::claude_root();
    print_row("claude", claude.string(), fs::is_directory(claude, ec));
}

}

int doctor(int argc, char** argv) {
    std::string model;
    int device = 0;
    ArgParser ap("seppia doctor", "Check GPU, model sidecars, KV disk cache, and suffix corpora.");
    ap.positional("MODEL", "model directory or .gguf to inspect (optional)", &model, false);
    ap.option("--device", "N", "CUDA device index (default: 0)", &device);
    ap.parse(argc, argv);

    std::printf("seppia v%s\n", std::string(k_version).c_str());
    check_gpu(device);
    if (!model.empty()) check_model(model);
    check_caches();
    check_history();
    return 0;
}

}
