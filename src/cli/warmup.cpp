#include "cli/args.h"
#include "cli/commands.h"
#include "cli/warm.h"
#include "core/host/os.h"
#include "seppia/engine.h"
#include "text/chat.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {
namespace {

constexpr std::string_view k_warm_only[] = {"--preset", "--messages", "--effort"};

std::string serve_command(int argc, char** argv, const std::filesystem::path& disk_dir, bool has_disk_flag) {
    std::string out = "seppia serve";
    for (int i = 1; i < argc; ++i) {
        const std::string_view token = argv[i];
        if (token == "--dry-run") continue;
        const std::string_view name = token.substr(0, token.find('='));
        if (std::find(std::begin(k_warm_only), std::end(k_warm_only), name) != std::end(k_warm_only)) {
            if (name.size() == token.size()) ++i;
            continue;
        }
        out += ' ';
        out += token;
    }
    if (!has_disk_flag) out += " --kv-disk " + disk_dir.string();
    return out;
}

std::optional<std::filesystem::path> newest_kv(const std::filesystem::path& dir, uint64_t model_hash) {
    namespace fs = std::filesystem;
    const std::string stem = os::hex_u64(model_hash) + "_";
    std::optional<fs::path> best;
    fs::file_time_type best_time{};
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path& p = it->path();
        if (p.extension() != ".kv" || !p.filename().string().starts_with(stem)) continue;
        const fs::file_time_type t = it->last_write_time(ec);
        if (!best || t > best_time) {
            best = p;
            best_time = t;
        }
    }
    return best;
}

}

int warmup(int argc, char** argv) {
    EngineFlags ef;
    std::string preset = "opencode";
    std::string messages;
    std::string effort;
    bool dry_run = false;

    ArgParser ap("seppia warmup",
                 "Prefill an agent's system prompt + tool schemas once and park the KV on NVMe,\n"
                 "so turn 1 of every new session restores the prefix instead of prefilling it.");
    add_engine_flags(ap, ef);
    ap.section("warmup options");
    ap.option("--preset", "NAME", "built-in prefix: opencode (build agent), opencode-plan, none",
              &preset, {"opencode", "opencode-build", "opencode-plan", "none"});
    ap.option("--messages", "FILE", "OpenAI request JSON {messages|system, tools} to warm instead", &messages);
    ap.option("--effort", "LEVEL", "reasoning_effort the client sends (default: template default)", &effort);
    ap.flag("--dry-run", "render and count the prefix tokens without loading the GPU", &dry_run);
    ap.parse(argc, argv);

    if (ef.model.empty()) {
        std::fprintf(stderr, "%sseppia warmup: error: MODEL is required\n", ap.usage().c_str());
        return 2;
    }

    try {
        warm::Plan plan = messages.empty() ? warm::preset(preset) : warm::load(messages);
        if (ap.given("--effort")) plan.effort = effort;
        const text::ChatFormat fmt = text::ChatFormat::load(ef.model);
        const std::vector<int32_t> ids = warm::prefix(fmt, plan);
        const std::string label = messages.empty() ? preset : messages;
        std::printf("warmup: %s  %zu tokens  %zu tools  prefix %s\n", label.c_str(), ids.size(),
                    plan.tools.size(), os::hex_u64(warm::digest(ids)).c_str());
        if (dry_run) return 0;

        Options opt = build_engine_options(ap, ef);
        const bool has_disk_flag = ap.given("--kv-disk");
        if (!opt.tier.disk_dir.has_value()) opt.tier.disk_dir = default_kv_disk_dir();
        if (!opt.tier.disk_budget_bytes.has_value()) opt.tier.disk_budget_bytes = tier::k_default_disk_budget_bytes;
        opt.tier.host_mode = tier::HostMode::disabled;
        if (static_cast<int>(ids.size()) < opt.tier.min_park_tokens) {
            throw std::runtime_error("prefix has " + std::to_string(ids.size()) +
                                     " tokens, below --min-park-tokens " +
                                     std::to_string(opt.tier.min_park_tokens) + "; serve would never restore it");
        }

        const std::unique_ptr<Engine> engine = open_engine(opt);
        const WarmStats st = engine->warm_prefix(ids);
        if (!st.parked) throw std::runtime_error("KV park failed; raise --kv-disk-budget");

        const tier::Fingerprint& fp = st.fingerprint;
        const std::optional<std::filesystem::path> kv_file = newest_kv(*opt.tier.disk_dir, fp.model_hash);
        std::error_code ec;
        const std::uintmax_t kv_bytes = kv_file ? std::filesystem::file_size(*kv_file, ec) : 0;
        std::printf("warmup: prefilled %d tokens in %.2f s (%.0f tok/s)\n", st.prefix_tokens, st.prefill_s,
                    st.prefill_s > 0.0 ? st.prefix_tokens / st.prefill_s : 0.0);
        std::printf("warmup: fingerprint model %s  policy %s  edit %s  drafter %s  kv %s\n",
                    os::hex_u64(fp.model_hash).c_str(), os::hex_u64(fp.policy_hash).c_str(),
                    os::hex_u64(fp.edit_hash).c_str(), os::hex_u64(fp.drafter_hash).c_str(),
                    std::string(kv::name_of(fp.kv_format)).c_str());
        std::printf("warmup: parked %s (%.1f MiB)\n",
                    kv_file ? kv_file->string().c_str() : opt.tier.disk_dir->string().c_str(),
                    static_cast<double>(kv_bytes) / (1024.0 * 1024.0));
        std::printf("serve with the same engine flags so the fingerprint matches:\n  %s\n",
                    serve_command(argc, argv, *opt.tier.disk_dir, has_disk_flag).c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia warmup: %s\n", e.what());
        return 1;
    }
}

}
