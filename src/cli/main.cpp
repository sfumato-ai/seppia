#include "cli/args.h"
#include "cli/commands.h"

#ifdef _WIN32
#include <windows.h>
#include <timeapi.h>
#endif

#include <array>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

namespace {

#ifdef _WIN32
// Windows: 1 ms timer granularity and locked-page privilege. Both are best-effort
// and only affect scheduling/latency of the host side, never the model output.
void apply_windows_tweaks() {
    timeBeginPeriod(1);
    HANDLE token = nullptr;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        LUID luid{};
        if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &luid)) {
            TOKEN_PRIVILEGES tp{};
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Luid = luid;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
        }
        CloseHandle(token);
    }
}
#else
void apply_windows_tweaks() {}
#endif

using Command = int (*)(int, char**);

constexpr std::array<std::pair<std::string_view, Command>, 6> k_commands{{
    {"serve", seppia::cli::serve},
    {"bench", seppia::cli::bench},
    {"validate", seppia::cli::validate},
    {"warmup", seppia::cli::warmup},
    {"suffix-build", seppia::cli::suffix_build},
    {"doctor", seppia::cli::doctor},
}};

}

int main(int argc, char** argv) {
    apply_windows_tweaks();
    const std::string_view cmd = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    for (const auto& [name, run] : k_commands) {
        if (cmd == name) return run(argc - 1, argv + 1);
    }
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
        std::printf("seppia v%s\n", std::string(seppia::cli::k_version).c_str());
        return 0;
    }

    const bool is_help = cmd.empty() || cmd == "-h" || cmd == "--help" || cmd == "help";
    if (!is_help) std::fprintf(stderr, "seppia: unknown command '%.*s'\n\n", static_cast<int>(cmd.size()), cmd.data());
    std::fprintf(is_help ? stdout : stderr,
                 "usage: seppia <command> [MODEL] [options]\n\n"
                 "  serve         OpenAI-compatible HTTP/SSE server + seppia chat UI\n"
                 "  warmup        park an agent prompt prefix (OpenCode) in the NVMe KV cache\n"
                 "  suffix-build  build a Tier-2 suffix corpus from OpenCode / Claude Code history\n"
                 "  bench         throughput and llm-serving-bench v3.3 benchmark\n"
                 "  validate      verify logits, greedy generation, and speculative invariance\n"
                 "  doctor        check GPU, model sidecars, KV cache, and corpora\n\n"
                 "  -V, --version print the version\n\n"
                 "seppia <command> --help lists common options; --help-all lists every option.\n");
    return is_help ? 0 : 2;
}
