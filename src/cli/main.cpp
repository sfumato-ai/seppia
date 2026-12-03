#include "cli/commands.h"

#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
    const std::string_view cmd = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    if (cmd == "serve") return seppia::cli::serve(argc - 1, argv + 1);
    if (cmd == "bench") return seppia::cli::bench(argc - 1, argv + 1);
    if (cmd == "validate") return seppia::cli::validate(argc - 1, argv + 1);
    if (cmd == "suffix-build") return seppia::cli::suffix_build(argc - 1, argv + 1);

    const bool is_help = cmd.empty() || cmd == "-h" || cmd == "--help";
    std::fprintf(is_help ? stdout : stderr,
                 "usage: seppia {serve,bench,validate,suffix-build} MODEL [options]\n\n"
                 "  serve         OpenAI-compatible HTTP/SSE server + seppia chat UI\n"
                 "  bench         throughput and llm-serving-bench v3.3 benchmark\n"
                 "  validate      verify logits, greedy generation, and speculative invariance\n"
                 "  suffix-build  build read-only mmap Tier-2 suffix corpus cache (.bin)\n\n"
                 "seppia <command> --help lists all options for a command.\n");
    return is_help ? 0 : 2;
}
