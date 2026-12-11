#pragma once

#include <cstddef>
#include <mutex>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SEPPIA_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace seppia::perf {

struct Gate {
    bool seen = false;
    bool off = false;
    bool warn_off = false;
    std::string reason;

    void hit(bool active, std::string_view off_reason = {}, bool is_warn = true) {
        seen = true;
        if (!active && (!off || (is_warn && !warn_off))) {
            off = true;
            warn_off = is_warn;
            reason = off_reason.empty() ? std::string("unknown") : std::string(off_reason);
        }
    }

    void hit(bool active, const char* off_reason, bool is_warn = true) {
        hit(active, off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn);
    }
};

using Sink = std::function<void(const struct Summary&)>;

void set_sink(Sink sink);
void set_console_echo(bool enabled);

struct Summary {
    std::string_view kv_format = "unknown";
    std::string_view reuse_mode = "none";
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    int spec_rounds = 0;
    int spec_accepted_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
};

struct State {
    Gate decode_graph;
    Gate spec_graph;
    Gate l2_hints;
    Gate prefill_gemm_pin;
    Gate sliding_l2_split;
    Gate moe_mma;
    mutable std::mutex notes_mu;
    std::unordered_map<std::string, std::pair<std::size_t, std::string>> notes;

    void reset();
    void note(const char* tag, const char* reason);
    void emit(const Summary& summary) const;
};

State& state();

struct Range {
#ifdef SEPPIA_HAS_NVTX
    explicit Range(const char* name) noexcept { nvtxRangePushA(name); }
    ~Range() noexcept { nvtxRangePop(); }
#else
    explicit Range(const char*) noexcept {}
#endif
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

}  // namespace seppia::perf
