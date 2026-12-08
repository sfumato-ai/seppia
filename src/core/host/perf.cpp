#include "core/host/perf.h"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>

namespace seppia::perf {
namespace {

std::string format_gate(const Gate& g) {
    if (!g.seen) return "N/A";
    if (!g.off) return "ON";
    return "OFF(" + (g.reason.empty() ? std::string("unknown") : g.reason) + ")";
}

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

}  // namespace

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph = spec_graph = l2_hints = prefill_gemm_pin = sliding_l2_split = moe_mma = {};
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void State::note(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = notes[tag ? tag : "unknown"];
    ++entry.first;
    if (entry.second.empty() && reason && *reason) entry.second = reason;
}

struct PerfSinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
};

PerfSinkState& sink_state() {
    static PerfSinkState st;
    return st;
}

void set_sink(Sink sink) {
    auto& st = sink_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) { sink_state().echo.store(enabled); }

void State::emit(const Summary& s) const {
    {
        auto& sink_st = sink_state();
        std::lock_guard<std::mutex> lk(sink_st.mu);
        if (sink_st.sink) sink_st.sink(s);
        if (!sink_st.echo.load()) return;
    }
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) / static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    const char* kv_ptr = s.kv_format.empty() ? "" : s.kv_format.data();
    const char* reuse_ptr = s.reuse_mode.empty() ? "" : s.reuse_mode.data();
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[seppia:perf] decode_graph=%s spec_graph=%s l2_hints=%s prefill_gemm_pin=%s sliding_l2_split=%s "
        "moe_mma=%s kv_format=%.*s reuse=%.*s reused=%d prefilled=%d generated=%d accept=%.2f/rnd "
        "prefill=%.3fs decode=%.3fs ttft=%.3fs total=%.3fs",
        format_gate(decode_graph).c_str(), format_gate(spec_graph).c_str(), format_gate(l2_hints).c_str(),
        format_gate(prefill_gemm_pin).c_str(), format_gate(sliding_l2_split).c_str(),
        format_gate(moe_mma).c_str(),
        static_cast<int>(s.kv_format.size()), kv_ptr,
        static_cast<int>(s.reuse_mode.size()), reuse_ptr,
        s.reused_tokens, s.prompt_tokens - s.reused_tokens,
        s.generated_tokens, accept, s.prefill_s, s.decode_s, s.ttft_s, total_s);
    write_stderr(buf);

    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    const std::pair<const char*, const Gate*> gates[] = {
        {"decode_graph", &decode_graph},
        {"spec_graph", &spec_graph},
        {"l2_hints", &l2_hints},
        {"prefill_gemm_pin", &prefill_gemm_pin},
        {"sliding_l2_split", &sliding_l2_split},
        {"moe_mma", &moe_mma},
    };
    for (const auto& [name, g] : gates) {
        if (g->warn_off) {
            add_warn(std::string(name) + "=OFF(" + (g->reason.empty() ? std::string("unknown") : g->reason) + ")");
        }
    }
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        for (const auto& [tag, info] : notes) {
            add_warn(tag + "(x" + std::to_string(info.first) + ": " +
                     (info.second.empty() ? std::string("fallback") : info.second) + ")");
        }
    }
    if (!warns.empty()) write_stderr("[seppia:perf:warn] " + warns);
}

}  // namespace seppia::perf
