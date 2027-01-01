#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SEPPIA_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace seppia::perf {

enum class GraphKind : uint8_t {
    decode = 0,
    spec = 1,
    mega = 2,
    wide_suffix = 3,
    batch_tree = 4,
    count = 5,
};

enum class GateKind : uint8_t {
    l2_hints = 0,
    l2_persist = 1,
    prefill_gemm_pin = 2,
    sliding_l2_split = 3,
    moe_mma = 4,
    count = 5,
};

inline constexpr std::size_t k_graph_count = static_cast<std::size_t>(GraphKind::count);
inline constexpr std::size_t k_gate_count = static_cast<std::size_t>(GateKind::count);

inline constexpr std::array<std::string_view, k_graph_count> k_graph_names = {
    "decode_graph", "spec_graph", "mega_graph", "wide_suffix", "batch_tree",
};

inline constexpr std::array<std::string_view, k_gate_count> k_gate_names = {
    "l2_hints", "l2_persist", "prefill_gemm_pin", "sliding_l2_split", "moe_mma",
};

struct Gate {
    std::atomic<bool> seen{false};
    std::atomic<bool> off{false};
    std::atomic<bool> warn_off{false};
    mutable std::mutex reason_mu;
    std::string reason;
    std::string mode;
    uint8_t slot_index = 0xFF;
    bool is_graph_slot = false;

    Gate() noexcept = default;
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(reason_mu);
        seen.store(false, std::memory_order_relaxed);
        off.store(false, std::memory_order_relaxed);
        warn_off.store(false, std::memory_order_relaxed);
        reason.clear();
        mode.clear();
    }

    void hit(bool active, std::string_view off_reason = {}, bool is_warn = true,
             std::string_view on_mode = {});

    void hit(bool active, const char* off_reason, bool is_warn = true,
             std::string_view on_mode = {}) {
        hit(active, off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn,
            on_mode);
    }

    void hit_direct(bool active, std::string_view off_reason = {}, bool is_warn = true,
                    std::string_view on_mode = {}) {
        if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
        if (active) {
            if (!on_mode.empty()) {
                std::lock_guard<std::mutex> lk(reason_mu);
                mode = std::string(on_mode);
            }
            return;
        }
        std::lock_guard<std::mutex> lk(reason_mu);
        const bool was_off = off.load(std::memory_order_acquire);
        const bool was_warn = warn_off.load(std::memory_order_acquire);
        if (!was_off || (is_warn && !was_warn)) {
            reason = off_reason.empty() ? std::string("unknown") : std::string(off_reason);
            if (is_warn) warn_off.store(true, std::memory_order_release);
            off.store(true, std::memory_order_release);
        }
    }

    std::string reason_str() const {
        std::lock_guard<std::mutex> lk(reason_mu);
        return reason.empty() ? std::string("unknown") : reason;
    }

    std::string format() const;
};

struct GraphStats : Gate {
    std::atomic<int> captures{0};
    std::atomic<int> replays{0};

    void reset() noexcept {
        Gate::reset();
        captures.store(0, std::memory_order_relaxed);
        replays.store(0, std::memory_order_relaxed);
    }

    void reset_request() noexcept {
        captures.store(0, std::memory_order_relaxed);
        replays.store(0, std::memory_order_relaxed);
        if (warn_off.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(reason_mu);
            if (warn_off.load(std::memory_order_relaxed)) {
                warn_off.store(false, std::memory_order_release);
                off.store(false, std::memory_order_release);
                reason.clear();
            }
        }
    }

    void record_capture() noexcept;
    void record_replay() noexcept;
    void record_off(std::string_view off_reason, bool is_warn = false);

    void record_off(const char* off_reason, bool is_warn = false) {
        record_off(off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn);
    }

    std::string format() const;
};

inline constexpr std::size_t k_max_perf_note_tags = 64;

enum class NoteSeverity : uint8_t {
    info,
    warn,
};

struct NoteEntry {
    std::string tag;
    std::size_t count = 0;
    std::string reason;
    NoteSeverity severity = NoteSeverity::warn;
    bool persist = false;
    bool already_counted = false;
};

struct ScopedGraph {
    int captures = 0;
    int replays = 0;
    bool seen = false;
    bool off = false;
    bool warn_off = false;
    std::string off_reason;
};

struct Metrics;

class RequestScope {
  public:
    static constexpr int k_max_notes = 16;

    explicit RequestScope(Metrics* metrics_in = nullptr,
                          bool forward_notes_to_engine_in = false) noexcept;
    ~RequestScope() noexcept;

    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;
    RequestScope(RequestScope&&) = delete;
    RequestScope& operator=(RequestScope&&) = delete;

    static RequestScope* current() noexcept;

    void record_note(const char* tag, const char* reason, std::size_t delta = 1,
                     bool already_counted = false, NoteSeverity severity = NoteSeverity::warn);

    ScopedGraph& graph(GraphKind kind) noexcept {
        return graphs[static_cast<std::size_t>(kind)];
    }
    const ScopedGraph& graph(GraphKind kind) const noexcept {
        return graphs[static_cast<std::size_t>(kind)];
    }

    Metrics* metrics = nullptr;
    bool forward_notes_to_engine = false;
    std::array<NoteEntry, k_max_notes> notes{};
    int note_count = 0;
    int dropped_notes = 0;
    int dropped_counted_notes = 0;
    std::array<ScopedGraph, k_graph_count> graphs{};

  private:
    RequestScope* prev_ = nullptr;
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
    float spec_cal = 1.0f;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    std::size_t vram_used_bytes = 0;
    std::size_t vram_total_bytes = 0;
    bool has_spill = false;
    std::string_view spill_mode = "gpu";
    double spill_hit_pct = 0.0;
    uint64_t spill_cpu_misses = 0;
    uint64_t spill_promotions = 0;
    int spill_crossover_tokens = 0;
    bool has_kv_resident = false;
    int kv_resident_pages = 0;
    double kv_resident_hit_pct = 0.0;
};

struct Metrics {
    Metrics() noexcept {
        for (std::size_t i = 0; i < k_graph_count; ++i) {
            graphs[i].slot_index = static_cast<uint8_t>(i);
            graphs[i].is_graph_slot = true;
        }
        for (std::size_t i = 0; i < k_gate_count; ++i) {
            gates[i].slot_index = static_cast<uint8_t>(i);
            gates[i].is_graph_slot = false;
        }
    }

    Metrics(const Metrics&) = delete;
    Metrics& operator=(const Metrics&) = delete;

    std::atomic<bool> strict_fastpath{false};
    std::array<GraphStats, k_graph_count> graphs{};
    std::array<Gate, k_gate_count> gates{};
    std::atomic<uint64_t> live_graph_instantiations{0};
    mutable std::mutex notes_mu;
    std::unordered_map<std::string, NoteEntry> notes;
    std::unordered_map<std::string, uint64_t> fallback_counts;
    std::vector<NoteEntry> pending_worker_notes;
    int dropped_worker_notes = 0;

    GraphStats& graph(GraphKind kind) noexcept { return graphs[static_cast<std::size_t>(kind)]; }
    const GraphStats& graph(GraphKind kind) const noexcept {
        return graphs[static_cast<std::size_t>(kind)];
    }
    Gate& gate(GateKind kind) noexcept { return gates[static_cast<std::size_t>(kind)]; }
    const Gate& gate(GateKind kind) const noexcept {
        return gates[static_cast<std::size_t>(kind)];
    }

    GraphStats& decode_graph() noexcept { return graph(GraphKind::decode); }
    const GraphStats& decode_graph() const noexcept { return graph(GraphKind::decode); }
    GraphStats& spec_graph() noexcept { return graph(GraphKind::spec); }
    const GraphStats& spec_graph() const noexcept { return graph(GraphKind::spec); }
    GraphStats& mega_graph() noexcept { return graph(GraphKind::mega); }
    const GraphStats& mega_graph() const noexcept { return graph(GraphKind::mega); }
    GraphStats& wide_suffix() noexcept { return graph(GraphKind::wide_suffix); }
    const GraphStats& wide_suffix() const noexcept { return graph(GraphKind::wide_suffix); }
    GraphStats& batch_tree() noexcept { return graph(GraphKind::batch_tree); }
    const GraphStats& batch_tree() const noexcept { return graph(GraphKind::batch_tree); }

    Gate& l2_hints() noexcept { return gate(GateKind::l2_hints); }
    const Gate& l2_hints() const noexcept { return gate(GateKind::l2_hints); }
    Gate& l2_persist() noexcept { return gate(GateKind::l2_persist); }
    const Gate& l2_persist() const noexcept { return gate(GateKind::l2_persist); }
    Gate& prefill_gemm_pin() noexcept { return gate(GateKind::prefill_gemm_pin); }
    const Gate& prefill_gemm_pin() const noexcept { return gate(GateKind::prefill_gemm_pin); }
    Gate& sliding_l2_split() noexcept { return gate(GateKind::sliding_l2_split); }
    const Gate& sliding_l2_split() const noexcept { return gate(GateKind::sliding_l2_split); }
    Gate& moe_mma() noexcept { return gate(GateKind::moe_mma); }
    const Gate& moe_mma() const noexcept { return gate(GateKind::moe_mma); }

    void reset();
    void reset_request();
    void record_live_graph_inst(uint64_t delta = 1) noexcept;
    void record_graph(GraphKind kind, bool active, std::string_view off_reason = {},
                      bool is_warn = false);
    void record_mega_graph(bool active, std::string_view off_reason = {}, bool is_warn = false) {
        record_graph(GraphKind::mega, active, off_reason, is_warn);
    }
    void record_mega_graph(bool active, const char* off_reason, bool is_warn = false) {
        record_mega_graph(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                          is_warn);
    }
    void record_wide_suffix(bool active, std::string_view off_reason = {}, bool is_warn = false) {
        record_graph(GraphKind::wide_suffix, active, off_reason, is_warn);
    }
    void record_wide_suffix(bool active, const char* off_reason, bool is_warn = false) {
        record_wide_suffix(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                           is_warn);
    }
    void record_batch_tree(bool active, std::string_view off_reason = {}, bool is_warn = false) {
        record_graph(GraphKind::batch_tree, active, off_reason, is_warn);
    }
    void record_batch_tree(bool active, const char* off_reason, bool is_warn = false) {
        record_batch_tree(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                          is_warn);
    }

    void record_fallback(std::string_view tag, uint64_t delta = 1);
    void note(const char* tag, const char* reason, NoteSeverity severity = NoteSeverity::warn);
    void note_engine(const char* tag, const char* reason,
                     NoteSeverity severity = NoteSeverity::warn);
    void record_worker_note(const char* tag, const char* reason,
                            NoteSeverity severity = NoteSeverity::warn);
    void drain_worker_notes(RequestScope& dst);
    std::array<int, k_graph_count> snapshot_replays() const noexcept;
    void sync_request_scope(RequestScope& dst,
                            const std::array<int, k_graph_count>& replays_before) const;
    std::size_t engine_note_count(std::string_view tag) const;
    std::vector<NoteEntry> snapshot_engine_notes() const;
    std::vector<std::pair<std::string, uint64_t>> snapshot_notes() const;
    std::vector<std::pair<std::string, uint64_t>> snapshot_fallbacks() const;
    std::string format_summary(const Summary& summary) const;
    std::string format_warnings() const;
    void emit(const Summary& summary, bool strict = false) const;
};

Metrics& state();

std::string format_summary(const RequestScope& scope, const Summary& summary);
std::string format_warnings(const RequestScope& scope);
void emit(const RequestScope& scope, const Summary& summary);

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
