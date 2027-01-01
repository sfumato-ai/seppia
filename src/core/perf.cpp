#include "core/perf.h"

#include "core/log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::perf {
namespace {

constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;

std::string fmt_fixed(int precision, double value) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.*f", precision, value);
    if (n <= 0) return "0";
    return std::string(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1));
}

std::string fmt_warn_off(std::string_view name, std::string_view reason) {
    std::string out(name);
    out += "=OFF(";
    out += reason;
    out += ')';
    return out;
}

std::string fmt_warn_note(std::string_view tag, int count, std::string_view reason) {
    std::string out(tag);
    out += "(x";
    out += std::to_string(count);
    out += ": ";
    out += reason.empty() ? std::string_view("fallback") : reason;
    out += ')';
    return out;
}

thread_local RequestScope* t_current_scope = nullptr;

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

struct PerfSinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
};

PerfSinkState& active_sink() {
    static PerfSinkState st;
    return st;
}

std::string format_scoped_graph(const ScopedGraph& sg, const GraphStats* fallback) {
    if (!sg.seen) return fallback ? fallback->format() : std::string("N/A");
    const std::string& r = sg.off_reason.empty() ? std::string("unknown") : sg.off_reason;
    if (sg.replays > 0) {
        if (sg.off) return "ON(replays=" + std::to_string(sg.replays) + ",partial=" + r + ")";
        return "ON(replays=" + std::to_string(sg.replays) + ")";
    }
    if (sg.off) return "OFF(" + r + ")";
    return "ON";
}

std::string format_summary_line(const Summary& s,
                                const std::array<std::string, k_graph_count>& graph_strs,
                                const std::array<Gate, k_gate_count>& gates) {
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) /
                                    static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    const int safe_prompt = std::max(0, s.prompt_tokens);
    const int safe_reused = std::clamp(s.reused_tokens, 0, safe_prompt);
    std::string line;
    line.reserve(512);
    line += "[seppia:perf] decode_graph=";
    line += graph_strs[static_cast<std::size_t>(GraphKind::decode)];
    line += " spec_graph=";
    line += graph_strs[static_cast<std::size_t>(GraphKind::spec)];
    line += " mega_graph=";
    line += graph_strs[static_cast<std::size_t>(GraphKind::mega)];
    line += " wide_suffix=";
    line += graph_strs[static_cast<std::size_t>(GraphKind::wide_suffix)];
    line += " batch_tree=";
    line += graph_strs[static_cast<std::size_t>(GraphKind::batch_tree)];
    line += " l2_hints=";
    line += gates[static_cast<std::size_t>(GateKind::l2_hints)].format();
    line += " l2_persist=";
    line += gates[static_cast<std::size_t>(GateKind::l2_persist)].format();
    line += " prefill_gemm_pin=";
    line += gates[static_cast<std::size_t>(GateKind::prefill_gemm_pin)].format();
    line += " sliding_l2_split=";
    line += gates[static_cast<std::size_t>(GateKind::sliding_l2_split)].format();
    line += " moe_mma=";
    line += gates[static_cast<std::size_t>(GateKind::moe_mma)].format();
    line += " kv_format=";
    line += s.kv_format;
    line += " reuse=";
    line += s.reuse_mode;
    line += " reused=";
    line += std::to_string(safe_reused);
    line += " prefilled=";
    line += std::to_string(safe_prompt - safe_reused);
    line += " generated=";
    line += std::to_string(s.generated_tokens);
    line += " accept=";
    line += fmt_fixed(2, accept);
    line += "/rnd";
    if (s.spec_rounds > 0) {
        line += " spec_cal=";
        line += fmt_fixed(2, static_cast<double>(s.spec_cal));
    }
    line += " prefill=";
    line += fmt_fixed(3, s.prefill_s);
    line += "s decode=";
    line += fmt_fixed(3, s.decode_s);
    line += "s ttft=";
    line += fmt_fixed(3, s.ttft_s);
    line += "s total=";
    line += fmt_fixed(3, total_s);
    line += 's';
    if (s.vram_total_bytes > 0) {
        line += " vram=";
        line += fmt_fixed(2, static_cast<double>(s.vram_used_bytes) / k_gib_bytes);
        line += '/';
        line += fmt_fixed(2, static_cast<double>(s.vram_total_bytes) / k_gib_bytes);
        line += "GiB";
    }
    if (s.has_spill) {
        line += " spill_mode=";
        line += s.spill_mode;
        line += " spill_hit=";
        line += fmt_fixed(1, s.spill_hit_pct);
        line += "% cpu_misses=";
        line += std::to_string(s.spill_cpu_misses);
        line += " promotions=";
        line += std::to_string(s.spill_promotions);
        line += " m_cross=";
        line += std::to_string(s.spill_crossover_tokens);
    }
    if (s.has_kv_resident) {
        line += " kv_res=ON(W=";
        line += std::to_string(s.kv_resident_pages);
        line += ",hit=";
        line += fmt_fixed(1, s.kv_resident_hit_pct);
        line += "%)";
    }
    return line;
}

void emit_formatted(const Summary& s, const std::string& summary_line, const std::string& warns,
                    bool strict_fastpath) {
    Sink cb;
    bool echo = true;
    {
        auto& sink_st = active_sink();
        std::lock_guard<std::mutex> lk(sink_st.mu);
        cb = sink_st.sink;
        echo = sink_st.echo.load(std::memory_order_acquire);
    }
    if (cb) cb(s);
    if (log::is_zdr()) {
        if (!warns.empty() && strict_fastpath) {
            throw std::runtime_error("seppia: strict_fastpath violated: " + warns);
        }
        return;
    }
    if (log::format() == log::Format::json) {
        if (echo) log::emit("perf", summary_line);
        if (!warns.empty()) log::warn("[seppia:perf:warn] " + warns);
    } else if (echo) {
        write_stderr(summary_line);
        if (!warns.empty()) {
            const std::string warn_line = "[seppia:perf:warn] " + warns;
            write_stderr(warn_line);
            log::record("warn", warn_line);
        }
    } else if (!warns.empty()) {
        log::warn("[seppia:perf:warn] " + warns);
    }
    if (!warns.empty() && strict_fastpath) {
        throw std::runtime_error("seppia: strict_fastpath violated: " + warns);
    }
}

void upsert_note_map(std::unordered_map<std::string, NoteEntry>& dst, const char* tag,
                     const char* reason, NoteSeverity severity, bool persist) {
    const std::string key = (tag && *tag) ? std::string(tag) : std::string("unknown");
    auto it = dst.find(key);
    if (it == dst.end() && dst.size() >= k_max_perf_note_tags) {
        auto& other = dst["other"];
        if (other.tag.empty()) {
            other.tag = "other";
            other.severity = severity;
        } else if (severity == NoteSeverity::warn) {
            other.severity = NoteSeverity::warn;
        }
        ++other.count;
        if (other.reason.empty()) other.reason = "fallback tag cap reached";
        if (persist) other.persist = true;
        return;
    }
    auto& entry = (it != dst.end()) ? it->second : dst[key];
    if (entry.tag.empty()) {
        entry.tag = key;
        entry.severity = severity;
    } else if (severity == NoteSeverity::warn) {
        entry.severity = NoteSeverity::warn;
    }
    ++entry.count;
    if (entry.reason.empty() && reason && *reason) entry.reason = reason;
    if (persist) entry.persist = true;
}

void add_capped_count(std::unordered_map<std::string, uint64_t>& counts, std::string_view tag,
                      uint64_t delta) {
    if (delta == 0) return;
    const std::string key = tag.empty() ? std::string("unknown") : std::string(tag);
    if (const auto it = counts.find(key); it != counts.end()) {
        it->second += delta;
        return;
    }
    if (counts.size() >= k_max_perf_note_tags) {
        counts["other"] += delta;
        return;
    }
    counts.emplace(key, delta);
}

bool is_global_slot(const Gate* self) noexcept {
    if (self->slot_index == 0xFF) return false;
    const Metrics& g = state();
    if (self->is_graph_slot) {
        return self->slot_index < k_graph_count && self == &g.graphs[self->slot_index];
    }
    return self->slot_index < k_gate_count && self == &g.gates[self->slot_index];
}

}  // namespace

RequestScope::RequestScope(Metrics* metrics_in, bool forward_notes_to_engine_in) noexcept
    : metrics(metrics_in),
      forward_notes_to_engine(forward_notes_to_engine_in),
      prev_(t_current_scope) {
    t_current_scope = this;
}

RequestScope::~RequestScope() noexcept { t_current_scope = prev_; }

RequestScope* RequestScope::current() noexcept { return t_current_scope; }

void RequestScope::record_note(const char* tag, const char* reason, std::size_t delta,
                               bool already_counted, NoteSeverity severity) {
    if (delta == 0) return;
    const std::string_view key = (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
    for (int i = 0; i < note_count; ++i) {
        auto& existing = notes[static_cast<std::size_t>(i)];
        if (existing.tag == key) {
            existing.count += delta;
            if (!already_counted) existing.already_counted = false;
            if (severity == NoteSeverity::warn) existing.severity = NoteSeverity::warn;
            if (existing.reason.empty() && reason && *reason) existing.reason = reason;
            return;
        }
    }
    if (note_count >= k_max_notes) {
        if (severity == NoteSeverity::warn) {
            if (already_counted) dropped_counted_notes += static_cast<int>(delta);
            else dropped_notes += static_cast<int>(delta);
        }
        return;
    }
    NoteEntry& entry = notes[static_cast<std::size_t>(note_count++)];
    entry.tag = std::string(key);
    entry.count = delta;
    entry.reason = (reason && *reason) ? std::string(reason) : std::string();
    entry.severity = severity;
    entry.already_counted = already_counted;
}

void Gate::hit(bool active, std::string_view off_reason, bool is_warn, std::string_view on_mode) {
    if (RequestScope* sc = t_current_scope;
        sc != nullptr && sc->metrics != nullptr && is_global_slot(this)) {
        if (is_graph_slot) {
            sc->metrics->graphs[slot_index].hit_direct(active, off_reason, is_warn, on_mode);
        } else {
            sc->metrics->gates[slot_index].hit_direct(active, off_reason, is_warn, on_mode);
        }
        return;
    }
    hit_direct(active, off_reason, is_warn, on_mode);
}

std::string Gate::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    if (off.load(std::memory_order_acquire)) return "OFF(" + reason_str() + ")";
    std::lock_guard<std::mutex> lk(reason_mu);
    return mode.empty() ? std::string("ON") : "ON(" + mode + ")";
}

void GraphStats::record_capture() noexcept {
    if (RequestScope* sc = t_current_scope; sc != nullptr && is_global_slot(this)) {
        ScopedGraph& sg = sc->graphs[slot_index];
        ++sg.captures;
        sg.seen = true;
        if (sc->metrics != nullptr) {
            auto& slot = sc->metrics->graphs[slot_index];
            slot.captures.fetch_add(1, std::memory_order_relaxed);
            slot.seen.store(true, std::memory_order_release);
        }
        return;
    }
    captures.fetch_add(1, std::memory_order_relaxed);
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
}

void GraphStats::record_replay() noexcept {
    if (RequestScope* sc = t_current_scope; sc != nullptr && is_global_slot(this)) {
        ScopedGraph& sg = sc->graphs[slot_index];
        ++sg.replays;
        sg.seen = true;
        if (sc->metrics != nullptr) {
            auto& slot = sc->metrics->graphs[slot_index];
            slot.replays.fetch_add(1, std::memory_order_relaxed);
            slot.seen.store(true, std::memory_order_release);
        }
        return;
    }
    replays.fetch_add(1, std::memory_order_relaxed);
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
}

void GraphStats::record_off(std::string_view off_reason, bool is_warn) {
    if (RequestScope* sc = t_current_scope; sc != nullptr && is_global_slot(this)) {
        ScopedGraph& sg = sc->graphs[slot_index];
        sg.seen = true;
        if (!sg.off || (is_warn && !sg.warn_off)) {
            sg.off = true;
            if (is_warn) sg.warn_off = true;
            sg.off_reason = off_reason.empty() ? std::string("unknown") : std::string(off_reason);
        }
        if (sc->metrics != nullptr) {
            sc->metrics->graphs[slot_index].hit_direct(false, off_reason, is_warn);
        }
        return;
    }
    hit_direct(false, off_reason, is_warn);
}

std::string GraphStats::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    const int reps = replays.load(std::memory_order_relaxed);
    const bool is_off = off.load(std::memory_order_acquire);
    if (reps > 0) {
        if (is_off) return "ON(replays=" + std::to_string(reps) + ",partial=" + reason_str() + ")";
        return "ON(replays=" + std::to_string(reps) + ")";
    }
    if (is_off) return "OFF(" + reason_str() + ")";
    return "ON";
}

Metrics& state() {
    static Metrics instance;
    return instance;
}

void Metrics::reset() {
    for (auto& g : graphs) g.reset();
    for (auto& g : gates) g.reset();
    live_graph_instantiations.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
    fallback_counts.clear();
    pending_worker_notes.clear();
    dropped_worker_notes = 0;
}

void Metrics::reset_request() {
    for (auto& g : graphs) g.reset_request();
    std::lock_guard<std::mutex> lk(notes_mu);
    std::erase_if(notes, [](const auto& kv) { return !kv.second.persist; });
}

void Metrics::record_live_graph_inst(uint64_t delta) noexcept {
    if (this == &state()) {
        if (RequestScope* sc = t_current_scope; sc != nullptr && sc->metrics != nullptr) {
            sc->metrics->live_graph_instantiations.fetch_add(delta, std::memory_order_relaxed);
            return;
        }
    }
    live_graph_instantiations.fetch_add(delta, std::memory_order_relaxed);
}

void Metrics::record_graph(GraphKind kind, bool active, std::string_view off_reason, bool is_warn) {
    GraphStats& slot = graph(kind);
    if (active) slot.record_replay();
    else slot.record_off(off_reason, is_warn);
}

void Metrics::record_fallback(std::string_view tag, uint64_t delta) {
    std::lock_guard<std::mutex> lk(notes_mu);
    add_capped_count(fallback_counts, tag, delta);
}

void Metrics::note(const char* tag, const char* reason, NoteSeverity severity) {
    if (this == &state()) {
        if (RequestScope* sc = t_current_scope; sc != nullptr) {
            if (sc->forward_notes_to_engine && sc->metrics != nullptr) {
                sc->metrics->record_worker_note(tag, reason, severity);
                return;
            }
            sc->record_note(tag, reason, 1, false, severity);
            return;
        }
    }
    std::lock_guard<std::mutex> lk(notes_mu);
    upsert_note_map(notes, tag, reason, severity, false);
}

void Metrics::note_engine(const char* tag, const char* reason, NoteSeverity severity) {
    if (this == &state()) {
        if (RequestScope* sc = t_current_scope; sc != nullptr && sc->metrics != nullptr) {
            sc->metrics->note_engine(tag, reason, severity);
            return;
        }
    }
    std::lock_guard<std::mutex> lk(notes_mu);
    upsert_note_map(notes, tag, reason, severity, true);
    if (severity == NoteSeverity::warn) {
        const std::string_view key =
            (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
        add_capped_count(fallback_counts, key, 1);
    }
}

void Metrics::record_worker_note(const char* tag, const char* reason, NoteSeverity severity) {
    const std::string_view key =
        (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
    std::lock_guard<std::mutex> lk(notes_mu);
    if (severity == NoteSeverity::warn) {
        add_capped_count(fallback_counts, key, 1);
    }
    for (NoteEntry& e : pending_worker_notes) {
        if (e.tag == key) {
            ++e.count;
            if (severity == NoteSeverity::warn) e.severity = NoteSeverity::warn;
            if (e.reason.empty() && reason && *reason) e.reason = reason;
            return;
        }
    }
    if (pending_worker_notes.size() >= k_max_perf_note_tags) {
        if (severity == NoteSeverity::warn) ++dropped_worker_notes;
        return;
    }
    NoteEntry entry{};
    entry.tag = std::string(key);
    entry.count = 1;
    entry.reason = (reason && *reason) ? std::string(reason) : std::string();
    entry.severity = severity;
    entry.already_counted = (severity == NoteSeverity::warn);
    pending_worker_notes.push_back(std::move(entry));
}

void Metrics::drain_worker_notes(RequestScope& dst) {
    std::vector<NoteEntry> drained;
    int dropped = 0;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        if (pending_worker_notes.empty() && dropped_worker_notes == 0) return;
        drained.swap(pending_worker_notes);
        dropped = dropped_worker_notes;
        dropped_worker_notes = 0;
    }
    for (const NoteEntry& e : drained) {
        dst.record_note(e.tag.c_str(), e.reason.c_str(), e.count, e.already_counted, e.severity);
    }
    dst.dropped_counted_notes += dropped;
}

std::array<int, k_graph_count> Metrics::snapshot_replays() const noexcept {
    std::array<int, k_graph_count> out{};
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        out[i] = graphs[i].replays.load(std::memory_order_relaxed);
    }
    return out;
}

void Metrics::sync_request_scope(RequestScope& dst,
                                 const std::array<int, k_graph_count>& replays_before) const {
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        ScopedGraph& sg = dst.graphs[i];
        const GraphStats& src = graphs[i];
        if (sg.seen || !src.seen.load(std::memory_order_acquire)) continue;
        const int delta = src.replays.load(std::memory_order_relaxed) - replays_before[i];
        const bool is_off = src.off.load(std::memory_order_acquire);
        const bool is_warn_off = src.warn_off.load(std::memory_order_acquire);
        if (i <= static_cast<std::size_t>(GraphKind::spec)) {
            sg.seen = true;
            sg.replays = std::max(0, delta);
            sg.off = is_off;
            sg.warn_off = is_warn_off;
            if (is_off) sg.off_reason = src.reason_str();
        } else if (delta > 0 || is_off) {
            sg.seen = true;
            sg.replays = std::max(0, delta);
            sg.off = is_off;
            sg.warn_off = is_warn_off;
            if (is_off) sg.off_reason = src.reason_str();
        }
    }
}

std::size_t Metrics::engine_note_count(std::string_view tag) const {
    if (this == &state()) {
        if (RequestScope* sc = t_current_scope; sc != nullptr && sc->metrics != nullptr) {
            return sc->metrics->engine_note_count(tag);
        }
    }
    std::lock_guard<std::mutex> lk(notes_mu);
    const auto it = notes.find(std::string(tag));
    return (it != notes.end() && it->second.persist) ? it->second.count : 0;
}

std::vector<NoteEntry> Metrics::snapshot_engine_notes() const {
    std::vector<NoteEntry> out;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        out.reserve(notes.size());
        for (const auto& [tag, entry] : notes) {
            (void)tag;
            if (entry.persist) out.push_back(entry);
        }
    }
    std::sort(out.begin(), out.end(),
              [](const NoteEntry& a, const NoteEntry& b) { return a.tag < b.tag; });
    return out;
}

std::vector<std::pair<std::string, uint64_t>> Metrics::snapshot_notes() const {
    std::vector<std::pair<std::string, uint64_t>> out;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        out.reserve(notes.size());
        for (const auto& [tag, info] : notes) {
            out.emplace_back(tag, static_cast<uint64_t>(info.count));
        }
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

std::vector<std::pair<std::string, uint64_t>> Metrics::snapshot_fallbacks() const {
    std::vector<std::pair<std::string, uint64_t>> out;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        out.reserve(fallback_counts.size());
        for (const auto& [tag, count] : fallback_counts) out.emplace_back(tag, count);
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

void set_sink(Sink sink) {
    auto& st = active_sink();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) {
    active_sink().echo.store(enabled, std::memory_order_release);
}

std::string Metrics::format_summary(const Summary& s) const {
    std::array<std::string, k_graph_count> graph_strs{};
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        graph_strs[i] = graphs[i].format();
    }
    return format_summary_line(s, graph_strs, gates);
}

std::string Metrics::format_warnings() const {
    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        if (graphs[i].warn_off.load(std::memory_order_acquire)) {
            add_warn(fmt_warn_off(k_graph_names[i], graphs[i].reason_str()));
        }
    }
    for (std::size_t i = 0; i < k_gate_count; ++i) {
        if (gates[i].warn_off.load(std::memory_order_acquire)) {
            add_warn(fmt_warn_off(k_gate_names[i], gates[i].reason_str()));
        }
    }
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        std::vector<const std::pair<const std::string, NoteEntry>*> entries;
        entries.reserve(notes.size());
        for (const auto& kv : notes) entries.push_back(&kv);
        std::sort(entries.begin(), entries.end(),
                  [](const auto* a, const auto* b) { return a->first < b->first; });
        for (const auto* kv : entries) {
            const NoteEntry& info = kv->second;
            if (info.severity != NoteSeverity::warn) continue;
            add_warn(fmt_warn_note(kv->first, info.count, info.reason));
        }
    }
    return warns;
}

void Metrics::emit(const Summary& s, bool strict) const {
    emit_formatted(s, format_summary(s), format_warnings(), strict);
}

std::string format_summary(const RequestScope& scope, const Summary& s) {
    const Metrics& src = scope.metrics ? *scope.metrics : state();
    std::array<std::string, k_graph_count> graph_strs{};
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        graph_strs[i] = format_scoped_graph(scope.graphs[i], &src.graphs[i]);
    }
    return format_summary_line(s, graph_strs, src.gates);
}

std::string format_warnings(const RequestScope& scope) {
    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    for (std::size_t i = 0; i < k_graph_count; ++i) {
        const ScopedGraph& sg = scope.graphs[i];
        if (sg.warn_off) {
            add_warn(fmt_warn_off(k_graph_names[i],
                                  sg.off_reason.empty() ? std::string_view("unknown")
                                                        : std::string_view(sg.off_reason)));
        }
    }
    if (scope.metrics != nullptr) {
        for (std::size_t i = 0; i < k_gate_count; ++i) {
            if (scope.metrics->gates[i].warn_off.load(std::memory_order_acquire)) {
                add_warn(fmt_warn_off(k_gate_names[i], scope.metrics->gates[i].reason_str()));
            }
        }
    }
    const Metrics& note_src = scope.metrics ? *scope.metrics : state();
    for (const NoteEntry& info : note_src.snapshot_engine_notes()) {
        if (!info.persist || info.severity != NoteSeverity::warn) continue;
        add_warn(fmt_warn_note(info.tag, info.count, info.reason));
    }
    for (int i = 0; i < scope.note_count; ++i) {
        const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
        if (e.severity != NoteSeverity::warn) continue;
        add_warn(fmt_warn_note(e.tag, e.count, e.reason));
    }
    const int total_dropped = scope.dropped_notes + scope.dropped_counted_notes;
    if (total_dropped > 0) {
        add_warn("notes_dropped(x" + std::to_string(total_dropped) + ")");
    }
    return warns;
}

void emit(const RequestScope& scope, const Summary& s) {
    bool is_strict = false;
    if (scope.metrics != nullptr) {
        is_strict = scope.metrics->strict_fastpath.load(std::memory_order_acquire);
        for (int i = 0; i < scope.note_count; ++i) {
            const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
            if (e.severity == NoteSeverity::warn && !e.already_counted) {
                scope.metrics->record_fallback(e.tag, static_cast<uint64_t>(e.count));
            }
        }
        if (scope.dropped_notes > 0) {
            scope.metrics->record_fallback("other", static_cast<uint64_t>(scope.dropped_notes));
        }
    } else {
        Metrics& g = state();
        std::lock_guard<std::mutex> lk(g.notes_mu);
        for (int i = 0; i < scope.note_count; ++i) {
            const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
            const std::string& key =
                (!g.notes.contains(e.tag) && g.notes.size() >= k_max_perf_note_tags)
                    ? std::string("other")
                    : e.tag;
            auto& dst = g.notes[key];
            if (dst.tag.empty()) {
                dst.tag = key;
                dst.severity = e.severity;
            } else if (e.severity == NoteSeverity::warn) {
                dst.severity = NoteSeverity::warn;
            }
            dst.count += e.count;
            if (dst.reason.empty() && !e.reason.empty()) dst.reason = e.reason;
        }
        if (scope.dropped_notes > 0) {
            auto& dst = g.notes["other"];
            dst.tag = "other";
            dst.severity = NoteSeverity::warn;
            dst.count += static_cast<std::size_t>(scope.dropped_notes);
        }
    }
    emit_formatted(s, format_summary(scope, s), format_warnings(scope), is_strict);
}

}  // namespace seppia::perf
