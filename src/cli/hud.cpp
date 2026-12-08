#include "cli/hud.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/host/log.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "seppia/draft.h"
#include "seppia/kv.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace seppia::cli {
namespace {

constexpr std::string_view k_dim = "\x1b[38;2;128;128;128m";
constexpr std::string_view k_accent = "\x1b[38;2;214;160;82m";
constexpr std::string_view k_good = "\x1b[38;2;120;190;120m";
constexpr std::string_view k_warn = "\x1b[38;2;230;190;90m";
constexpr std::string_view k_bad = "\x1b[38;2;220;110;110m";
constexpr std::string_view k_off = "\x1b[0m";
constexpr std::size_t k_bar_cells = 16;
constexpr std::size_t k_history = 64;
constexpr std::size_t k_pending_cap = 32;
constexpr std::size_t k_message_rows = 4;

std::string_view field(std::string_view fields, std::string_view key) {
    std::size_t at = 0;
    while (at < fields.size()) {
        const std::size_t eq = fields.find('=', at);
        if (eq == std::string_view::npos) return {};
        const std::string_view name = fields.substr(at, eq - at);
        std::size_t end = fields.find(' ', eq + 1);
        if (end == std::string_view::npos) end = fields.size();
        if (name == key) return fields.substr(eq + 1, end - eq - 1);
        at = end + 1;
    }
    return {};
}

double field_f64(std::string_view fields, std::string_view key) {
    const std::string_view raw = field(fields, key);
    if (raw.empty()) return 0.0;
    try {
        return std::stod(std::string(raw));
    } catch (...) {
        return 0.0;
    }
}

int field_int(std::string_view fields, std::string_view key) {
    const std::string_view raw = field(fields, key);
    if (raw.empty()) return 0;
    int out = 0;
    const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), out);
    return res.ec == std::errc() ? out : 0;
}

std::string bar(double value, double total) {
    const double r = total > 0.0 ? std::clamp(value / total, 0.0, 1.0) : 0.0;
    const auto filled = static_cast<std::size_t>(std::lround(r * static_cast<double>(k_bar_cells)));
    std::string s(1, '[');
    s.append(filled, '#');
    s.append(k_bar_cells - filled, '-');
    s += ']';
    return s;
}

std::string commas(long long value) {
    std::string digits = std::to_string(value);
    std::string out;
    const std::size_t lead = digits.size() % 3 == 0 ? 3 : digits.size() % 3;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i >= lead && (i - lead) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

std::string gib(double bytes) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%.1f", bytes / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

std::string_view finish_tint(std::string_view finish) {
    if (finish == "stop" || finish == "tool_calls" || finish == "end_turn") return k_good;
    if (finish == "length") return k_warn;
    return k_bad;
}

void tint(std::string& out, bool color, std::string_view code, std::string_view text) {
    if (color) out += code;
    out += text;
    if (color) out += k_off;
}

bool enable_vt_output() {
#ifdef _WIN32
    HANDLE handle = GetStdHandle(STD_OUTPUT_HANDLE);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) return false;
    DWORD mode = 0;
    if (GetConsoleMode(handle, &mode) == 0) return false;
    if ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0) return true;
    return SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
    return true;
#endif
}

}  // namespace

std::string format_hud(const HudState& state, bool color, std::size_t rows) {
    const LiveStats& s = state.stats;
    const serve::telemetry::GpuMetrics& g = state.tel.gpu;
    const serve::telemetry::SystemMetrics& sys = state.tel.system;
    std::string out;
    char buf[320];

    std::snprintf(buf, sizeof(buf), " seppia  %-24s %-22s %s", s.model_id.c_str(),
                  s.gpu_name.c_str(), state.url.c_str());
    tint(out, color, k_accent, buf);
    out += '\n';

    std::snprintf(buf, sizeof(buf), " vram  %6s / %-6s GiB %s  util %3d%%  %4.0f/%-4.0f W  %3d C",
                  gib(static_cast<double>(s.vram_used_bytes)).c_str(),
                  gib(static_cast<double>(s.vram_total_bytes)).c_str(),
                  bar(static_cast<double>(s.vram_used_bytes),
                      static_cast<double>(s.vram_total_bytes)).c_str(),
                  g.util_pct.value_or(0), g.power_w.value_or(0.0), g.power_limit_w.value_or(0.0),
                  g.temp_c.value_or(0));
    out += buf;
    out += '\n';

    std::snprintf(buf, sizeof(buf), " ram   %6s / %-6s GiB %s  cpu  %3.0f%%  swap %s GiB",
                  gib(static_cast<double>(sys.ram_used_bytes)).c_str(),
                  gib(static_cast<double>(sys.ram_total_bytes)).c_str(),
                  bar(static_cast<double>(sys.ram_used_bytes),
                      static_cast<double>(sys.ram_total_bytes)).c_str(),
                  sys.cpu_pct.value_or(0.0), gib(static_cast<double>(sys.swap_used_bytes)).c_str());
    out += buf;
    out += '\n';

    std::snprintf(buf, sizeof(buf), " ctx   %6d / %-6d tok %s  kv %-6s  %s", s.used_ctx_tokens,
                  s.max_ctx_tokens,
                  bar(static_cast<double>(s.used_ctx_tokens),
                      static_cast<double>(std::max(s.max_ctx_tokens, 1))).c_str(),
                  std::string(kv::name_of(s.kv_format)).c_str(), s.precision_name.c_str());
    out += buf;
    out += '\n';

    std::snprintf(buf, sizeof(buf), " draft %-20s key %-7s schema %-3s  up %.0fs",
                  std::string(draft::name_of(s.drafter)).c_str(), state.key_mode.c_str(),
                  state.structured_outputs ? "on" : "off", s.ready_s);
    out += buf;
    out += '\n';

    if (state.in_flight.active) {
        const HudInFlight& f = state.in_flight;
        if (!f.prefilled) {
            if (f.rate_tok_s > 0.0 && f.prompt_tokens > 0) {
                const double done = std::min(f.elapsed_s * f.rate_tok_s,
                                             static_cast<double>(f.prompt_tokens) * 0.99);
                std::snprintf(buf, sizeof(buf),
                              " running  reading %s tok of context %s ~%.0f%% est  %.1f s",
                              commas(f.prompt_tokens).c_str(),
                              bar(done, static_cast<double>(f.prompt_tokens)).c_str(),
                              100.0 * done / static_cast<double>(f.prompt_tokens), f.elapsed_s);
            } else {
                std::snprintf(buf, sizeof(buf), " running  reading %s tok of context  %.1f s",
                              commas(f.prompt_tokens).c_str(), f.elapsed_s);
            }
        } else {
            const double decode_s = std::max(f.elapsed_s - f.prefill_s, 0.001);
            std::snprintf(buf, sizeof(buf),
                          " running  cache hit %s of %s  writing %d tok  %.0f tok/s  %.1f s",
                          commas(f.reused_tokens).c_str(), commas(f.prompt_tokens).c_str(),
                          f.generated_tokens,
                          static_cast<double>(f.generated_tokens) / decode_s, f.elapsed_s);
        }
        tint(out, color, k_accent, buf);
    } else {
        tint(out, color, k_dim, " idle");
    }
    out += '\n';

    tint(out, color, k_dim,
         " time           prompt   prefill     out    tok/s  accept   ttft  finish");
    out += '\n';

    const std::size_t shown = std::min(rows, state.recent.size());
    for (std::size_t i = state.recent.size() - shown; i < state.recent.size(); ++i) {
        const HudRequest& r = state.recent[i];
        std::snprintf(buf, sizeof(buf), " %-13s %7d %9d %7d %8.1f %7.2f %6.2f  ", r.time.c_str(),
                      r.prompt_tokens, r.prefilled_tokens, r.completion_tokens, r.tok_s, r.accept,
                      r.ttft_s);
        out += buf;
        tint(out, color, finish_tint(r.finish), r.finish);
        out += '\n';
    }
    for (std::size_t i = shown; i < rows; ++i) out += '\n';

    const std::size_t msg_shown = std::min(state.messages.size(), k_message_rows);
    for (std::size_t mi = state.messages.size() - msg_shown; mi < state.messages.size(); ++mi) {
        const HudMessage& m = state.messages[mi];
        std::string line = " ";
        line += m.time;
        line += "  ";
        line += m.text.size() > 92 ? m.text.substr(0, 89) + "..." : m.text;
        std::string_view code = k_dim;
        if (m.level == "error") code = k_bad;
        else if (m.level == "warn") code = k_warn;
        tint(out, color, code, line);
        out += '\n';
    }
    for (std::size_t mi = msg_shown; mi < k_message_rows; ++mi) out += '\n';

    const double pct = state.total > 0 ? 100.0 * static_cast<double>(state.truncated) /
                                             static_cast<double>(state.total)
                                       : 0.0;
    std::snprintf(buf, sizeof(buf),
                  " %zu requests   median %.0f tok/s   truncated %zu (%.0f%%)   cancelled %zu",
                  state.total, state.median_tok_s, state.truncated, pct, state.cancelled);
    tint(out, color, state.truncated > 0 ? k_warn : k_dim, buf);
    out += '\n';
    return out;
}

void HudTracker::note_accept(double accept) { last_accept_ = accept; }

void HudTracker::reset_in_flight() {
    state_.in_flight = HudInFlight{};
    state_.in_flight.rate_tok_s = rate_tok_s_;
}

void HudTracker::tick(double elapsed_s) {
    if (state_.in_flight.active) state_.in_flight.elapsed_s = elapsed_s;
}

void HudTracker::feed(std::string_view word, std::string_view fields) {
    if (word == "start") {
        reset_in_flight();
        state_.in_flight.active = true;
        state_.in_flight.prompt_tokens = field_int(fields, "prompt");
        prefill_mark_s_ = 0.0;
        return;
    }

    if (word == "prefilled") {
        state_.in_flight.prefilled = true;
        state_.in_flight.reused_tokens = field_int(fields, "reused");
        state_.in_flight.prefill_s = state_.in_flight.elapsed_s;
        prefill_mark_s_ = state_.in_flight.elapsed_s;
        return;
    }

    if (word == "decode") {
        state_.in_flight.generated_tokens = field_int(fields, "generated");
        return;
    }

    if (word == "cancel") {
        ++state_.cancelled;
        reset_in_flight();
        return;
    }

    if (word == "request") {
        Pending p;
        p.reused = field_int(fields, "reused");
        p.prefilled = field_int(fields, "prefilled");
        p.prefill_s = field_f64(fields, "prefill_s");
        if (p.prefilled > 0 && p.prefill_s > 0.05) {
            const double rate = static_cast<double>(p.prefilled) / p.prefill_s;
            rate_tok_s_ = rate_tok_s_ > 0.0 ? 0.5 * rate_tok_s_ + 0.5 * rate : rate;
            state_.in_flight.rate_tok_s = rate_tok_s_;
        }

        const std::string id(field(fields, "id"));
        for (std::size_t i = state_.recent.size(); i-- > 0;) {
            if (state_.recent[i].id != id) continue;
            state_.recent[i].reused_tokens = p.reused;
            state_.recent[i].prefilled_tokens = p.prefilled;
            state_.recent[i].prefill_s = p.prefill_s;
            return;
        }
        if (pending_.size() >= k_pending_cap) pending_.clear();
        pending_[id] = p;
        return;
    }

    if (word != "chat") return;

    HudRequest r;
    r.id = std::string(field(fields, "id"));
    r.time = os::local_time_hms_ms();
    r.prompt_tokens = field_int(fields, "prompt");
    r.completion_tokens = field_int(fields, "completion");
    r.tok_s = field_f64(fields, "tok_s");
    r.ttft_s = field_f64(fields, "ttft_s");
    const std::string_view finish = field(fields, "finish");
    r.finish = finish.empty() ? "none" : std::string(finish);
    r.accept = last_accept_;

    const auto it = pending_.find(r.id);
    if (it != pending_.end()) {
        r.reused_tokens = it->second.reused;
        r.prefilled_tokens = it->second.prefilled;
        r.prefill_s = it->second.prefill_s;
        pending_.erase(it);
    }

    ++state_.total;
    if (r.finish == "length") ++state_.truncated;
    if (r.tok_s > 0.0) {
        speeds_.push_back(r.tok_s);
        std::vector<double> sorted = speeds_;
        std::sort(sorted.begin(), sorted.end());
        state_.median_tok_s = sorted[sorted.size() / 2];
    }
    state_.recent.push_back(std::move(r));
    if (state_.recent.size() > k_history) state_.recent.erase(state_.recent.begin());
    reset_in_flight();
}

struct Hud::Impl {
    Refresh refresh;
    std::size_t rows = 8;
    std::size_t painted = 0;
    bool color = true;
    std::atomic<bool> stop_flag{false};
    std::thread painter;
    std::mutex mu;
    std::condition_variable cv;
    HudTracker tracker;
    std::chrono::steady_clock::time_point started{};

    void note_perf(const perf::Summary& s) {
        std::lock_guard<std::mutex> lk(mu);
        tracker.note_accept(s.spec_rounds > 0 ? static_cast<double>(s.spec_accepted_tokens) /
                                                    static_cast<double>(s.spec_rounds)
                                              : 0.0);
    }

    void note_log(std::string_view word, std::string_view fields) {
        std::lock_guard<std::mutex> lk(mu);
        if (word == "start") started = std::chrono::steady_clock::now();
        if (word == "prefilled" || word == "decode") {
            tracker.tick(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                             .count());
        }
        tracker.feed(word, fields);
        cv.notify_one();
    }

    static bool is_structured(std::string_view message) {
        for (const std::string_view w : {"start ", "request ", "chat ", "cancel "}) {
            if (message.starts_with(w)) return true;
        }
        return false;
    }

    void collect_messages() {
        std::vector<HudMessage> picked;
        for (const log::Entry& e : log::recent(128)) {
            if (e.level == "info" && is_structured(e.message)) continue;
            picked.push_back({e.time, e.level, e.message});
        }
        if (picked.size() > k_message_rows) {
            picked.erase(picked.begin(),
                         picked.end() - static_cast<std::ptrdiff_t>(k_message_rows));
        }
        tracker.state().messages = std::move(picked);
    }

    void paint() {
        HudState snapshot;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (refresh) refresh(tracker.state());
            collect_messages();
            if (tracker.state().in_flight.active) {
                tracker.tick(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                        .count());
            }
            snapshot = tracker.state();
        }
        const std::string frame = format_hud(snapshot, color, rows);

        std::string out;
        if (painted > 0) {
            char up[24];
            std::snprintf(up, sizeof(up), "[%zuA", painted);
            out += up;
        }
        std::size_t lines = 0;
        std::size_t start_at = 0;
        for (std::size_t i = 0; i < frame.size(); ++i) {
            if (frame[i] != '\n') continue;
            out.append(frame, start_at, i - start_at);
            out += "[K";
            out += '\n';
            ++lines;
            start_at = i + 1;
        }
        painted = lines;
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
    }
};

Hud::Hud() : impl_(std::make_unique<Impl>()) {}

Hud::~Hud() { stop(); }

void Hud::start(Refresh refresh, std::size_t rows) {
    impl_->refresh = std::move(refresh);
    impl_->rows = rows;
    impl_->color = enable_vt_output();

    Impl* impl = impl_.get();
    log::set_sink([impl](std::string_view word, std::string_view fields) {
        impl->note_log(word, fields);
    });
    log::set_console_echo(false);
    perf::set_sink([impl](const perf::Summary& s) { impl->note_perf(s); });
    perf::set_console_echo(false);

    impl_->painter = std::thread([impl] {
        while (!impl->stop_flag.load()) {
            impl->paint();
            std::unique_lock<std::mutex> lk(impl->mu);
            impl->cv.wait_for(lk, std::chrono::milliseconds(500));
        }
    });
}

void Hud::stop() {
    if (!impl_ || !impl_->painter.joinable()) return;
    impl_->stop_flag.store(true);
    impl_->cv.notify_all();
    impl_->painter.join();
    log::set_sink(nullptr);
    log::set_console_echo(true);
    perf::set_sink(nullptr);
    perf::set_console_echo(true);
}

}  // namespace seppia::cli
