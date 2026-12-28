#include "serve/metrics.h"

#include "core/perf.h"
#include "serve/telemetry.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace seppia::serve {
namespace {

constexpr std::array<double, 12> k_ttft_bounds = {
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
};
constexpr std::array<double, 10> k_token_bounds = {
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0,
};
constexpr std::array<double, 13> k_queue_bounds = {
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
};
constexpr std::array<double, 11> k_e2e_bounds = {
    0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
};

struct RejectMeta {
    const char* code;
    const char* reason;
};

constexpr std::array<RejectMeta, static_cast<std::size_t>(RejectReason::count)> k_reject_meta = {{
    {"400", "bad_request"},
    {"401", "unauthorized"},
    {"403", "forbidden"},
    {"404", "unknown_model"},
    {"404", "not_found"},
    {"409", "conflict"},
    {"411", "length_required"},
    {"413", "payload_too_large"},
    {"431", "header_too_large"},
    {"429", "rate_limit"},
    {"503", "server_busy"},
    {"503", "draining"},
    {"500", "internal_error"},
}};

constexpr std::array<const char*, 4> k_proto_labels = {
    "chat_completions",
    "completions",
    "anthropic_messages",
    "openai_responses",
};

constexpr std::array<const char*, 4> k_finish_labels = {
    "stop",
    "length",
    "ctx_limit",
    "cancelled",
};

constexpr std::array<const char*, 4> k_cancel_source_labels = {
    "client_disconnect",
    "admin",
    "timeout",
    "shutdown",
};

std::size_t protocol_index(ApiProtocol p) noexcept {
    switch (p) {
        case ApiProtocol::chat_completions: return 0;
        case ApiProtocol::legacy_completions: return 1;
        case ApiProtocol::anthropic_messages: return 2;
        case ApiProtocol::openai_responses: return 3;
    }
    return 0;
}

int cancel_source_index(CancelReason r) noexcept {
    switch (r) {
        case CancelReason::client_disconnect: return 0;
        case CancelReason::admin_cancel: return 1;
        case CancelReason::timeout: return 2;
        case CancelReason::shutdown: return 3;
        case CancelReason::none:
        case CancelReason::stop_sequence: return -1;
    }
    return -1;
}

void append_fixed(std::string& out, double v, int precision) {
    const double safe = std::isfinite(v) ? v : 0.0;
    char buf[64];
    const auto [ptr, ec] =
        std::to_chars(buf, buf + sizeof(buf), safe, std::chars_format::fixed, precision);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
    } else {
        out += "0";
    }
}

void append_general(std::string& out, double v, int precision) {
    const double safe = std::isfinite(v) ? v : 0.0;
    char buf[64];
    const auto [ptr, ec] =
        std::to_chars(buf, buf + sizeof(buf), safe, std::chars_format::general, precision);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
    } else {
        out += "0";
    }
}

void append_header(std::string& out, std::string_view name, std::string_view help,
                   std::string_view type) {
    out += "# HELP ";
    out += name;
    out += ' ';
    out += help;
    out += "\n# TYPE ";
    out += name;
    out += ' ';
    out += type;
    out += '\n';
}

void format_histogram(std::string& out, std::string_view name, std::string_view help,
                      const Histogram& h) {
    append_header(out, name, help, "histogram");
    const std::span<const double> b = h.bounds();
    uint64_t cumulative = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        cumulative += h.bucket_at(i);
        out += name;
        out += "_bucket{le=\"";
        append_general(out, b[i], 6);
        out += "\"} ";
        out += std::to_string(cumulative);
        out += '\n';
    }
    cumulative += h.bucket_at(b.size());
    out += name;
    out += "_bucket{le=\"+Inf\"} ";
    out += std::to_string(cumulative);
    out += '\n';

    out += name;
    out += "_sum ";
    append_fixed(out, h.sum_s(), 6);
    out += '\n';
    out += name;
    out += "_count ";
    out += std::to_string(cumulative);
    out += '\n';
}

struct KvTierRow {
    std::string model;
    const char* tier = "";
    double ratio = 0.0;
    std::size_t used = 0;
    std::size_t cap = 0;
};

void format_kv_metrics(std::string& out, const std::vector<ModelSnapshot>& snapshots) {
    std::vector<KvTierRow> rows;
    rows.reserve(snapshots.size() * 3u);
    for (const ModelSnapshot& snapshot : snapshots) {
        const std::string model_label = Metrics::escape_label(snapshot.id);
        double l1_ratio = 0.0;
        std::size_t l1_used = 0;
        std::size_t l1_cap = 0;
        if (snapshot.live.has_value()) {
            if (snapshot.live->max_ctx_tokens > 0) {
                l1_ratio = std::clamp(static_cast<double>(snapshot.live->used_ctx_tokens) /
                                          static_cast<double>(snapshot.live->max_ctx_tokens),
                                      0.0, 1.0);
            }
            l1_cap = std::max(snapshot.live->kv_bytes, snapshot.live->kv_vmm_reserved_bytes);
            l1_used = snapshot.live->kv_vmm_committed_bytes > 0
                          ? snapshot.live->kv_vmm_committed_bytes
                          : static_cast<std::size_t>(l1_ratio * static_cast<double>(l1_cap));
            if (l1_cap > 0 && l1_used > l1_cap) l1_cap = l1_used;
        }
        rows.push_back({model_label, "l1_vram", l1_ratio, l1_used, l1_cap});
        if (snapshot.live.has_value() && snapshot.live->parking.host.has_value()) {
            const tier::Usage& u = *snapshot.live->parking.host;
            const double r = u.budget_bytes > 0
                                 ? std::clamp(static_cast<double>(u.used_bytes) /
                                                  static_cast<double>(u.budget_bytes),
                                              0.0, 1.0)
                                 : 0.0;
            rows.push_back({model_label, "l2_ram", r, u.used_bytes, u.budget_bytes});
        }
        if (snapshot.live.has_value() && snapshot.live->parking.disk.has_value()) {
            const tier::Usage& u = *snapshot.live->parking.disk;
            const double r = u.budget_bytes > 0
                                 ? std::clamp(static_cast<double>(u.used_bytes) /
                                                  static_cast<double>(u.budget_bytes),
                                              0.0, 1.0)
                                 : 0.0;
            rows.push_back({model_label, "l3_disk", r, u.used_bytes, u.budget_bytes});
        }
    }
    append_header(out, "seppia_kv_cache_usage_ratio",
                  "Ratio of used KV cache to capacity by tier.", "gauge");
    for (const KvTierRow& r : rows) {
        out += "seppia_kv_cache_usage_ratio{model=\"" + r.model + "\",tier=\"" + r.tier + "\"} ";
        append_fixed(out, r.ratio, 6);
        out += '\n';
    }
    append_header(out, "seppia_kv_cache_bytes", "Used KV cache bytes by tier.", "gauge");
    for (const KvTierRow& r : rows) {
        out += "seppia_kv_cache_bytes{model=\"" + r.model + "\",tier=\"" + r.tier + "\"} " +
               std::to_string(r.used) + '\n';
    }
    append_header(out, "seppia_kv_cache_capacity_bytes", "KV cache capacity bytes by tier.",
                  "gauge");
    for (const KvTierRow& r : rows) {
        out += "seppia_kv_cache_capacity_bytes{model=\"" + r.model + "\",tier=\"" + r.tier +
               "\"} " + std::to_string(r.cap) + '\n';
    }
}

template <typename Range, typename EmitFn>
void append_header(std::string& out, std::string_view name, std::string_view help,
                   std::string_view type, const Range& items, EmitFn&& emit) {
    append_header(out, name, help, type);
    for (const auto& item : items) emit(item, name);
}

void append_model_int(std::string& out, std::string_view name, std::string_view model_id,
                      int64_t val) {
    out += name;
    out += "{model=\"" + Metrics::escape_label(model_id) + "\"} " + std::to_string(val) + '\n';
}

void append_model_u64(std::string& out, std::string_view name, std::string_view model_id,
                      uint64_t val) {
    out += name;
    out += "{model=\"" + Metrics::escape_label(model_id) + "\"} " + std::to_string(val) + '\n';
}

void append_model_fixed(std::string& out, std::string_view name, std::string_view model_id,
                        double val, int precision) {
    out += name;
    out += "{model=\"" + Metrics::escape_label(model_id) + "\"} ";
    append_fixed(out, val, precision);
    out += '\n';
}

void format_gpu_section(std::string& out, const std::vector<int>& devices) {
    if (devices.empty()) return;
    std::vector<std::pair<std::string, telemetry::GpuMetrics>> samples;
    samples.reserve(devices.size());
    for (int device : devices) {
        samples.emplace_back(std::to_string(device), telemetry::sample_gpu(device));
    }
    auto gpu_u64 = [&](auto getter) {
        return [&out, getter](const auto& s, std::string_view n) {
            if (const auto v = getter(s.second); v.has_value()) {
                out += n;
                out += "{device=\"" + s.first + "\"} " + std::to_string(*v) + '\n';
            }
        };
    };
    auto gpu_fixed = [&](int prec, auto getter) {
        return [&out, prec, getter](const auto& s, std::string_view n) {
            if (const auto v = getter(s.second); v.has_value()) {
                out += n;
                out += "{device=\"" + s.first + "\"} ";
                append_fixed(out, *v, prec);
                out += '\n';
            }
        };
    };
    append_header(out, "seppia_gpu_vram_used_bytes", "GPU VRAM used in bytes.", "gauge", samples,
                  gpu_u64([](const telemetry::GpuMetrics& g) { return g.vram_used_bytes; }));
    append_header(out, "seppia_gpu_vram_total_bytes", "GPU VRAM total in bytes.", "gauge", samples,
                  gpu_u64([](const telemetry::GpuMetrics& g) { return g.vram_total_bytes; }));
    append_header(out, "seppia_gpu_sm_utilization_ratio", "GPU SM utilization ratio [0, 1].",
                  "gauge", samples,
                  gpu_fixed(4, [](const telemetry::GpuMetrics& g) -> std::optional<double> {
                      return g.util_pct ? std::optional<double>(*g.util_pct / 100.0) : std::nullopt;
                  }));
    append_header(out, "seppia_gpu_mem_utilization_ratio", "GPU memory utilization ratio [0, 1].",
                  "gauge", samples,
                  gpu_fixed(4, [](const telemetry::GpuMetrics& g) -> std::optional<double> {
                      return g.mem_util_pct ? std::optional<double>(*g.mem_util_pct / 100.0)
                                            : std::nullopt;
                  }));
    append_header(out, "seppia_gpu_temp_celsius", "GPU temperature in Celsius.", "gauge", samples,
                  gpu_u64([](const telemetry::GpuMetrics& g) { return g.temp_c; }));
    append_header(out, "seppia_gpu_power_watts", "GPU power draw in watts.", "gauge", samples,
                  gpu_fixed(3, [](const telemetry::GpuMetrics& g) { return g.power_w; }));
    append_header(out, "seppia_gpu_power_limit_watts", "GPU enforced power limit in watts.",
                  "gauge", samples,
                  gpu_fixed(3, [](const telemetry::GpuMetrics& g) { return g.power_limit_w; }));
    append_header(out, "seppia_gpu_throttle_active", "GPU clock throttle active indicator.",
                  "gauge");
    for (const auto& [device_label, gpu_metrics] : samples) {
        const std::array<std::pair<const char*, bool>, 4> reasons{{
            {"thermal", gpu_metrics.throttle_thermal},
            {"sw_thermal", gpu_metrics.throttle_sw_thermal},
            {"power", gpu_metrics.throttle_power},
            {"hw_slowdown", gpu_metrics.throttle_hw_slowdown},
        }};
        for (const auto& [reason, active] : reasons) {
            out += "seppia_gpu_throttle_active{device=\"" + device_label + "\",reason=\"" + reason +
                   "\"} " + (active ? "1\n" : "0\n");
        }
    }
    append_header(out, "seppia_gpu_ecc_errors_total", "GPU volatile ECC errors total.", "counter");
    for (const auto& [device_label, gpu_metrics] : samples) {
        if (gpu_metrics.ecc_corrected.has_value()) {
            out += "seppia_gpu_ecc_errors_total{device=\"" + device_label +
                   "\",type=\"corrected\"} " + std::to_string(*gpu_metrics.ecc_corrected) + '\n';
        }
        if (gpu_metrics.ecc_uncorrected.has_value()) {
            out += "seppia_gpu_ecc_errors_total{device=\"" + device_label +
                   "\",type=\"uncorrected\"} " + std::to_string(*gpu_metrics.ecc_uncorrected) + '\n';
        }
    }
}

void format_perf_gates(std::string& out, const std::vector<ModelSnapshot>& snapshots) {
    append_header(out, "seppia_perf_gate_active",
                  "Fast-path performance gate active indicator (1 = ON, 0 = OFF/N/A).", "gauge");
    for (const ModelSnapshot& snapshot : snapshots) {
        if (!snapshot.live.has_value()) continue;
        const std::string model_label = Metrics::escape_label(snapshot.id);
        const PerfGates& gates_state = snapshot.live->perf_gates;
        const std::array<std::pair<const char*, const std::string*>, 10> gates{{
            {"decode_graph", &gates_state.decode_graph},
            {"spec_graph", &gates_state.spec_graph},
            {"mega_graph", &gates_state.mega_graph},
            {"wide_suffix", &gates_state.wide_suffix},
            {"batch_tree", &gates_state.batch_tree},
            {"l2_hints", &gates_state.l2_hints},
            {"l2_persist", &gates_state.l2_persist},
            {"prefill_gemm_pin", &gates_state.prefill_gemm_pin},
            {"sliding_l2_split", &gates_state.sliding_l2_split},
            {"moe_mma", &gates_state.moe_mma},
        }};
        for (const auto& [name, val] : gates) {
            const bool active = val->starts_with("ON");
            out += "seppia_perf_gate_active{model=\"" + model_label + "\",gate=\"" + name + "\"} " +
                   (active ? "1\n" : "0\n");
        }
    }
    const bool any_spill =
        std::any_of(snapshots.begin(), snapshots.end(), [](const ModelSnapshot& s) noexcept {
            return s.live.has_value() && s.live->spill.is_active;
        });
    if (!any_spill) return;
    append_header(out, "seppia_spill_hit_ratio", "Spilled-MoE GPU LRU hit ratio [0, 1].", "gauge");
    for (const ModelSnapshot& s : snapshots) {
        if (!s.live.has_value() || !s.live->spill.is_active) continue;
        const std::string model_label = Metrics::escape_label(s.id);
        out += "seppia_spill_hit_ratio{model=\"" + model_label + "\",mode=\"" +
               std::string(name_of(s.live->spill.mode)) + "\"} ";
        append_fixed(out, s.live->spill.hit_pct / 100.0, 4);
        out += '\n';
    }
    append_header(out, "seppia_spill_cpu_misses_total", "Total spilled-MoE CPU-in-place expert misses.",
                  "counter");
    for (const ModelSnapshot& s : snapshots) {
        if (!s.live.has_value() || !s.live->spill.is_active) continue;
        out += "seppia_spill_cpu_misses_total{model=\"" + Metrics::escape_label(s.id) + "\"} " +
               std::to_string(s.live->spill.cpu_misses) + '\n';
    }
    append_header(out, "seppia_spill_promotions_total", "Total spilled-MoE GPU LRU promotions.",
                  "counter");
    for (const ModelSnapshot& s : snapshots) {
        if (!s.live.has_value() || !s.live->spill.is_active) continue;
        out += "seppia_spill_promotions_total{model=\"" + Metrics::escape_label(s.id) + "\"} " +
               std::to_string(s.live->spill.promotions) + '\n';
    }
    append_header(out, "seppia_spill_crossover_tokens",
                  "Calibrated CPU-vs-GPU prefill crossover token count.", "gauge");
    for (const ModelSnapshot& s : snapshots) {
        if (!s.live.has_value() || !s.live->spill.is_active) continue;
        out += "seppia_spill_crossover_tokens{model=\"" + Metrics::escape_label(s.id) + "\"} " +
               std::to_string(s.live->spill.crossover_tokens) + '\n';
    }
}

void format_perf_notes(std::string& out, const std::vector<ModelSnapshot>& snapshots) {
    format_perf_gates(out, snapshots);
    std::map<std::string, uint64_t> merged;
    auto add_note = [&](const std::string& tag, uint64_t count) {
        if (count == 0) return;
        if (const auto it = merged.find(tag); it != merged.end()) {
            it->second += count;
        } else if (merged.size() >= perf::k_max_perf_note_tags) {
            merged["other"] += count;
        } else {
            merged.emplace(tag, count);
        }
    };
    for (const auto& [tag, count] : perf::state().snapshot_notes()) add_note(tag, count);
    for (const ModelSnapshot& s : snapshots) {
        if (!s.live.has_value()) continue;
        for (const auto& [tag, count] : s.live->perf_gates.fallback_notes) add_note(tag, count);
    }
    append_header(out, "seppia_perf_fallback_notes_total",
                  "Total performance fallback notes emitted by tag.", "counter");
    for (const auto& [tag, count] : merged) {
        out += "seppia_perf_fallback_notes_total{tag=\"" + Metrics::escape_label(tag) + "\"} " +
               std::to_string(count) + "\n";
    }
}

struct ModelCounterSnapshot {
    std::string id;
    uint64_t hits_l1 = 0;
    uint64_t hits_l2 = 0;
    uint64_t hits_l3 = 0;
    uint64_t queries = 0;
    uint64_t prompt = 0;
    uint64_t generated = 0;
    uint64_t spec_draft = 0;
    uint64_t spec_accepted = 0;
    double spec_accept_rate = 0.0;
    uint64_t preemptions = 0;
    std::array<uint64_t, 16> requests{};
    std::array<uint64_t, 4> cancels{};
};

void format_model_counter_snaps(std::string& out,
                                const std::vector<ModelCounterSnapshot>& counter_snapshots) {
    append_header(out, "seppia_requests_total",
                  "Total completed inference requests by model, protocol, and finish reason.",
                  "counter");
    for (const ModelCounterSnapshot& counter : counter_snapshots) {
        const std::string model_label = Metrics::escape_label(counter.id);
        for (std::size_t proto_index = 0; proto_index < k_proto_labels.size(); ++proto_index) {
            for (std::size_t finish_index = 0; finish_index < k_finish_labels.size();
                 ++finish_index) {
                const uint64_t value =
                    counter.requests[proto_index * k_finish_labels.size() + finish_index];
                if (value == 0) continue;
                out += "seppia_requests_total{model=\"" + model_label + "\",protocol=\"" +
                       k_proto_labels[proto_index] + "\",finish=\"" +
                       k_finish_labels[finish_index] + "\"} " + std::to_string(value) + "\n";
            }
        }
    }
    append_header(out, "seppia_requests_cancelled_total",
                  "Total cancelled inference requests by model and source.", "counter");
    for (const ModelCounterSnapshot& counter : counter_snapshots) {
        const std::string model_label = Metrics::escape_label(counter.id);
        for (std::size_t source_index = 0; source_index < k_cancel_source_labels.size();
             ++source_index) {
            out += "seppia_requests_cancelled_total{model=\"" + model_label + "\",source=\"" +
                   k_cancel_source_labels[source_index] + "\"} " +
                   std::to_string(counter.cancels[source_index]) + "\n";
        }
    }
    auto counter_u64 = [&](auto getter) {
        return [&out, getter](const ModelCounterSnapshot& c, std::string_view n) {
            append_model_u64(out, n, c.id, getter(c));
        };
    };
    append_header(out, "seppia_preemptions_total", "Total KV preemptions per model.", "counter",
                  counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.preemptions; }));
    append_header(out, "seppia_prefix_cache_hits_tokens_total",
                  "Total prompt tokens served from prefix cache by tier.", "counter");
    for (const ModelCounterSnapshot& counter : counter_snapshots) {
        const std::string model_label = Metrics::escape_label(counter.id);
        out += "seppia_prefix_cache_hits_tokens_total{model=\"" + model_label +
               "\",tier=\"l1_vram\"} " + std::to_string(counter.hits_l1) +
               "\nseppia_prefix_cache_hits_tokens_total{model=\"" + model_label +
               "\",tier=\"l2_ram\"} " + std::to_string(counter.hits_l2) +
               "\nseppia_prefix_cache_hits_tokens_total{model=\"" + model_label +
               "\",tier=\"l3_disk\"} " + std::to_string(counter.hits_l3) + "\n";
    }
    append_header(out, "seppia_prefix_cache_queries_tokens_total",
                  "Total prompt tokens queried against prefix cache.", "counter", counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.queries; }));
    append_header(out, "seppia_tokens_prompt_total", "Total prompt tokens processed.", "counter",
                  counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.prompt; }));
    append_header(out, "seppia_tokens_generated_total", "Total completion tokens generated.",
                  "counter", counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.generated; }));
    append_header(out, "seppia_spec_draft_tokens_total", "Total speculative draft tokens proposed.",
                  "counter", counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.spec_draft; }));
    append_header(out, "seppia_spec_accepted_tokens_total",
                  "Total speculative draft tokens accepted.", "counter", counter_snapshots,
                  counter_u64([](const ModelCounterSnapshot& c) { return c.spec_accepted; }));
    append_header(out, "seppia_spec_accept_rate", "Latest speculative tokens accepted per round.",
                  "gauge", counter_snapshots,
                  [&](const ModelCounterSnapshot& c, std::string_view n) {
                      append_model_fixed(out, n, c.id, c.spec_accept_rate, 4);
                  });
}

}  // namespace

Histogram::Histogram(std::span<const double> bounds_in) noexcept : bounds_(bounds_in) {}

void Histogram::observe(double value_s) noexcept {
    if (!std::isfinite(value_s) || value_s < 0.0) return;
    std::size_t idx = bounds_.size();
    for (std::size_t i = 0; i < bounds_.size(); ++i) {
        if (value_s <= bounds_[i]) {
            idx = i;
            break;
        }
    }
    buckets_[idx].fetch_add(1, std::memory_order_relaxed);
    const double us =
        std::min(value_s * 1e6, static_cast<double>(std::numeric_limits<uint64_t>::max() / 2));
    const auto add_us = static_cast<uint64_t>(us);
    uint64_t cur = sum_us_.load(std::memory_order_relaxed);
    while (cur <= std::numeric_limits<uint64_t>::max() - add_us) {
        if (sum_us_.compare_exchange_weak(cur, cur + add_us, std::memory_order_relaxed,
                                          std::memory_order_relaxed)) {
            return;
        }
    }
    sum_us_.store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
}

uint64_t Histogram::bucket_at(std::size_t idx) const noexcept {
    if (idx > bounds_.size()) return 0;
    return buckets_[idx].load(std::memory_order_relaxed);
}

uint64_t Histogram::count() const noexcept {
    uint64_t total = 0;
    for (std::size_t i = 0; i <= bounds_.size(); ++i) {
        total += buckets_[i].load(std::memory_order_relaxed);
    }
    return total;
}

double Histogram::sum_s() const noexcept {
    return static_cast<double>(sum_us_.load(std::memory_order_relaxed)) * 1e-6;
}

double Histogram::quantile(double q) const noexcept {
    if (!std::isfinite(q) || bounds_.empty()) return 0.0;
    if (q <= 0.0) return 0.0;
    const double cq = std::clamp(q, 0.0, 1.0);
    std::array<uint64_t, k_max_buckets + 1> snap{};
    uint64_t total = 0;
    const std::size_t n = bounds_.size();
    for (std::size_t i = 0; i <= n; ++i) {
        snap[i] = buckets_[i].load(std::memory_order_relaxed);
        total += snap[i];
    }
    if (total == 0) return 0.0;
    const double rank = cq * static_cast<double>(total);
    uint64_t cum_prev = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const uint64_t cum = cum_prev + snap[i];
        if (static_cast<double>(cum) >= rank) {
            const double lo = (i == 0) ? 0.0 : bounds_[i - 1];
            const double hi = bounds_[i];
            const double frac =
                snap[i] > 0 ? (rank - static_cast<double>(cum_prev)) / static_cast<double>(snap[i])
                            : 0.0;
            return lo + (hi - lo) * std::clamp(frac, 0.0, 1.0);
        }
        cum_prev = cum;
    }
    return bounds_[n - 1];
}

Metrics::Metrics()
    : ttft_(k_ttft_bounds),
      tpot_(k_token_bounds),
      itl_(k_token_bounds),
      queue_wait_(k_queue_bounds),
      e2e_(k_e2e_bounds) {}

std::string Metrics::escape_label(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (const char c : raw) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r' || c == '\0') continue;
        else out.push_back(c);
    }
    return out;
}

void Metrics::atomic_fetch_max(std::atomic<int>& dst, int val) noexcept {
    int cur = dst.load(std::memory_order_relaxed);
    while (val > cur &&
           !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed,
                                      std::memory_order_relaxed)) {
    }
}

void Metrics::atomic_fetch_max_u64(std::atomic<uint64_t>& dst, uint64_t val) noexcept {
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (val > cur &&
           !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed,
                                      std::memory_order_relaxed)) {
    }
}

void Metrics::register_model(std::string_view model_id) {
    if (model_id.empty()) return;
    std::lock_guard lock(models_mu_);
    if (!model_counters_.contains(model_id)) {
        model_counters_.emplace(std::string(model_id), std::make_unique<ModelCounters>());
    }
}

Metrics::ModelCounters* Metrics::find_or_fallback(std::string_view model_id) const {
    std::lock_guard lock(models_mu_);
    const auto it = model_counters_.find(model_id);
    if (it != model_counters_.end()) return it->second.get();
    return &fallback_counters_;
}

void Metrics::set_runtime_limits(const RuntimeLimits& limits) noexcept {
    lim_max_queue_.store(limits.max_queue, std::memory_order_relaxed);
    lim_max_batch_.store(limits.max_batch, std::memory_order_relaxed);
    lim_max_connections_.store(limits.max_connections, std::memory_order_relaxed);
    lim_rpm_.store(limits.rpm_limit, std::memory_order_relaxed);
    lim_tpm_.store(limits.tpm_limit, std::memory_order_relaxed);
}

void Metrics::set_running(std::string_view model_id, int running) {
    atomic_fetch_max(find_or_fallback(model_id)->running_peak, running);
}

void Metrics::set_waiting(std::string_view model_id, int waiting) {
    atomic_fetch_max(find_or_fallback(model_id)->waiting_peak, waiting);
}

int Metrics::running_peak(std::string_view model_id) const {
    return find_or_fallback(model_id)->running_peak.load(std::memory_order_relaxed);
}

int Metrics::waiting_peak(std::string_view model_id) const {
    return find_or_fallback(model_id)->waiting_peak.load(std::memory_order_relaxed);
}

void Metrics::record_rejection(RejectReason reason) noexcept {
    const auto index = static_cast<std::size_t>(reason);
    if (index < rejections_.size()) {
        rejections_[index].fetch_add(1, std::memory_order_relaxed);
    }
}

void Metrics::record_request(std::string_view model_id, ApiProtocol protocol, FinishReason finish) {
    ModelCounters* counters = find_or_fallback(model_id);
    const std::size_t proto_index = protocol_index(protocol);
    const std::size_t finish_index =
        std::min<std::size_t>(static_cast<std::size_t>(finish), k_finish_count - 1);
    counters->requests[proto_index * k_finish_count + finish_index].fetch_add(
        1, std::memory_order_relaxed);
}

void Metrics::record_cancellation(std::string_view model_id, CancelReason reason) {
    const int source_index = cancel_source_index(reason);
    if (source_index < 0) return;
    find_or_fallback(model_id)
        ->cancellations[static_cast<std::size_t>(source_index)]
        .fetch_add(1, std::memory_order_relaxed);
}

void Metrics::record_tokens(std::string_view model_id, int prompt_tokens, int reused_tokens,
                            int generated_tokens, ReuseMode reuse,
                            tier::Location reuse_location) {
    ModelCounters* c = find_or_fallback(model_id);
    const int safe_prompt = std::max(0, prompt_tokens);
    const int safe_reused = std::clamp(reused_tokens, 0, safe_prompt);
    if (safe_prompt > 0) {
        c->prompt_tokens.fetch_add(static_cast<uint64_t>(safe_prompt), std::memory_order_relaxed);
        c->prefix_queries_tokens.fetch_add(static_cast<uint64_t>(safe_prompt),
                                           std::memory_order_relaxed);
    }
    if (safe_reused > 0) {
        const auto rt = static_cast<uint64_t>(safe_reused);
        if (reuse == ReuseMode::parked) {
            if (reuse_location == tier::Location::disk) {
                c->prefix_hits_l3.fetch_add(rt, std::memory_order_relaxed);
            } else {
                c->prefix_hits_l2.fetch_add(rt, std::memory_order_relaxed);
            }
        } else {
            c->prefix_hits_l1.fetch_add(rt, std::memory_order_relaxed);
        }
    }
    if (generated_tokens > 0) {
        c->generated_tokens.fetch_add(static_cast<uint64_t>(generated_tokens),
                                      std::memory_order_relaxed);
    }
}

void Metrics::record_spec(std::string_view model_id, int draft_tokens, int accepted_tokens,
                          double accept_rate) {
    ModelCounters* c = find_or_fallback(model_id);
    if (draft_tokens > 0) {
        c->spec_draft_tokens.fetch_add(static_cast<uint64_t>(draft_tokens),
                                       std::memory_order_relaxed);
    }
    if (accepted_tokens > 0) {
        c->spec_accepted_tokens.fetch_add(static_cast<uint64_t>(accepted_tokens),
                                          std::memory_order_relaxed);
    }
    if (std::isfinite(accept_rate) && accept_rate >= 0.0) {
        c->spec_accept_rate_milli.store(static_cast<uint64_t>(accept_rate * 1000.0),
                                        std::memory_order_relaxed);
    }
}

void Metrics::record_preemptions(std::string_view model_id, uint64_t delta) {
    if (delta > 0) {
        find_or_fallback(model_id)->preemptions.fetch_add(delta, std::memory_order_relaxed);
    }
}

std::string Metrics::format_prometheus(const ModelRouter* router,
                                       std::span<const int> gpu_devices) const {
    std::string out;
    out.reserve(8192);

    const std::vector<ModelSnapshot> snaps = router ? router->list() : std::vector<ModelSnapshot>{};
    for (const ModelSnapshot& s : snaps) {
        ModelCounters* c = find_or_fallback(s.id);
        atomic_fetch_max(c->running_peak, s.queue.running);
        atomic_fetch_max(c->waiting_peak, s.queue.waiting);
        if (s.live.has_value()) atomic_fetch_max_u64(c->preemptions, s.live->preemptions);
    }

    auto snap_int = [&](auto getter) {
        return [&out, getter](const ModelSnapshot& s, std::string_view n) {
            append_model_int(out, n, s.id, getter(s));
        };
    };
    auto snap_fixed = [&](auto getter) {
        return [&out, getter](const ModelSnapshot& s, std::string_view n) {
            append_model_fixed(out, n, s.id, getter(s), 3);
        };
    };
    append_header(out, "seppia_requests_running", "Number of currently running requests per model.",
                  "gauge", snaps, snap_int([](const ModelSnapshot& s) { return s.queue.running; }));
    append_header(out, "seppia_requests_waiting", "Number of waiting requests per model.", "gauge",
                  snaps, snap_int([](const ModelSnapshot& s) { return s.queue.waiting; }));
    append_header(out, "seppia_requests_parked",
                  "Current number of running requests temporarily preempted (KV-parked) and "
                  "awaiting KV re-promotion.",
                  "gauge", snaps, snap_int([](const ModelSnapshot& s) {
                      return s.live ? std::max(0, s.live->parked_requests) : 0;
                  }));
    append_header(out, "seppia_requests_running_peak", "Peak concurrent running requests per model.",
                  "gauge", snaps, snap_int([this](const ModelSnapshot& s) {
                      return find_or_fallback(s.id)->running_peak.load(std::memory_order_relaxed);
                  }));
    append_header(out, "seppia_requests_waiting_peak", "Peak queued waiting requests per model.",
                  "gauge", snaps, snap_int([this](const ModelSnapshot& s) {
                      return find_or_fallback(s.id)->waiting_peak.load(std::memory_order_relaxed);
                  }));
    append_header(out, "seppia_batch_size_current", "Current decode batch size per model.", "gauge",
                  snaps, snap_int([](const ModelSnapshot& s) {
                      return s.live ? s.live->batch_size_current : s.queue.running;
                  }));
    append_header(out, "seppia_batch_size_max", "Configured maximum decode batch size per model.",
                  "gauge", snaps, snap_int([](const ModelSnapshot& s) {
                      return s.live ? std::max(1, s.live->batch_size_max) : 1;
                  }));
    append_header(out, "seppia_live_prefill_tok_s",
                  "Live rolling-window prefill throughput in tokens per second.", "gauge", snaps,
                  snap_fixed([](const ModelSnapshot& s) {
                      return s.live ? s.live->live_prefill_tok_s : 0.0;
                  }));
    append_header(out, "seppia_live_decode_tok_s",
                  "Live rolling-window decode throughput in tokens per second.", "gauge", snaps,
                  snap_fixed([](const ModelSnapshot& s) {
                      return s.live ? s.live->live_decode_tok_s : 0.0;
                  }));
    append_header(out, "seppia_moe_cache_slots_live",
                  "Currently mapped MoE VRAM cache slots per model.", "gauge", snaps,
                  snap_int([](const ModelSnapshot& s) {
                      return s.live ? s.live->moe_cache_live_slots : 0;
                  }));
    append_header(out, "seppia_moe_cache_slots_max", "Maximum MoE VRAM cache slots per model.",
                  "gauge", snaps, snap_int([](const ModelSnapshot& s) {
                      return s.live ? s.live->moe_cache_max_slots : 0;
                  }));
    append_header(out, "seppia_kv_mapped_pages", "Currently VMM-mapped KV cache pages per model.",
                  "gauge", snaps, snap_int([](const ModelSnapshot& s) {
                      return s.live ? s.live->kv_mapped_pages : 0;
                  }));
    append_header(out, "seppia_kv_reserved_pages",
                  "Reserved virtual address KV cache pages per model.", "gauge", snaps,
                  snap_int([](const ModelSnapshot& s) {
                      return s.live ? s.live->kv_reserved_pages : 0;
                  }));

    format_kv_metrics(out, snaps);

    append_header(out, "seppia_model_loaded", "Model lifecycle state indicator (1 for active state).",
                  "gauge");
    for (const ModelSnapshot& s : snaps) {
        out += "seppia_model_loaded{model=\"" + escape_label(s.id) + "\",state=\"" +
               std::string(name_of(s.phase)) + "\"} 1\n";
    }

    append_header(out, "seppia_server_draining", "1 when server is draining new requests.", "gauge");
    out += "seppia_server_draining ";
    out += draining_.load(std::memory_order_acquire) ? "1\n" : "0\n";

    append_header(out, "seppia_runtime_limit", "Active runtime control limit values.", "gauge");
    out += "seppia_runtime_limit{name=\"max_queue\"} " +
           std::to_string(lim_max_queue_.load(std::memory_order_relaxed)) +
           "\nseppia_runtime_limit{name=\"max_batch\"} " +
           std::to_string(lim_max_batch_.load(std::memory_order_relaxed)) +
           "\nseppia_runtime_limit{name=\"max_connections\"} " +
           std::to_string(lim_max_connections_.load(std::memory_order_relaxed)) +
           "\nseppia_runtime_limit{name=\"rpm_limit\"} " +
           std::to_string(lim_rpm_.load(std::memory_order_relaxed)) +
           "\nseppia_runtime_limit{name=\"tpm_limit\"} " +
           std::to_string(lim_tpm_.load(std::memory_order_relaxed)) + "\n";

    append_header(out, "seppia_requests_rejected_total",
                  "Total rejected HTTP requests by code and reason.", "counter");
    for (std::size_t i = 0; i < rejections_.size(); ++i) {
        out += "seppia_requests_rejected_total{code=\"";
        out += k_reject_meta[i].code;
        out += "\",reason=\"";
        out += k_reject_meta[i].reason;
        out += "\"} ";
        out += std::to_string(rejections_[i].load(std::memory_order_relaxed));
        out += '\n';
    }

    std::vector<ModelCounterSnapshot> counter_snapshots;
    {
        std::lock_guard lock(models_mu_);
        counter_snapshots.reserve(model_counters_.size());
        for (const auto& [id, ptr] : model_counters_) {
            ModelCounterSnapshot snapshot;
            snapshot.id = id;
            snapshot.hits_l1 = ptr->prefix_hits_l1.load(std::memory_order_relaxed);
            snapshot.hits_l2 = ptr->prefix_hits_l2.load(std::memory_order_relaxed);
            snapshot.hits_l3 = ptr->prefix_hits_l3.load(std::memory_order_relaxed);
            snapshot.queries = ptr->prefix_queries_tokens.load(std::memory_order_relaxed);
            snapshot.prompt = ptr->prompt_tokens.load(std::memory_order_relaxed);
            snapshot.generated = ptr->generated_tokens.load(std::memory_order_relaxed);
            snapshot.spec_draft = ptr->spec_draft_tokens.load(std::memory_order_relaxed);
            snapshot.spec_accepted = ptr->spec_accepted_tokens.load(std::memory_order_relaxed);
            snapshot.spec_accept_rate =
                static_cast<double>(ptr->spec_accept_rate_milli.load(std::memory_order_relaxed)) /
                1000.0;
            snapshot.preemptions = ptr->preemptions.load(std::memory_order_relaxed);
            for (std::size_t i = 0; i < snapshot.requests.size(); ++i) {
                snapshot.requests[i] = ptr->requests[i].load(std::memory_order_relaxed);
            }
            for (std::size_t i = 0; i < snapshot.cancels.size(); ++i) {
                snapshot.cancels[i] = ptr->cancellations[i].load(std::memory_order_relaxed);
            }
            counter_snapshots.push_back(std::move(snapshot));
        }
    }
    std::sort(counter_snapshots.begin(), counter_snapshots.end(),
              [](const ModelCounterSnapshot& a, const ModelCounterSnapshot& b) {
                  return a.id < b.id;
              });
    format_model_counter_snaps(out, counter_snapshots);

    std::vector<int> devices(gpu_devices.begin(), gpu_devices.end());
    if (devices.empty()) {
        for (const ModelSnapshot& s : snaps) {
            for (int d : s.device_indices) {
                if (std::find(devices.begin(), devices.end(), d) == devices.end()) {
                    devices.push_back(d);
                }
            }
        }
    }
    std::sort(devices.begin(), devices.end());
    devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
    format_gpu_section(out, devices);
    format_perf_notes(out, snaps);

    format_histogram(out, "seppia_ttft_seconds", "Time to first token in seconds.", ttft_);
    format_histogram(out, "seppia_tpot_seconds", "Time per output token in seconds.", tpot_);
    format_histogram(out, "seppia_itl_seconds", "Inter-token latency in seconds.", itl_);
    format_histogram(out, "seppia_request_queue_time_seconds",
                     "Request queue wait time in seconds.", queue_wait_);
    format_histogram(out, "seppia_e2e_request_latency_seconds",
                     "End-to-end request latency in seconds.", e2e_);
    return out;
}

}  // namespace seppia::serve
