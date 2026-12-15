#include "serve/stats_history.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

namespace seppia::serve {
namespace {

template <class T>
Json number_or_null(const Json& source, const char* key) {
    const auto it = source.find(key);
    if (it == source.end() || !it->is_number()) return Json();
    return Json(it->get<T>());
}

Json compact_sample(const Json& stats) {
    const Json empty = Json::object();
    const Json& gpu = stats.contains("gpu") && stats["gpu"].is_object() ? stats["gpu"] : empty;
    const Json& system = stats.contains("system") && stats["system"].is_object() ? stats["system"] : empty;
    const Json& kv = stats.contains("kv") && stats["kv"].is_object() ? stats["kv"] : empty;
    const Json& last = stats.contains("last_request") && stats["last_request"].is_object()
                           ? stats["last_request"]
                           : empty;
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    Json out = Json{
        {"t", static_cast<int64_t>(now)},
        {"vram_used_bytes", number_or_null<uint64_t>(gpu, "vram_used_bytes")},
        {"vram_total_bytes", number_or_null<uint64_t>(gpu, "vram_total_bytes")},
        {"util_pct", number_or_null<int>(gpu, "util_pct")},
        {"power_w", number_or_null<double>(gpu, "power_w")},
        {"temp_c", number_or_null<int>(gpu, "temp_c")},
        {"cpu_pct", number_or_null<double>(system, "cpu_pct")},
        {"ram_used_bytes", number_or_null<uint64_t>(system, "ram_used_bytes")},
        {"ram_total_bytes", number_or_null<uint64_t>(system, "ram_total_bytes")},
        {"decode_tok_s", number_or_null<double>(last, "decode_tok_s")},
        {"prefill_tok_s", number_or_null<double>(last, "prefill_tok_s")},
        {"kv_used_tokens", number_or_null<int>(kv, "used_tokens")},
        {"kv_max_tokens", number_or_null<int>(kv, "max_tokens")},
    };
    if (!last.empty()) {
        out["last_request"] = Json{
            {"prompt_tokens", number_or_null<int>(last, "prompt_tokens")},
            {"generated_tokens", number_or_null<int>(last, "generated_tokens")},
            {"ttft_s", number_or_null<double>(last, "ttft_s")},
            {"spec_tokens_per_round", number_or_null<double>(last, "spec_tokens_per_round")},
            {"finish", last.contains("finish") ? last["finish"] : Json()},
        };
    }
    return out;
}

}  // namespace

struct StatsHistory::Impl {
    Impl(SampleFn fn, std::size_t cap, double interval)
        : sample_fn(std::move(fn)),
          capacity(cap),
          interval_ms(std::chrono::milliseconds(static_cast<int64_t>(interval * 1000.0))) {}

    void capture() {
        Json compact = compact_sample(sample_fn());
        std::lock_guard lock(mu);
        if (samples.size() >= capacity) samples.pop_front();
        samples.push_back(std::move(compact));
    }

    void run() {
        try {
            capture();
            std::unique_lock lock(mu);
            while (!stopped) {
                cv.wait_for(lock, interval_ms, [this] { return stopped; });
                if (stopped) break;
                lock.unlock();
                capture();
                lock.lock();
            }
        } catch (...) {
            std::lock_guard lock(mu);
            error = std::current_exception();
        }
    }

    SampleFn sample_fn;
    std::size_t capacity = 0;
    std::chrono::milliseconds interval_ms{1000};
    std::deque<Json> samples;
    std::mutex mu;
    std::condition_variable cv;
    std::exception_ptr error;
    bool stopped = false;
    bool started = false;
    std::thread worker;
};

StatsHistory::StatsHistory(SampleFn sample, std::size_t capacity, double interval_s)
    : impl_(std::make_unique<Impl>(std::move(sample), capacity, interval_s)) {}

StatsHistory::~StatsHistory() { stop(); }

void StatsHistory::start() {
    if (impl_->capacity == 0 || !impl_->sample_fn || impl_->started) return;
    impl_->started = true;
    impl_->worker = std::thread([this] { impl_->run(); });
}

void StatsHistory::stop() {
    {
        std::lock_guard lock(impl_->mu);
        impl_->stopped = true;
    }
    impl_->cv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
}

Json StatsHistory::snapshot_json() const {
    std::lock_guard lock(impl_->mu);
    Json samples = Json::array();
    for (const Json& sample : impl_->samples) samples.push_back(sample);
    Json out = Json{
        {"capacity", impl_->capacity},
        {"interval_s", static_cast<double>(impl_->interval_ms.count()) / 1000.0},
        {"count", samples.size()},
        {"samples", std::move(samples)},
    };
    if (impl_->error) {
        try {
            std::rethrow_exception(impl_->error);
        } catch (const std::exception& e) {
            out["error"] = std::string(e.what());
        } catch (...) {
            out["error"] = std::string("unknown sampler error");
        }
    }
    return out;
}

}  // namespace seppia::serve
