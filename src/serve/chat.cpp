#include "serve/chat.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/url.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr std::size_t k_max_sse_tokens_per_pump = 16;
constexpr std::size_t k_max_swap_queue = 256;
constexpr std::size_t k_max_media_queue = 64;

double elapsed_s(Clock::duration d) noexcept { return std::chrono::duration<double>(d).count(); }

bool is_abort_cancel(CancelReason reason) noexcept {
    return reason != CancelReason::none && reason != CancelReason::stop_sequence;
}

std::string encode_base64(std::span<const uint8_t> data) {
    static constexpr char k_tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 3 <= data.size()) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(k_tbl[(v >> 18) & 0x3Fu]);
        out.push_back(k_tbl[(v >> 12) & 0x3Fu]);
        out.push_back(k_tbl[(v >> 6) & 0x3Fu]);
        out.push_back(k_tbl[v & 0x3Fu]);
        i += 3;
    }
    const std::size_t rem = data.size() - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(k_tbl[(v >> 18) & 0x3Fu]);
        out.push_back(k_tbl[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v =
            (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(k_tbl[(v >> 18) & 0x3Fu]);
        out.push_back(k_tbl[(v >> 12) & 0x3Fu]);
        out.push_back(k_tbl[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

template <class JsonT, class Callback>
bool visit_remote_https_image_urls(JsonT& node, Callback&& fn, int depth = 0) {
    if (depth > 32) return true;
    if (node.is_array()) {
        for (auto& elem : node) {
            if (!visit_remote_https_image_urls(elem, fn, depth + 1)) return false;
        }
        return true;
    }
    if (!node.is_object()) return true;

    if (const auto type_it = node.find("type"); type_it != node.end() && type_it->is_string()) {
        const std::string& type = type_it->template get_ref<const std::string&>();
        if (type == "image_url" || type == "input_image") {
            if (const auto iu = node.find("image_url"); iu != node.end()) {
                if (iu->is_string()) {
                    if (parse::starts_with_icase(iu->template get_ref<const std::string&>(),
                                                 "https://")) {
                        return fn(*iu);
                    }
                } else if (iu->is_object()) {
                    if (const auto u = iu->find("url");
                        u != iu->end() && u->is_string() &&
                        parse::starts_with_icase(u->template get_ref<const std::string&>(),
                                                 "https://")) {
                        return fn(*u);
                    }
                }
            }
            return true;
        }
        if (type == "image") {
            if (const auto src = node.find("source"); src != node.end() && src->is_object()) {
                const auto st = src->find("type");
                const auto u = src->find("url");
                if (st != src->end() && st->is_string() &&
                    st->template get_ref<const std::string&>() == "url" &&
                    u != src->end() && u->is_string() &&
                    parse::starts_with_icase(u->template get_ref<const std::string&>(),
                                             "https://")) {
                    return fn(*u);
                }
            }
            return true;
        }
        if (type == "tool_use" || type == "function_call") return true;
    }

    for (auto it = node.begin(); it != node.end(); ++it) {
        auto& val = it.value();
        if (val.is_object() || val.is_array()) {
            if (!visit_remote_https_image_urls(val, fn, depth + 1)) return false;
        }
    }
    return true;
}

void collect_remote_https_urls(Json& node, std::vector<Json*>& out, std::size_t limit) {
    visit_remote_https_image_urls(node, [&](Json& slot) {
        if (out.size() < limit) out.push_back(&slot);
        return out.size() < limit;
    });
}

bool has_remote_https_image_url(const Json& body) {
    bool found = false;
    auto check = [&](const Json&) {
        found = true;
        return false;
    };
    if (const auto it = body.find("messages"); it != body.end()) {
        visit_remote_https_image_urls(*it, check);
    }
    if (!found) {
        if (const auto it = body.find("input"); it != body.end()) {
            visit_remote_https_image_urls(*it, check);
        }
    }
    return found;
}

bool prefetch_remote_images_pre_lease(Json& body, const ImageOptions& opts, CancelToken cancel,
                                      std::string& err_out) {
    const std::size_t max_imgs =
        static_cast<std::size_t>(std::max(1, opts.max_images));
    std::vector<Json*> targets;
    if (const auto it = body.find("messages"); it != body.end()) {
        collect_remote_https_urls(*it, targets, max_imgs + 1);
    }
    if (const auto it = body.find("input"); it != body.end()) {
        collect_remote_https_urls(*it, targets, max_imgs + 1);
    }
    if (targets.empty()) return true;
    if (targets.size() > max_imgs) return true;

    const auto deadline =
        Clock::now() + std::chrono::milliseconds(std::max(1, opts.fetch_total_timeout_ms));
    for (Json* slot : targets) {
        if (cancel.is_requested()) return false;
        const auto now = Clock::now();
        if (now >= deadline) {
            err_out = "image URL fetch deadline exceeded";
            return false;
        }
        const auto rem_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        url::FetchOptions fopts{};
        fopts.timeout_ms =
            static_cast<int>(std::clamp<int64_t>(rem_ms, 1, std::numeric_limits<int>::max()));
        fopts.cancel = cancel;
        try {
            url::FetchResult fetched = url::fetch(slot->get_ref<const std::string&>(), fopts);
            if (cancel.is_requested()) return false;
            *slot = "data:application/octet-stream;base64," + encode_base64(fetched.body);
        } catch (const std::exception& e) {
            if (cancel.is_requested()) return false;
            if (!log::is_zdr()) {
                log::warn(std::string("serve: pre-lease image URL fetch rejected: ") + e.what());
            }
            err_out = "failed to fetch image URL";
            return false;
        }
    }
    return true;
}

}  // namespace

ImageOptions effective_image_options(const ImageOptions& base, const Engine& engine) {
    ImageOptions opts = base;
    opts.enabled = opts.enabled && engine.has_vision();
    if (!opts.enabled) return opts;
    const image::GridSpec grid = engine.vision_grid();
    opts.limits.grid = grid;
    opts.limits.tile_px = grid.tile_px;
    if (!engine.supports_sliced_vision()) {
        const int chunk_cap = engine.live_stats().prefill_chunk_tokens;
        if (chunk_cap > 0) {
            opts.limits.max_tokens = std::min(opts.limits.max_tokens, chunk_cap);
        }
    }
    return opts;
}

namespace {

void feed_job_batch(JobBatch& batch, std::size_t& tok_idx, std::size_t& lp_idx,
                    std::size_t max_tokens, Job& job, text::StreamParser& parser, Metrics& metrics,
                    std::optional<Clock::time_point>& first_token_at,
                    std::optional<Clock::time_point>& last_token_at,
                    std::vector<TokenLogprob>& lp_rows, std::vector<text::Delta>& deltas,
                    std::optional<std::string>& failure, int& failure_status, bool& batch_ended) {
    deltas.clear();
    if (batch.failure.has_value()) {
        failure = std::move(batch.failure);
        failure_status = batch.failure_status;
    }
    const bool aborted = failure.has_value() || is_abort_cancel(job.cancel_reason());
    if (aborted) {
        if (batch.end) batch_ended = true;
        batch = JobBatch{};
        tok_idx = 0;
        lp_idx = 0;
        return;
    }

    std::size_t fed = 0;
    while (tok_idx < batch.tokens.size() && fed < max_tokens) {
        const int32_t tok = batch.tokens[tok_idx++];
        ++fed;
        const bool have_lp =
            lp_idx < batch.logprobs.size() && batch.logprobs[lp_idx].token_id == tok;
        if (parser.finished()) {
            if (have_lp) ++lp_idx;
            continue;
        }
        const auto now = Clock::now();
        if (!first_token_at.has_value()) {
            first_token_at = now;
            metrics.observe_ttft(elapsed_s(now - job.submitted_at));
        } else if (last_token_at.has_value()) {
            metrics.observe_itl(elapsed_s(now - *last_token_at));
        }
        last_token_at = now;
        const int before = parser.num_tokens();
        parser.feed(tok, deltas);
        if (have_lp && parser.num_tokens() > before) {
            lp_rows.push_back(std::move(batch.logprobs[lp_idx]));
        }
        if (have_lp) ++lp_idx;
        if (parser.finished()) job.cancel(CancelReason::stop_sequence);
    }

    if (tok_idx >= batch.tokens.size()) {
        const bool end = batch.end;
        batch = JobBatch{};
        tok_idx = 0;
        lp_idx = 0;
        if (end) batch_ended = true;
        const bool abort_now = failure.has_value() || is_abort_cancel(job.cancel_reason());
        if (!abort_now && (parser.finished() || end)) {
            parser.finish(deltas);
        }
    }
}

std::string_view protocol_name(ApiProtocol p) noexcept {
    switch (p) {
        case ApiProtocol::chat_completions: return "chat_completions";
        case ApiProtocol::legacy_completions: return "completions";
        case ApiProtocol::anthropic_messages: return "anthropic_messages";
        case ApiProtocol::openai_responses: return "openai_responses";
    }
    return "chat_completions";
}

struct StringSseSink final : SseSink {
    std::string* target = nullptr;
    void write(std::string_view payload) override {
        if (target) target->append(payload.data(), payload.size());
    }
};

struct SinkGuard {
    StringSseSink& sink;
    ~SinkGuard() noexcept { sink.target = nullptr; }
};

void send_protocol_error(const AsyncResponseHandle& handle, ApiProtocol protocol, int status,
                         std::string_view message,
                         std::vector<std::pair<std::string, std::string>> headers,
                         const std::optional<std::string>& param = std::nullopt,
                         bool close_conn = false) {
    HttpResponse res = make_json_response(
        status, protocol_error_body(protocol, status, message, param), std::move(headers));
    res.close_connection = close_conn;
    handle.send(std::move(res));
}

std::optional<std::string> extract_model_field(const Json& body, std::string& err) {
    const Json* m = find_non_null(body, "model");
    if (m == nullptr) return std::nullopt;
    if (!m->is_string()) {
        err = "'model' must be a string";
        return std::nullopt;
    }
    return m->get<std::string>();
}

void log_completion(const Job& job, int output_tokens, const std::optional<std::string>& finish,
                    const std::optional<Clock::time_point>& first_token_at, bool zdr) {
    if (zdr) return;
    const Clock::time_point now = Clock::now();
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const double ttft_s =
        first_token_at.has_value() ? elapsed_s(*first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (first_token_at.has_value() && output_tokens > 1)
            ? static_cast<double>(output_tokens - 1) /
                  std::max(elapsed_s(now - *first_token_at), 1e-9)
            : 0.0;
    const std::string fin = finish.value_or("none");
    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), output_tokens, fin.c_str(), queued_s,
                  ttft_s, tok_s);
    log::emit("chat", fields);
}

struct RouterErrMap {
    int status;
    RejectReason reason;
};

RouterErrMap map_router_err(RouterError err) noexcept {
    switch (err) {
        case RouterError::none: return {200, RejectReason::internal_error};
        case RouterError::unknown_model: return {404, RejectReason::unknown_model};
        case RouterError::server_draining: return {503, RejectReason::draining};
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::busy: return {503, RejectReason::server_busy};
        case RouterError::unsupported: return {400, RejectReason::bad_request};
        case RouterError::load_failed: return {500, RejectReason::internal_error};
    }
    return {500, RejectReason::internal_error};
}

bool resolve_target_model(const ModelRouter& router, const Json& body, bool allow_fallback_single,
                          std::string& target_out, int& status_out, RejectReason& reason_out,
                          std::string& err_out) {
    std::string model_err;
    const std::optional<std::string> requested = extract_model_field(body, model_err);
    if (!model_err.empty()) {
        status_out = 400;
        reason_out = RejectReason::bad_request;
        err_out = std::move(model_err);
        return false;
    }
    if (requested.has_value() && !requested->empty()) {
        target_out = *requested;
    } else if (router.catalog_size() == 1) {
        target_out = router.default_model_id();
    } else {
        status_out = 400;
        reason_out = RejectReason::bad_request;
        err_out = "'model' is required when serving multiple models";
        return false;
    }
    if (!router.serves(target_out)) {
        if (allow_fallback_single && router.has_single_name()) {
            target_out = router.default_model_id();
        } else {
            status_out = 404;
            reason_out = RejectReason::unknown_model;
            err_out = "model not found: " + target_out;
            return false;
        }
    }
    return true;
}

void trigger_cancel_reason(const std::shared_ptr<std::atomic<uint8_t>>& cancel_reason,
                           CancelReason reason) noexcept {
    if (!cancel_reason || reason == CancelReason::none) return;
    uint8_t expected = 0;
    cancel_reason->compare_exchange_strong(expected, static_cast<uint8_t>(reason),
                                           std::memory_order_acq_rel, std::memory_order_acquire);
}

std::shared_ptr<std::atomic<uint8_t>> attach_disconnect_cancel(
    AsyncResponseHandle& handle, std::function<void()> on_disconnect_extra = {}) {
    auto cancel_reason = std::make_shared<std::atomic<uint8_t>>(0);
    handle.set_disconnect_callback([cancel_reason, extra = std::move(on_disconnect_extra)]() mutable {
        trigger_cancel_reason(cancel_reason, CancelReason::client_disconnect);
        if (extra) {
            try {
                extra();
            } catch (...) {
            }
        }
    });
    return cancel_reason;
}

}  // namespace

bool resolve_multi_model_images_enabled(std::span<const ModelSpec> specs, bool initial_has_vision,
                                        bool explicit_vision_off, bool use_preset) noexcept {
    if (explicit_vision_off) return false;
    if (use_preset || initial_has_vision) return true;
    for (const ModelSpec& sp : specs) {
        const auto& opt = sp.engine_options;
        if (opt.overrides.vision_mode == gpu::VisionMode::off) continue;
        const bool has_vision_path = opt.vision_path.has_value() && !opt.vision_path->empty();
        if (specs.size() > 1 || has_vision_path || opt.overrides.vision_mode.has_value()) {
            return true;
        }
    }
    return false;
}

struct ChatDispatcher::ActiveGuard {
    ChatDispatcher* svc = nullptr;
    explicit ActiveGuard(ChatDispatcher* s) noexcept : svc(s) {
        if (svc) svc->active_requests_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ActiveGuard() noexcept {
        if (!svc) return;
        const int rem = svc->active_requests_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (rem <= 0) {
            {
                std::lock_guard lk(svc->drain_mu_);
                svc->drain_cv_.notify_all();
            }
            if (svc->on_idle_) {
                try {
                    svc->on_idle_();
                } catch (...) {
                }
            }
        }
    }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;
};

struct ChatDispatcher::JobKeepalive {
    ModelPin lease;
    std::shared_ptr<ActiveGuard> active_guard;
    ChatDispatcher* svc = nullptr;
    std::string job_id;

    JobKeepalive(ModelPin lease_in, std::shared_ptr<ActiveGuard> guard_in,
                 ChatDispatcher* svc_in, std::string job_id_in, ApiProtocol protocol)
        : lease(std::move(lease_in)),
          active_guard(std::move(guard_in)),
          svc(svc_in),
          job_id(std::move(job_id_in)) {
        if (svc && !job_id.empty()) svc->register_job_protocol(job_id, protocol);
    }

    JobKeepalive(const JobKeepalive&) = delete;
    JobKeepalive& operator=(const JobKeepalive&) = delete;

    ~JobKeepalive() noexcept {
        if (svc && !job_id.empty()) svc->unregister_job_protocol(job_id);
    }
};

struct ChatDispatcher::PendingSwapEntry {
    uint64_t task_id = 0;
    std::string request_id;
    std::string trace_id;
    std::string model_id;
    std::string protocol;
    Clock::time_point submitted_at = Clock::now();
    std::shared_ptr<std::atomic<uint8_t>> cancel_reason;
    std::function<void()> cancel_queued;
};

struct ChatDispatcher::WorkPool {
    struct Task {
        uint64_t id = 0;
        std::function<void()> fn;
    };

    WorkPool(int num_threads, std::string_view label_in,
             std::size_t max_pending_in = std::numeric_limits<std::size_t>::max())
        : label(label_in), max_pending(std::max<std::size_t>(1, max_pending_in)) {
        const int n = std::max(1, num_threads);
        threads.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { worker(); });
    }
    ~WorkPool() noexcept { stop(); }

    uint64_t alloc_id() noexcept {
        return next_id.fetch_add(1, std::memory_order_relaxed);
    }

    bool submit(uint64_t id, std::function<void()> fn) {
        {
            std::lock_guard lk(mu);
            if (stopping || tasks.size() >= max_pending) return false;
            tasks.push_back(Task{id, std::move(fn)});
        }
        cv.notify_one();
        return true;
    }

    bool submit(std::function<void()> fn) { return submit(0, std::move(fn)); }

    bool cancel_queued(uint64_t id) noexcept {
        std::function<void()> dropped;
        {
            std::lock_guard lk(mu);
            for (auto it = tasks.begin(); it != tasks.end(); ++it) {
                if (it->id == id) {
                    dropped = std::move(it->fn);
                    tasks.erase(it);
                    break;
                }
            }
        }
        const bool removed = static_cast<bool>(dropped);
        dropped = nullptr;
        return removed;
    }

    void stop() noexcept {
        std::lock_guard stop_lk(stop_mu);
        std::deque<Task> dropped;
        {
            std::lock_guard lk(mu);
            if (stopping) return;
            stopping = true;
            dropped.swap(tasks);
        }
        dropped.clear();
        cv.notify_all();
        for (std::thread& t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
    }

    void worker() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return stopping || !tasks.empty(); });
                if (stopping) return;
                fn = std::move(tasks.front().fn);
                tasks.pop_front();
            }
            try {
                if (fn) fn();
            } catch (const std::exception& e) {
                if (!log::is_zdr()) log::error(label + " worker error: " + e.what());
            } catch (...) {
                if (!log::is_zdr()) log::error(label + " worker error: unknown exception");
            }
        }
    }

    const std::string label;
    const std::size_t max_pending;
    std::atomic<uint64_t> next_id{1};
    std::mutex stop_mu;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Task> tasks;
    bool stopping = false;
    std::vector<std::thread> threads;
};

ChatDispatcher::ChatDispatcher(ModelRouter& router, Metrics& metrics, ServerOptions options,
                         StatsHistory* stats_history, RateLimiter* rate_limiter,
                         std::function<void()> on_idle)
        : router_(router), metrics_(metrics), stats_history_(stats_history),
          rate_limiter_(rate_limiter), on_idle_(std::move(on_idle)),
          default_model_id_(options.model_id.empty() ? router.default_model_id()
                                                     : std::move(options.model_id)),
          max_model_len_override_(options.max_model_len),
          sampling_defaults_(std::move(options.sampling)), image_options_(options.images),
          structured_outputs_(options.structured_outputs),
          default_effort_(normalize_default_effort(options.default_effort)),
          thinking_max_tokens_(options.thinking_max_tokens),
          thinking_answer_reserve_tokens_(options.thinking_answer_reserve_tokens),
          thinking_loop_ngram_tokens_(options.thinking_loop_ngram_tokens),
          thinking_close_note_(std::move(options.thinking_close_note)),
          thinking_loop_note_(std::move(options.thinking_loop_note)), zdr_(options.zdr),
          cache_isolation_(options.cache_isolation),
          image_cache_(ImageCacheConfig{.enabled = !options.zdr}),
          swap_pool_(std::make_unique<WorkPool>(
              4, "swap",
              std::max<std::size_t>(k_max_swap_queue,
                                    static_cast<std::size_t>(std::max(1, options.max_queue)) * 4))),
          sync_drain_pool_(std::make_unique<WorkPool>(2, "sync drain")),
          media_pool_(std::make_unique<WorkPool>(4, "media fetch", k_max_media_queue)) {
    if (thinking_max_tokens_ < 0) {
        throw std::invalid_argument("thinking_max_tokens must be >= 0");
    }
    if (thinking_answer_reserve_tokens_ < 0) {
        throw std::invalid_argument("thinking_answer_reserve_tokens must be >= 0");
    }
    if (thinking_loop_ngram_tokens_ != 0 &&
        (thinking_loop_ngram_tokens_ < text::k_min_thinking_loop_ngram_tokens ||
         thinking_loop_ngram_tokens_ > text::k_max_thinking_loop_ngram_tokens)) {
        throw std::invalid_argument("thinking_loop_ngram_tokens must be 0 or in [8, 128]");
    }
    for (const ModelSnapshot& snap : router_.list()) metrics_.register_model(snap.id);
}

ChatDispatcher::~ChatDispatcher() { close(); }

void ChatDispatcher::close() noexcept {
    image_cache_.set_enabled(false);
    {
        std::vector<std::shared_ptr<PendingSwapEntry>> entries;
        {
            std::lock_guard lk(pending_mu_);
            entries = pending_swaps_;
        }
        for (const auto& e : entries) {
            if (e) trigger_cancel_reason(e->cancel_reason, CancelReason::shutdown);
        }
    }
    if (media_pool_) media_pool_->stop();
    if (swap_pool_) swap_pool_->stop();
    if (sync_drain_pool_) sync_drain_pool_->stop();
    std::vector<std::shared_ptr<PendingSwapEntry>> dropped_entries;
    std::vector<std::function<void()>> dropped_cancels;
    {
        std::lock_guard lk(pending_mu_);
        dropped_entries.swap(pending_swaps_);
        dropped_cancels.reserve(dropped_entries.size());
        for (const auto& e : dropped_entries) {
            if (e) dropped_cancels.push_back(std::move(e->cancel_queued));
        }
    }
    dropped_cancels.clear();
    dropped_entries.clear();
}

void ChatDispatcher::wait_drained(double timeout_s) noexcept {
    if (timeout_s <= 0.0 || !std::isfinite(timeout_s)) return;
    std::unique_lock lk(drain_mu_);
    const auto deadline = Clock::now() + clamp_timeout_duration(timeout_s);
    drain_cv_.wait_until(lk, deadline, [&] {
        return active_requests_.load(std::memory_order_acquire) <= 0;
    });
}

int ChatDispatcher::max_model_len() const noexcept {
    const auto snap = router_.find(default_model_id_);
    if (snap.has_value() && snap->max_model_len > 0) return snap->max_model_len;
    return max_model_len_override_;
}

void ChatDispatcher::register_job_protocol(const std::string& job_id, ApiProtocol protocol) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_[job_id] = std::string(protocol_name(protocol));
}

void ChatDispatcher::unregister_job_protocol(const std::string& job_id) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_.erase(job_id);
}

void ChatDispatcher::register_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry) {
    if (!entry) return;
    std::lock_guard lk(pending_mu_);
    pending_swaps_.push_back(entry);
}

void ChatDispatcher::unregister_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry) noexcept {
    if (!entry) return;
    std::function<void()> dropped;
    {
        std::lock_guard lk(pending_mu_);
        pending_swaps_.erase(std::remove(pending_swaps_.begin(), pending_swaps_.end(), entry),
                             pending_swaps_.end());
        dropped = std::move(entry->cancel_queued);
    }
    dropped = nullptr;
}

std::vector<JobSnapshot> ChatDispatcher::pending_in_flight_requests() const {
    std::vector<std::shared_ptr<PendingSwapEntry>> snap;
    {
        std::lock_guard lk(pending_mu_);
        snap = pending_swaps_;
    }
    const auto now = Clock::now();
    std::vector<JobSnapshot> out;
    out.reserve(snap.size());
    for (const auto& e : snap) {
        if (!e) continue;
        JobSnapshot js{};
        js.job_id = e->request_id;
        js.request_id = e->request_id;
        js.trace_id = e->trace_id;
        js.model_id = e->model_id;
        js.phase = "queued";
        js.elapsed_s = std::max(0.0, elapsed_s(now - e->submitted_at));
        js.queue_wait_s = js.elapsed_s;
        js.cancel_requested =
            e->cancel_reason && e->cancel_reason->load(std::memory_order_acquire) != 0;
        out.push_back(std::move(js));
    }
    return out;
}

bool ChatDispatcher::cancel_pending_request(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::shared_ptr<PendingSwapEntry> match;
    std::function<void()> cancel_fn;
    {
        std::lock_guard lk(pending_mu_);
        for (const auto& e : pending_swaps_) {
            if (e && e->request_id == id) {
                match = e;
                cancel_fn = e->cancel_queued;
                break;
            }
        }
    }
    if (!match) return false;
    trigger_cancel_reason(match->cancel_reason, reason);
    if (cancel_fn) {
        try {
            cancel_fn();
        } catch (...) {
        }
    }
    return true;
}

std::string ChatDispatcher::protocol_for_job(std::string_view job_id) const {
    {
        std::lock_guard lk(job_proto_mu_);
        const auto it = job_protocols_.find(std::string(job_id));
        if (it != job_protocols_.end()) return it->second;
    }
    std::lock_guard lk(pending_mu_);
    for (const auto& e : pending_swaps_) {
        if (e && e->request_id == job_id) return e->protocol;
    }
    return {};
}

void ChatDispatcher::record_completed(const Job& job, std::string_view model_id, ApiProtocol protocol,
                                   const GenerateStats& stats, int output_tokens,
                                   const std::optional<Clock::time_point>& first_token_at,
                                   const std::optional<std::string>& finish_str) {
    const double e2e_s = std::max(0.0, elapsed_s(Clock::now() - job.submitted_at));
    metrics_.observe_queue_wait(stats.queue_wait_s);
    metrics_.observe_e2e(e2e_s);
    if (output_tokens > 1 && stats.decode_s > 0.0) {
        metrics_.observe_tpot(stats.decode_s / static_cast<double>(output_tokens - 1));
    }
    const int in_tok = static_cast<int>(job.prompt_ids.size());
    metrics_.record_tokens(model_id, in_tok, stats.reused_tokens, output_tokens, stats.reuse,
                           stats.reuse_location);
    metrics_.record_request(model_id, protocol, stats.finish);
    if (stats.finish == FinishReason::cancelled) {
        metrics_.record_cancellation(model_id, job.cancel_reason());
    }
    const double spec_rate =
        stats.spec_rounds > 0
            ? static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds)
            : 0.0;
    if (stats.spec_rounds > 0 || stats.spec_draft_tokens > 0) {
        metrics_.record_spec(model_id, stats.spec_draft_tokens, stats.spec_accepted_tokens,
                             spec_rate);
    }
    if (rate_limiter_ && output_tokens > 0) rate_limiter_->charge_completion(output_tokens);

    if (stats_history_) {
        const double ttft_s = first_token_at.has_value()
                                  ? std::max(0.0, elapsed_s(*first_token_at - job.submitted_at))
                                  : stats.ttft_s;
        stats_history_->record_request(build_request_record(
            job, job.model_id, protocol_name(protocol), stats, output_tokens, e2e_s, ttft_s, spec_rate,
            finish_str));
    }
}

namespace {

Json sampling_defaults_json(const Sampling& s) {
    Json sd{
        {"temperature", s.temperature},
        {"top_p", s.top_p},
        {"min_p", s.min_p},
        {"presence_penalty", s.presence_penalty},
        {"frequency_penalty", s.frequency_penalty},
        {"repeat_penalty", s.repeat_penalty},
    };
    if (s.top_k.has_value()) {
        sd["top_k"] = *s.top_k;
    } else {
        sd["top_k"] = nullptr;
    }
    return sd;
}

}  // namespace

Json ChatDispatcher::model_card(const ModelSnapshot& snap) const {
    return Json{
        {"id", snap.id},
        {"object", "model"},
        {"created", snap.created},
        {"owned_by", "seppia"},
        {"state", std::string(name_of(snap.state))},
        {"max_model_len", snap.max_model_len},
        {"input_modalities",
         (image_options_.enabled && snap.has_vision) ? Json::array({"text", "image"})
                                                     : Json::array({"text"})},
        {"sampling_defaults", sampling_defaults_json(snap.sampling_defaults)},
    };
}

Json ChatDispatcher::lora_card(const ModelSnapshot& base, std::string_view lora) const {
    Json card = model_card(base);
    card["id"] = lora;
    card["parent"] = base.id;
    return card;
}

Json ChatDispatcher::models_list_json() const {
    Json arr = Json::array();
    for (const ModelSnapshot& snap : router_.list()) {
        arr.push_back(model_card(snap));
        for (const std::string& lora : snap.loras) arr.push_back(lora_card(snap, lora));
    }
    return Json{{"object", "list"}, {"data", std::move(arr)}};
}

std::optional<Json> ChatDispatcher::model_card_by_id(std::string_view id) const {
    const auto snap = router_.find(id);
    if (!snap.has_value()) return std::nullopt;
    return snap->id == id ? model_card(*snap) : lora_card(*snap, id);
}

Json ChatDispatcher::health_json(bool is_ready, bool is_draining) const {
    int waiting = 0;
    int running = 0;
    int max_queue = 0;
    for (const ModelSnapshot& s : router_.list()) {
        if (s.state == ModelState::ready) {
            waiting += s.queue.waiting;
            running += s.queue.running;
            max_queue = std::max(max_queue, s.queue.max_queue);
        }
    }
    return Json{
        {"status", is_draining ? "draining" : (is_ready ? "ok" : "loading")},
        {"ok", true},
        {"ready", is_ready && !is_draining},
        {"model", default_model_id_},
        {"waiting", waiting},
        {"running", running},
        {"max_queue", max_queue},
    };
}

Json ChatDispatcher::live_stats_json() const {
    Json out;
    bool found = false;
    int fallback_device = -1;
    for (const ModelSnapshot& s : router_.list()) {
        if (fallback_device < 0 && !s.device_indices.empty()) fallback_device = s.device_indices[0];
        if (s.state == ModelState::ready && s.live.has_value()) {
            LiveStats live = *s.live;
            if (!s.id.empty()) live.model_id = s.id;
            if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = s.max_model_len;
            if (live.memory_map.tiers.empty()) {
                if (auto mm = router_.memory_map(s.id)) live.memory_map = std::move(*mm);
            }
            const int device_index = s.device_indices.empty() ? 0 : s.device_indices[0];
            out = stats_json(live, s.queue, nullptr, device_index);
            out["sampling_defaults"] = sampling_defaults_json(s.sampling_defaults);
            found = true;
            break;
        }
    }
    if (!found) {
        out = stats_json(LiveStats{.model_id = default_model_id_}, SchedulerStats{}, nullptr,
                         fallback_device < 0 ? 0 : fallback_device);
        out["sampling_defaults"] = sampling_defaults_json(sampling_defaults_);
    }
    if (!zdr_) {
        const ImageCacheStats img_stats = image_cache_.stats();
        out["image_cache"] = Json{
            {"enabled", image_cache_.is_enabled()},
            {"entries", img_stats.entries},
            {"bytes", img_stats.bytes},
            {"hits", img_stats.hits},
            {"misses", img_stats.misses},
            {"evictions", img_stats.evictions},
            {"bypasses", img_stats.bypasses},
        };
    }
    return out;
}

void ChatDispatcher::handle_count_tokens(
    HttpRequest req, AsyncResponseHandle handle,
    std::vector<std::pair<std::string, std::string>> base_headers,
    std::string_view presented_api_key) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, false, zdr_, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, parse_err,
                            std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string target_model;
    int status = 0;
    RejectReason rreason = RejectReason::bad_request;
    std::string merr;
    if (!resolve_target_model(router_, body, true, target_model, status, rreason, merr)) {
        metrics_.record_rejection(status, rreason);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, status, merr,
                            std::move(base_headers), "model");
        return;
    }

    Json chat_body;
    try {
        chat_body = anthropic_to_chat_body(body, false);
        validate_chat_body_cheap(chat_body, structured_outputs_);
    } catch (const BadRequest& e) {
        metrics_.record_rejection(e.status, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, e.status,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
        return;
    } catch (const std::invalid_argument& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers));
        return;
    }

    if (rate_limiter_) {
        const AdmitResult adm = rate_limiter_->try_admit_rpm();
        if (adm.status != AdmitStatus::ok) {
            metrics_.record_rejection(429, RejectReason::rate_limit);
            base_headers.emplace_back("Retry-After", std::to_string(std::max(1, adm.retry_after_s)));
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 429,
                                "rate limit exceeded", std::move(base_headers));
            return;
        }
    }

    if (handle.is_closed()) return;

    const tier::TenantKey tenant = derive_tenant_key(req.header("X-Seppia-Cache-Namespace"),
                                                     presented_api_key, cache_isolation_);
    const bool needs_remote_fetch =
        image_options_.enabled && image_options_.allow_remote_urls && !zdr_ && !log::is_zdr() &&
        has_remote_https_image_url(chat_body);

    auto active_guard = std::make_shared<ActiveGuard>(this);
    auto fail_headers = base_headers;
    auto run_with = [this, chat_body = std::move(chat_body), target_model = std::move(target_model),
                     handle = std::move(handle), base_headers = std::move(base_headers),
                     tenant_ns = tenant.ns, active_guard = std::move(active_guard),
                     needs_remote_fetch](
                        ModelPin pre_lease,
                        std::shared_ptr<std::atomic<uint8_t>> cancel_reason) mutable {
        log::ScopedContext lctx(log::LogContext{{}, {}, {}, target_model});
        try {
            if (handle.is_closed()) return;
            if (!cancel_reason) cancel_reason = attach_disconnect_cancel(handle);
            const CancelToken cancel{cancel_reason.get()};
            if (needs_remote_fetch && !pre_lease) {
                std::string fetch_err;
                if (!prefetch_remote_images_pre_lease(chat_body, image_options_, cancel,
                                                      fetch_err)) {
                    if (handle.is_closed() || cancel.is_requested()) return;
                    metrics_.record_rejection(400, RejectReason::bad_request);
                    send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, fetch_err,
                                        std::move(base_headers), "messages");
                    return;
                }
            }
            ModelPin lease = std::move(pre_lease);
            if (!lease) {
                auto acq = router_.acquire(target_model, cancel);
                if (!acq.status.ok()) {
                    if (handle.is_closed()) return;
                    const auto rm = map_router_err(acq.status.error);
                    metrics_.record_rejection(rm.status, rm.reason);
                    if (rm.status == 503) base_headers.emplace_back("Retry-After", "1");
                    send_protocol_error(handle, ApiProtocol::anthropic_messages, rm.status,
                                        acq.status.detail, std::move(base_headers));
                    return;
                }
                lease = std::move(acq.lease);
            }
            if (handle.is_closed()) return;
            ImageOptions img_opts = effective_image_options(image_options_, *lease->engine);
            img_opts.allow_remote_urls = img_opts.allow_remote_urls && !zdr_;
            const ParseOptions opts{
                .structured_outputs = structured_outputs_,
                .check_room = false,
                .default_effort = default_effort_,
                .cancel = cancel,
                .image_cache = zdr_ ? nullptr : &image_cache_,
                .tenant_ns = tenant_ns,
            };
            const ChatRequest parsed = parse_request(
                chat_body, lease->fmt, lease->max_model_len, lease->sampling_defaults, img_opts,
                opts);
            if (handle.is_closed()) return;
            handle.send(make_json_response(
                200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}},
                std::move(base_headers)));
        } catch (const RequestCancelled&) {
            return;
        } catch (const BadRequest& e) {
            metrics_.record_rejection(e.status, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, e.status,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers), e.param);
        } catch (const text::ChatError& e) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers), e.param);
        } catch (const std::invalid_argument& e) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers));
        } catch (const std::exception& e) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 500,
                                zdr_ ? std::string("internal error")
                                     : (std::string("internal error: ") + e.what()),
                                std::move(base_headers));
        } catch (...) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 500, "internal error",
                                std::move(base_headers));
        }
    };

    if (needs_remote_fetch) {
        const uint64_t tid = media_pool_->alloc_id();
        auto cancel_reason =
            attach_disconnect_cancel(handle, [this, tid] { (void)media_pool_->cancel_queued(tid); });
        auto task_runner = std::make_shared<decltype(run_with)>(std::move(run_with));
        if (!media_pool_->submit(tid, [task_runner, cancel_reason]() mutable {
                (*task_runner)(ModelPin{}, std::move(cancel_reason));
            })) {
            metrics_.record_rejection(503, RejectReason::server_busy);
            fail_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 503,
                                "server busy: media fetch queue is full", std::move(fail_headers));
        }
        return;
    }

    AcquireResult ready_acq = router_.try_acquire_ready(target_model);
    if (ready_acq.status.ok()) {
        run_with(std::move(ready_acq.lease), nullptr);
        return;
    }
    if (ready_acq.status.error != RouterError::busy) {
        const auto rm = map_router_err(ready_acq.status.error);
        metrics_.record_rejection(rm.status, rm.reason);
        if (rm.status == 503) fail_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, ApiProtocol::anthropic_messages, rm.status,
                            ready_acq.status.detail, std::move(fail_headers));
        return;
    }

    const uint64_t tid = swap_pool_->alloc_id();
    auto cancel_reason =
        attach_disconnect_cancel(handle, [this, tid] { (void)swap_pool_->cancel_queued(tid); });
    auto task_runner = std::make_shared<decltype(run_with)>(std::move(run_with));
    if (!swap_pool_->submit(tid, [task_runner, cancel_reason]() mutable {
            (*task_runner)(ModelPin{}, std::move(cancel_reason));
        })) {
        metrics_.record_rejection(503, RejectReason::server_busy);
        fail_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 503,
                            "server busy: swap queue is full", std::move(fail_headers));
    }
}

bool ChatDispatcher::validate_protocol_cheap(
    ApiProtocol protocol, const Json& body, AsyncResponseHandle& handle,
    std::vector<std::pair<std::string, std::string>>& base_headers) {
    try {
        if (protocol == ApiProtocol::legacy_completions) {
            validate_completions_body_cheap(body);
            return true;
        }
        if (protocol == ApiProtocol::anthropic_messages) {
            const Json translated = anthropic_to_chat_body(body, true);
            validate_chat_body_cheap(translated, structured_outputs_);
            return true;
        }
        if (protocol == ApiProtocol::openai_responses) {
            const Json translated = responses_to_chat_body(body);
            validate_chat_body_cheap(translated, structured_outputs_);
            return true;
        }
        validate_chat_body_cheap(body, structured_outputs_);
        return true;
    } catch (const BadRequest& e) {
        metrics_.record_rejection(e.status, RejectReason::bad_request);
        send_protocol_error(handle, protocol, e.status,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
    } catch (const std::invalid_argument& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers));
    }
    return false;
}

void ChatDispatcher::enqueue_protocol_work(
    WorkPool& pool, std::string_view busy_msg, bool prefetch_media, HttpRequest req,
    AsyncResponseHandle handle, ApiProtocol protocol, std::string req_id, TraceContext trace,
    std::vector<std::pair<std::string, std::string>> base_headers,
    std::string_view presented_api_key, Json body, std::string target_model,
    std::shared_ptr<ActiveGuard> active_guard) {
    const uint64_t tid = pool.alloc_id();
    auto entry = std::make_shared<PendingSwapEntry>();
    entry->task_id = tid;
    entry->request_id = req_id;
    entry->trace_id = trace_id_hex(trace);
    entry->model_id = target_model;
    entry->protocol = std::string(protocol_name(protocol));
    std::weak_ptr<PendingSwapEntry> weak_entry(entry);
    auto cancel_fn = [this, &pool, tid, weak_entry] {
        if (pool.cancel_queued(tid)) {
            if (auto locked = weak_entry.lock()) unregister_pending_swap(locked);
        }
    };
    entry->cancel_queued = cancel_fn;
    entry->cancel_reason = attach_disconnect_cancel(handle, std::move(cancel_fn));
    register_pending_swap(entry);

    auto fail_headers = base_headers;
    std::string api_key_copy(presented_api_key);
    const bool submitted = pool.submit(
        tid, [this, prefetch_media, req = std::move(req), handle, protocol,
              req_id = std::move(req_id), trace, base_headers = std::move(base_headers),
              api_key_copy = std::move(api_key_copy), body = std::move(body),
              target_model = std::move(target_model), active_guard = std::move(active_guard),
              entry]() mutable {
            struct UnregGuard {
                ChatDispatcher* svc;
                std::shared_ptr<PendingSwapEntry> e;
                ~UnregGuard() noexcept { svc->unregister_pending_swap(e); }
            } unreg{this, entry};
            if (handle.is_closed() || entry->cancel_reason->load(std::memory_order_acquire) != 0) {
                return;
            }
            if (prefetch_media) {
                const auto snap = router_.find(target_model);
                const bool skip_fetch = snap.has_value() && snap->state == ModelState::ready &&
                                        !snap->has_vision;
                if (!skip_fetch) {
                    std::string fetch_err;
                    const CancelToken cancel{entry->cancel_reason.get()};
                    if (!prefetch_remote_images_pre_lease(body, image_options_, cancel,
                                                          fetch_err)) {
                        if (handle.is_closed() || cancel.is_requested()) return;
                        metrics_.record_rejection(400, RejectReason::bad_request);
                        send_protocol_error(handle, protocol, 400, fetch_err,
                                            std::move(base_headers), "messages");
                        return;
                    }
                }
            }
            execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                             std::move(base_headers), api_key_copy, std::move(body),
                             std::move(target_model), std::move(active_guard), ModelPin{},
                             entry->cancel_reason);
        });
    if (!submitted) {
        unregister_pending_swap(entry);
        metrics_.record_rejection(503, RejectReason::server_busy);
        fail_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, 503, std::string(busy_msg), std::move(fail_headers));
    }
}

void ChatDispatcher::handle_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
                                  std::string req_id, TraceContext trace,
                                  std::vector<std::pair<std::string, std::string>> base_headers,
                                  std::string_view presented_api_key) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, false, zdr_, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        if (!zdr_) log::warn("chat bad JSON: " + parse_err);
        send_protocol_error(handle, protocol, 400, parse_err, std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string target_model;
    int status = 0;
    RejectReason rreason = RejectReason::bad_request;
    std::string merr;
    if (!resolve_target_model(router_, body, true, target_model, status, rreason, merr)) {
        metrics_.record_rejection(status, rreason);
        send_protocol_error(handle, protocol, status, merr, std::move(base_headers), "model");
        return;
    }

    if (!validate_protocol_cheap(protocol, body, handle, base_headers)) return;

    if (rate_limiter_) {
        const AdmitResult adm = rate_limiter_->try_admit_rpm();
        if (adm.status != AdmitStatus::ok) {
            metrics_.record_rejection(429, RejectReason::rate_limit);
            base_headers.emplace_back("Retry-After", std::to_string(std::max(1, adm.retry_after_s)));
            send_protocol_error(handle, protocol, 429, "rate limit exceeded",
                                std::move(base_headers));
            return;
        }
    }

    if (handle.is_closed()) return;

    const bool needs_remote_fetch =
        image_options_.enabled && image_options_.allow_remote_urls && !zdr_ && !log::is_zdr() &&
        protocol != ApiProtocol::legacy_completions && has_remote_https_image_url(body);

    auto active_guard = std::make_shared<ActiveGuard>(this);

    if (needs_remote_fetch) {
        enqueue_protocol_work(*media_pool_, "server busy: media fetch queue is full", true,
                              std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                              std::move(base_headers), presented_api_key, std::move(body),
                              std::move(target_model), std::move(active_guard));
        return;
    }

    AcquireResult ready_acq = router_.try_acquire_ready(target_model);
    if (ready_acq.status.ok()) {
        execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                         std::move(base_headers), presented_api_key, std::move(body),
                         std::move(target_model), std::move(active_guard),
                         std::move(ready_acq.lease));
        return;
    }
    if (ready_acq.status.error != RouterError::busy) {
        const auto rm = map_router_err(ready_acq.status.error);
        metrics_.record_rejection(rm.status, rm.reason);
        if (rm.status == 503) base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, rm.status, ready_acq.status.detail,
                            std::move(base_headers));
        return;
    }

    enqueue_protocol_work(*swap_pool_, "server busy: model swap queue is full", false,
                          std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                          std::move(base_headers), presented_api_key, std::move(body),
                          std::move(target_model), std::move(active_guard));
}

bool ChatDispatcher::parse_protocol_request(
    const ModelPin& lease, ApiProtocol protocol, const Json& body, CancelToken cancel,
    uint64_t tenant_ns, AsyncResponseHandle& handle,
    std::vector<std::pair<std::string, std::string>>& base_headers, ChatRequest& parsed) {
    try {
        if (protocol == ApiProtocol::legacy_completions) {
            parsed = parse_completions_request(body, lease->fmt, lease->max_model_len,
                                               lease->sampling_defaults,
                                               lease->engine->supports_prompt_logprobs());
            return true;
        }
        CacheBreakpointPlan cache_plan{};
        const bool needs_xlate = protocol == ApiProtocol::anthropic_messages ||
                                 protocol == ApiProtocol::openai_responses;
        const Json translated =
            protocol == ApiProtocol::anthropic_messages
                ? anthropic_to_chat_body(body, true, &cache_plan)
            : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                        : Json();
        const Json& chat_body = needs_xlate ? translated : body;
        ImageOptions img_opts = effective_image_options(image_options_, *lease->engine);
        img_opts.allow_remote_urls = img_opts.allow_remote_urls && !zdr_;
        const ParseOptions opts{
            .structured_outputs = structured_outputs_,
            .check_room = true,
            .cache_plan =
                (cache_plan.count > 0 || cache_plan.has_tools_breakpoint) ? &cache_plan : nullptr,
            .default_effort = default_effort_,
            .cancel = cancel,
            .image_cache = zdr_ ? nullptr : &image_cache_,
            .tenant_ns = tenant_ns,
        };
        parsed = parse_request(chat_body, lease->fmt, lease->max_model_len, lease->sampling_defaults,
                               img_opts, opts);

        if (cancel.is_requested()) return false;

        std::shared_ptr<TokenConstraint> inner;
        if (parsed.response_format.is_constrained()) {
            inner = lease->grammar.create_constraint(parsed.response_format, parsed.prefill_ids);
        } else if (parsed.tool_choice.is_constrained()) {
            inner = lease->grammar.create_tool_constraint(
                parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                parsed.enable_thinking, parsed.prefill_ids);
        }
        const bool has_tools = parsed.tools.is_array() && !parsed.tools.empty() &&
                               parsed.tool_choice.kind != text::ToolChoiceKind::none;
        const int budget = effective_thinking_budget(
            parsed.max_new_tokens, parsed.thinking_budget_tokens,
            thinking_answer_reserve_tokens_, has_tools, thinking_max_tokens_);
        if (parsed.enable_thinking && (budget > 0 || thinking_loop_ngram_tokens_ > 0)) {
            const text::ThinkingGuardOptions guard{
                .budget_tokens = budget,
                .loop_ngram_tokens = thinking_loop_ngram_tokens_,
                .max_new_tokens = parsed.max_new_tokens,
                .close_note = thinking_close_note_,
                .loop_note = thinking_loop_note_,
            };
            parsed.sampling.constraint =
                lease->grammar.wrap_thinking_guard(guard, parsed.prefill_ids, std::move(inner));
        } else {
            parsed.sampling.constraint = std::move(inner);
        }
        return true;
    } catch (const RequestCancelled&) {
        return false;
    } catch (const BadRequest& e) {
        metrics_.record_rejection(e.status, RejectReason::bad_request);
        send_protocol_error(handle, protocol, e.status,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
    } catch (const text::ChatError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
    } catch (const text::GrammarError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        const char* param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), param);
    } catch (const std::invalid_argument& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers));
    } catch (const std::exception& e) {
        metrics_.record_rejection(500, RejectReason::internal_error);
        if (!zdr_ && !log::is_zdr()) log::error(std::string("completions error: ") + e.what());
        send_protocol_error(handle, protocol, 500,
                            zdr_ ? std::string("internal error")
                                 : (std::string("internal error: ") + e.what()),
                            std::move(base_headers));
    } catch (...) {
        metrics_.record_rejection(500, RejectReason::internal_error);
        send_protocol_error(handle, protocol, 500, "internal error", std::move(base_headers));
    }
    return false;
}

void ChatDispatcher::execute_protocol(HttpRequest req, AsyncResponseHandle handle,
                                   ApiProtocol protocol, std::string req_id, TraceContext trace,
                                   std::vector<std::pair<std::string, std::string>> base_headers,
                                   std::string_view presented_api_key, Json body,
                                   std::string target_model,
                                   std::shared_ptr<ActiveGuard> active_guard,
                                   ModelPin pre_acquired_lease,
                                   std::shared_ptr<std::atomic<uint8_t>> existing_cancel) {
    log::ScopedContext lctx(
        log::LogContext{req_id, trace_id_hex(trace), span_id_hex(trace), target_model});

    const auto err_headers = base_headers;
    try {
        if (handle.is_closed()) return;
        auto cancel_reason =
            existing_cancel ? std::move(existing_cancel) : attach_disconnect_cancel(handle);
        const CancelToken cancel{cancel_reason.get()};
        if (cancel.is_requested()) return;

        ModelPin lease = std::move(pre_acquired_lease);
        if (!lease) {
            AcquireResult acq = router_.acquire(target_model, cancel);
            if (!acq.status.ok()) {
                if (handle.is_closed()) return;
                const auto rm = map_router_err(acq.status.error);
                metrics_.record_rejection(rm.status, rm.reason);
                if (rm.status == 503) base_headers.emplace_back("Retry-After", "1");
                send_protocol_error(handle, protocol, rm.status, acq.status.detail,
                                    std::move(base_headers));
                return;
            }
            lease = std::move(acq.lease);
        }
        if (handle.is_closed() || cancel.is_requested()) return;

        const tier::TenantKey tenant = derive_tenant_key(req.header("X-Seppia-Cache-Namespace"),
                                                         presented_api_key, cache_isolation_);
        ChatRequest parsed;
        if (!parse_protocol_request(lease, protocol, body, cancel, tenant.ns, handle, base_headers,
                                    parsed)) {
            return;
        }
        const std::optional<int32_t> lora = lease.lora_of(target_model);
        if (!lora.has_value()) {
            metrics_.record_rejection(404, RejectReason::unknown_model);
            send_protocol_error(handle, protocol, 404, "model not found: " + target_model,
                                std::move(base_headers), "model");
            return;
        }
        parsed.model = target_model;
        parsed.lora = *lora;
        if (handle.is_closed() || cancel.is_requested()) return;

        if (parsed.want_logprobs && !lease->engine->supports_logprobs()) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, protocol, 400, "'logprobs' is not supported by this model",
                                std::move(base_headers), "logprobs");
            return;
        }
        if (rate_limiter_) {
            const AdmitResult adm =
                rate_limiter_->try_admit_tpm(static_cast<int>(parsed.prompt_ids.size()));
            if (adm.status == AdmitStatus::exceeds_tpm_limit) {
                metrics_.record_rejection(400, RejectReason::bad_request);
                send_protocol_error(handle, protocol, 400,
                                    "prompt token count exceeds configured tpm_limit",
                                    std::move(base_headers));
                return;
            }
            if (adm.status == AdmitStatus::rate_limited) {
                metrics_.record_rejection(429, RejectReason::rate_limit);
                base_headers.emplace_back("Retry-After",
                                          std::to_string(std::max(1, adm.retry_after_s)));
                send_protocol_error(handle, protocol, 429, "rate limit exceeded",
                                    std::move(base_headers));
                return;
            }
        }
        if (handle.is_closed() || cancel.is_requested()) return;

        const std::string prefix_hash = compute_prefix_hash_hex(
            parsed.model, tenant.ns, parsed.prompt_ids, lease->model_hash, lease->edit_hash);
        base_headers.emplace_back("X-Seppia-Prefix-Hash", prefix_hash);
        launch_session(std::move(lease), std::move(parsed), protocol, handle,
                       std::move(req_id), trace, prefix_hash, tenant, std::move(base_headers),
                       std::move(active_guard));
    } catch (const std::exception& e) {
        if (!handle.is_closed()) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            if (!zdr_ && !log::is_zdr()) {
                log::error(std::string("execute_protocol error: ") + e.what());
            }
            send_protocol_error(handle, protocol, 500,
                                zdr_ ? std::string("internal error")
                                     : (std::string("internal error: ") + e.what()),
                                err_headers);
        }
    } catch (...) {
        if (!handle.is_closed()) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, protocol, 500, "internal error", err_headers);
        }
    }
}

struct ChatDispatcher::JobSession {
    enum class DeliveryMode : uint8_t {
        sync = 0,
        sse = 1,
    };

    DeliveryMode mode = DeliveryMode::sync;
    std::shared_ptr<JobKeepalive> keepalive;
    ChatDispatcher* svc = nullptr;
    const std::string model_id;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::shared_ptr<Job> job;
    text::StreamParser parser;
    AsyncResponseHandle handle;
    std::vector<std::pair<std::string, std::string>> base_headers;
    std::string echo_prefix;
    std::string suffix;
    StringSseSink sink;
    std::unique_ptr<SseWriter> writer;
    JobBatch pending_batch;
    std::size_t pending_tok_idx = 0;
    std::size_t pending_lp_idx = 0;
    bool batch_ended = false;
    std::vector<TokenLogprob> lp_rows;
    std::vector<text::Delta> deltas;
    std::optional<Clock::time_point> first_token_at;
    std::optional<Clock::time_point> last_token_at;
    std::optional<std::string> failure;
    int failure_status = 500;
    bool want_logprobs = false;
    bool has_explicit_cache_control = false;
    bool prefill_notified = false;
    bool finished = false;
    bool recorded = false;
    std::string initial_frames;

    std::atomic<bool> wake_pending{false};
    std::atomic<bool> terminal_wake_sent{false};

    std::mutex sync_mu;
    std::mutex session_mu;
    bool sync_running = false;
    bool sync_pending = false;

    JobSession(DeliveryMode m, std::shared_ptr<JobKeepalive> ka, ChatDispatcher* s, ApiProtocol p,
               std::shared_ptr<Job> j, text::StreamParser tp, AsyncResponseHandle h,
               std::vector<std::pair<std::string, std::string>> hdrs)
        : mode(m),
          keepalive(std::move(ka)),
          svc(s),
          model_id(keepalive && keepalive->lease ? keepalive->lease->model_id : std::string{}),
          protocol(p),
          job(std::move(j)),
          parser(std::move(tp)),
          handle(std::move(h)),
          base_headers(std::move(hdrs)) {}

    bool is_slow_loris_cancel() const noexcept {
        return failure.has_value() && *failure == "slow_loris_cancel";
    }

    int effective_output_tokens() const noexcept {
        return std::max(parser.num_tokens(), job->generated_tokens());
    }

    std::shared_ptr<JobKeepalive> release_resources_locked() noexcept {
        sink.target = nullptr;
        pending_batch = JobBatch{};
        pending_tok_idx = 0;
        pending_lp_idx = 0;
        writer.reset();
        return std::move(keepalive);
    }

    bool is_terminal_locked() const noexcept {
        return parser.finish_reason().has_value() || batch_ended || failure.has_value() ||
               is_abort_cancel(job->cancel_reason());
    }

    void drain_batch_locked(bool emit_sse) {
        if (emit_sse && !prefill_notified && job->prefill_done() && writer) {
            prefill_notified = true;
            const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
            writer->on_prefill_ready(job->reused_tokens(), created);
        }
        const std::size_t max_toks =
            emit_sse ? k_max_sse_tokens_per_pump : std::numeric_limits<std::size_t>::max();
        for (;;) {
            if (pending_batch.empty()) {
                pending_batch = job->try_take();
                pending_tok_idx = 0;
                pending_lp_idx = 0;
            }
            if (pending_batch.empty()) break;
            feed_job_batch(pending_batch, pending_tok_idx, pending_lp_idx, max_toks, *job, parser,
                           svc->metrics_, first_token_at, last_token_at, lp_rows, deltas, failure,
                           failure_status, batch_ended);
            if (emit_sse && writer && !deltas.empty()) {
                const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
                writer->set_cache_usage(job->reused_tokens(), created);
                if (!lp_rows.empty()) {
                    writer->push_logprobs(lp_rows);
                    lp_rows.clear();
                }
                const int n = parser.num_tokens();
                for (const text::Delta& delta : text::merge_deltas(deltas)) {
                    writer->write_delta(delta, n);
                }
            }
            if (is_terminal_locked()) break;
            if (emit_sse && sink.target && !sink.target->empty()) break;
        }
    }

    SsePumpStatus finish_sse_locked(const GenerateStats& stats,
                                    std::shared_ptr<JobKeepalive>& released_ka) {
        finished = true;
        log::ScopedContext lctx(
            log::LogContext{job->request_id, job->trace_id, job->span_id, job->model_id});
        const CancelReason creason = job->cancel_reason();
        const bool is_abort = is_slow_loris_cancel() || is_abort_cancel(creason) ||
                              failure.has_value();
        const int out_tok = is_abort ? effective_output_tokens() : parser.num_tokens();
        log_completion(*job, out_tok, parser.finish_reason(), first_token_at, svc->zdr_);

        SsePumpStatus status_out = SsePumpStatus::eof_clean;
        if (is_slow_loris_cancel() || creason == CancelReason::client_disconnect) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            status_out = SsePumpStatus::abort_close;
        } else if (creason == CancelReason::shutdown) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            svc->metrics_.record_rejection(503, RejectReason::draining);
            if (writer) writer->fail("server is shutting down", out_tok, 503);
        } else if (creason == CancelReason::timeout) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            svc->metrics_.record_rejection(504, RejectReason::server_busy);
            if (writer) writer->fail("request timed out", out_tok, 504);
        } else if (creason == CancelReason::admin_cancel) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            if (writer) writer->fail("request cancelled by admin", out_tok, 503);
        } else if (failure.has_value()) {
            const int status = (failure_status == 400) ? 400 : 500;
            const RejectReason reason =
                status == 400 ? RejectReason::bad_request : RejectReason::internal_error;
            svc->metrics_.record_rejection(status, reason);
            if (!recorded) {
                GenerateStats fstats = stats;
                svc->record_completed(*job, model_id, protocol, fstats, out_tok, first_token_at,
                                      "error");
                recorded = true;
            }
            if (writer) {
                writer->fail(svc->zdr_ ? log::sanitize_error_for_log(*failure) : *failure, out_tok,
                             status);
            }
        } else {
            if (!lp_rows.empty() && writer) {
                writer->push_logprobs(lp_rows);
                lp_rows.clear();
            }
            if (!recorded) {
                svc->record_completed(*job, model_id, protocol, stats, out_tok, first_token_at,
                                      parser.finish_reason());
                recorded = true;
            }
            const int created = has_explicit_cache_control ? stats.cache_created_tokens : 0;
            if (writer) {
                writer->finish(parser.finish_reason(), parser.stop_sequence(), out_tok,
                               stats.reused_tokens, parser.reasoning_tokens(), created);
            }
        }
        released_ka = release_resources_locked();
        return status_out;
    }

    bool should_abort_when_stalled() const noexcept {
        if (!job->try_stats().has_value()) return false;
        return is_abort_cancel(job->cancel_reason());
    }

    SsePumpStatus pump_sse(std::string& out) {
        wake_pending.store(false, std::memory_order_seq_cst);
        std::shared_ptr<JobKeepalive> released_ka;
        std::shared_ptr<Scheduler> sched_to_withdraw;
        SsePumpStatus result = SsePumpStatus::more;
        {
            std::lock_guard lk(session_mu);
            if (finished) return SsePumpStatus::eof_clean;
            sink.target = &out;
            SinkGuard sguard{sink};
            try {
                if (!initial_frames.empty()) {
                    out.append(initial_frames);
                    initial_frames.clear();
                    initial_frames.shrink_to_fit();
                }
                drain_batch_locked(true);
                const bool has_terminal = parser.finish_reason().has_value() || batch_ended ||
                                          failure.has_value() ||
                                          is_abort_cancel(job->cancel_reason());
                if (has_terminal) {
                    if (const auto stats = job->try_stats(); stats.has_value()) {
                        result = finish_sse_locked(*stats, released_ka);
                    }
                }
            } catch (const std::exception& e) {
                finished = true;
                if (!svc->zdr_ && !log::is_zdr()) {
                    log::error(std::string("pump_sse error: ") + e.what());
                }
                job->cancel(CancelReason::client_disconnect);
                if (keepalive && keepalive->lease) sched_to_withdraw = keepalive->lease->scheduler;
                if (!recorded) {
                    recorded = true;
                    GenerateStats fstats = job->try_stats().value_or(GenerateStats{
                        .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                        .reused_tokens = job->reused_tokens(),
                        .cache_created_tokens = job->cache_created_tokens(),
                        .finish = FinishReason::cancelled,
                    });
                    svc->record_completed(*job, model_id, protocol, fstats,
                                          effective_output_tokens(), first_token_at, "error");
                }
                if (writer) {
                    try {
                        writer->fail(svc->zdr_ ? std::string("internal error") : e.what(),
                                     effective_output_tokens(), 500);
                    } catch (...) {
                    }
                }
                released_ka = release_resources_locked();
                result = SsePumpStatus::abort_close;
            } catch (...) {
                finished = true;
                job->cancel(CancelReason::client_disconnect);
                if (keepalive && keepalive->lease) sched_to_withdraw = keepalive->lease->scheduler;
                if (!recorded) {
                    recorded = true;
                    GenerateStats fstats = job->try_stats().value_or(GenerateStats{
                        .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                        .reused_tokens = job->reused_tokens(),
                        .cache_created_tokens = job->cache_created_tokens(),
                        .finish = FinishReason::cancelled,
                    });
                    svc->record_completed(*job, model_id, protocol, fstats,
                                          effective_output_tokens(), first_token_at, "error");
                }
                if (writer) {
                    try {
                        writer->fail("internal error", effective_output_tokens(), 500);
                    } catch (...) {
                    }
                }
                released_ka = release_resources_locked();
                result = SsePumpStatus::abort_close;
            }
        }
        if (sched_to_withdraw) {
            sched_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            sched_to_withdraw.reset();
        }
        released_ka.reset();
        return result;
    }

    void drain_sync_once() {
        std::optional<HttpResponse> response_to_send;
        std::shared_ptr<JobKeepalive> released_ka;
        std::shared_ptr<Scheduler> sched_to_withdraw;
        {
            std::lock_guard lk(session_mu);
            if (finished) return;
            try {
                if (handle.is_closed()) {
                    finished = true;
                    if (keepalive && keepalive->lease) {
                        sched_to_withdraw = keepalive->lease->scheduler;
                    }
                    if (!recorded) {
                        recorded = true;
                        GenerateStats cstats = job->try_stats().value_or(GenerateStats{
                            .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                            .reused_tokens = job->reused_tokens(),
                            .cache_created_tokens = job->cache_created_tokens(),
                            .finish = FinishReason::cancelled,
                        });
                        cstats.finish = FinishReason::cancelled;
                        svc->record_completed(*job, model_id, protocol, cstats,
                                              effective_output_tokens(), first_token_at,
                                              "cancelled");
                    }
                    released_ka = release_resources_locked();
                } else {
                    drain_batch_locked(false);
                    const bool has_terminal = parser.finish_reason().has_value() || batch_ended ||
                                              failure.has_value() ||
                                              is_abort_cancel(job->cancel_reason());
                    if (has_terminal) {
                        if (const auto stats = job->try_stats(); stats.has_value()) {
                            finished = true;
                            const CancelReason creason = job->cancel_reason();
                            const bool is_abort = is_slow_loris_cancel() ||
                                                  is_abort_cancel(creason) || failure.has_value();
                            const int out_tok =
                                is_abort ? effective_output_tokens() : parser.num_tokens();
                            log::ScopedContext lctx(log::LogContext{
                                job->request_id, job->trace_id, job->span_id, job->model_id});
                            log_completion(*job, out_tok, parser.finish_reason(), first_token_at,
                                           svc->zdr_);
                            if (is_slow_loris_cancel() ||
                                creason == CancelReason::client_disconnect) {
                                if (!recorded) {
                                    GenerateStats cstats = *stats;
                                    cstats.finish = FinishReason::cancelled;
                                    svc->record_completed(*job, model_id, protocol, cstats, out_tok,
                                                          first_token_at, "cancelled");
                                    recorded = true;
                                }
                                response_to_send = make_json_response(
                                    503,
                                    protocol_error_body(protocol, 503, "client disconnected"),
                                    std::move(base_headers));
                            } else if (creason == CancelReason::shutdown) {
                                if (!recorded) {
                                    GenerateStats cstats = *stats;
                                    cstats.finish = FinishReason::cancelled;
                                    svc->record_completed(*job, model_id, protocol, cstats, out_tok,
                                                          first_token_at, "cancelled");
                                    recorded = true;
                                }
                                svc->metrics_.record_rejection(503, RejectReason::draining);
                                response_to_send = make_json_response(
                                    503,
                                    protocol_error_body(protocol, 503, "server is shutting down"),
                                    std::move(base_headers));
                            } else if (creason == CancelReason::timeout) {
                                if (!recorded) {
                                    GenerateStats cstats = *stats;
                                    cstats.finish = FinishReason::cancelled;
                                    svc->record_completed(*job, model_id, protocol, cstats, out_tok,
                                                          first_token_at, "cancelled");
                                    recorded = true;
                                }
                                svc->metrics_.record_rejection(504, RejectReason::server_busy);
                                response_to_send = make_json_response(
                                    504, protocol_error_body(protocol, 504, "request timed out"),
                                    std::move(base_headers));
                            } else if (creason == CancelReason::admin_cancel) {
                                if (!recorded) {
                                    GenerateStats cstats = *stats;
                                    cstats.finish = FinishReason::cancelled;
                                    svc->record_completed(*job, model_id, protocol, cstats, out_tok,
                                                          first_token_at, "cancelled");
                                    recorded = true;
                                }
                                const Json body =
                                    protocol == ApiProtocol::anthropic_messages
                                        ? anthropic_error_body(503, "request cancelled by admin")
                                        : Json{
                                              {"error",
                                               {{"message", "request cancelled by admin"},
                                                {"type", "server_error"},
                                                {"param", nullptr},
                                                {"code", "request_cancelled"}}},
                                          };
                                response_to_send =
                                    make_json_response(503, body, std::move(base_headers));
                            } else if (failure.has_value()) {
                                const int st = (failure_status == 400) ? 400 : 500;
                                const RejectReason rr = st == 400 ? RejectReason::bad_request
                                                                  : RejectReason::internal_error;
                                svc->metrics_.record_rejection(st, rr);
                                if (!recorded) {
                                    GenerateStats fstats = *stats;
                                    svc->record_completed(*job, model_id, protocol, fstats, out_tok,
                                                          first_token_at, "error");
                                    recorded = true;
                                }
                                response_to_send = make_json_response(
                                    st,
                                    protocol_error_body(
                                        protocol, st,
                                        svc->zdr_ ? log::sanitize_error_for_log(*failure)
                                                  : *failure),
                                    std::move(base_headers));
                            } else {
                                if (!recorded) {
                                    svc->record_completed(*job, model_id, protocol, *stats, out_tok,
                                                          first_token_at, parser.finish_reason());
                                    recorded = true;
                                }
                                const text::Completion result = parser.result();
                                const int input_tokens = static_cast<int>(job->prompt_ids.size());
                                const int created_tok =
                                    has_explicit_cache_control ? stats->cache_created_tokens : 0;
                                const text::Tokenizer* tok_ptr =
                                    (keepalive && keepalive->lease)
                                        ? &keepalive->lease->fmt.tokenizer()
                                        : nullptr;
                                const Json body_json = protocol_completion_json(
                                    protocol, job->id, static_cast<int64_t>(std::time(nullptr)),
                                    job->model_id, result, input_tokens, out_tok, stats->reused_tokens,
                                    want_logprobs ? &lp_rows : nullptr, tok_ptr,
                                    created_tok, echo_prefix, suffix);
                                response_to_send =
                                    make_json_response(200, body_json, std::move(base_headers));
                            }
                            released_ka = release_resources_locked();
                        }
                    }
                }
            } catch (const std::exception& e) {
                finished = true;
                job->cancel(CancelReason::client_disconnect);
                if (keepalive && keepalive->lease) sched_to_withdraw = keepalive->lease->scheduler;
                svc->metrics_.record_rejection(500, RejectReason::internal_error);
                if (!recorded) {
                    recorded = true;
                    GenerateStats fstats = job->try_stats().value_or(GenerateStats{
                        .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                        .reused_tokens = job->reused_tokens(),
                        .cache_created_tokens = job->cache_created_tokens(),
                        .finish = FinishReason::cancelled,
                    });
                    svc->record_completed(*job, model_id, protocol, fstats,
                                          effective_output_tokens(), first_token_at, "error");
                }
                if (!handle.is_closed()) {
                    response_to_send = make_json_response(
                        500,
                        protocol_error_body(protocol, 500,
                                            svc->zdr_ ? std::string("internal error") : e.what()),
                        std::move(base_headers));
                }
                released_ka = release_resources_locked();
            } catch (...) {
                finished = true;
                job->cancel(CancelReason::client_disconnect);
                if (keepalive && keepalive->lease) sched_to_withdraw = keepalive->lease->scheduler;
                svc->metrics_.record_rejection(500, RejectReason::internal_error);
                if (!recorded) {
                    recorded = true;
                    GenerateStats fstats = job->try_stats().value_or(GenerateStats{
                        .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                        .reused_tokens = job->reused_tokens(),
                        .cache_created_tokens = job->cache_created_tokens(),
                        .finish = FinishReason::cancelled,
                    });
                    svc->record_completed(*job, model_id, protocol, fstats,
                                          effective_output_tokens(), first_token_at, "error");
                }
                if (!handle.is_closed()) {
                    response_to_send = make_json_response(
                        500, protocol_error_body(protocol, 500, "internal error"),
                        std::move(base_headers));
                }
                released_ka = release_resources_locked();
            }
        }
        if (sched_to_withdraw) {
            sched_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            sched_to_withdraw.reset();
        }
        if (response_to_send.has_value()) {
            handle.send(std::move(*response_to_send));
        }
        released_ka.reset();
    }

    void run_sync_drain() {
        struct RunningReset {
            JobSession& self;
            bool cleared = false;
            ~RunningReset() noexcept {
                if (cleared) return;
                std::lock_guard lk(self.sync_mu);
                self.sync_running = false;
                self.sync_pending = false;
            }
        } reset_guard{*this};

        for (;;) {
            drain_sync_once();
            std::lock_guard lk(sync_mu);
            bool done = false;
            {
                std::lock_guard slk(session_mu);
                done = finished;
            }
            if (done || !sync_pending) {
                sync_running = false;
                sync_pending = false;
                reset_guard.cleared = true;
                return;
            }
            sync_pending = false;
        }
    }

    static void schedule_sync_drain(const std::shared_ptr<JobSession>& self) noexcept {
        {
            std::lock_guard lk(self->sync_mu);
            if (self->sync_running) {
                self->sync_pending = true;
                return;
            }
            self->sync_running = true;
        }
        try {
            if (!self->svc->sync_drain_pool_ ||
                !self->svc->sync_drain_pool_->submit([self] { self->run_sync_drain(); })) {
                std::lock_guard lk(self->sync_mu);
                self->sync_running = false;
            }
        } catch (...) {
            std::lock_guard lk(self->sync_mu);
            self->sync_running = false;
        }
    }

    void on_disconnect() {
        job->cancel(CancelReason::client_disconnect);
        std::shared_ptr<JobKeepalive> released_ka;
        std::shared_ptr<Scheduler> sched_to_withdraw;
        {
            std::lock_guard lk(session_mu);
            if (keepalive && keepalive->lease) sched_to_withdraw = keepalive->lease->scheduler;
            const bool was_finished = finished;
            finished = true;
            const int out_tok = effective_output_tokens();
            if (!recorded) {
                recorded = true;
                GenerateStats cstats{};
                if (auto st = job->try_stats()) {
                    cstats = *st;
                } else {
                    cstats.prompt_tokens = static_cast<int>(job->prompt_ids.size());
                    cstats.reused_tokens = job->reused_tokens();
                    cstats.cache_created_tokens = job->cache_created_tokens();
                }
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
            }
            if (!was_finished && !svc->zdr_) {
                log::ScopedContext lctx(
                    log::LogContext{job->request_id, job->trace_id, job->span_id, job->model_id});
                char fields[192];
                std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                              job->id.c_str(), out_tok);
                log::emit("cancel", fields);
            }
            released_ka = release_resources_locked();
        }
        if (sched_to_withdraw) {
            sched_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            sched_to_withdraw.reset();
        }
        released_ka.reset();
    }
};

void ChatDispatcher::launch_session(
    ModelPin lease, ChatRequest request, ApiProtocol protocol, AsyncResponseHandle handle,
    std::string req_id, TraceContext trace, std::string prefix_hash, tier::TenantKey tenant,
    std::vector<std::pair<std::string, std::string>> base_headers,
    std::shared_ptr<ActiveGuard> active_guard) {
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.parallel_tool_calls = request.parallel_tool_calls;
    stream_opts.raw_passthrough = request.is_legacy_completions;
    stream_opts.parse_tool_calls =
        !request.is_legacy_completions && request.tools.is_array() && !request.tools.empty() &&
        request.tool_choice.kind != text::ToolChoiceKind::none;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser =
        request.is_legacy_completions
            ? lease->fmt.parser({}, std::move(stream_opts))
            : lease->fmt.parser(request.prefill_ids, std::move(stream_opts));

    JobSpec spec{
        .prompt_ids = std::move(request.prompt_ids),
        .images = std::move(request.images),
        .checkpoint_splits = request.checkpoint_splits,
        .checkpoint_split_count = request.checkpoint_split_count,
        .tenant_ns = tenant.ns,
        .cache_parkable = tenant.parkable,
        .max_new_tokens = request.max_new_tokens,
        .sampling = request.sampling,
        .request_id = std::move(req_id),
        .prefix_hash_hex = std::move(prefix_hash),
        .trace_id = trace_id_hex(trace),
        .span_id = span_id_hex(trace),
        .model_id = std::move(request.model),
        .cache_prompt = request.cache_prompt,
        .lora = request.lora,
    };
    auto job = std::make_shared<Job>(std::move(spec));

    const auto err_headers = base_headers;
    auto keepalive = std::make_shared<JobKeepalive>(
        std::move(lease), std::move(active_guard), this, job->id, protocol);
    job->set_completion_sentinel(keepalive);

    const auto mode =
        request.stream ? JobSession::DeliveryMode::sse : JobSession::DeliveryMode::sync;
    auto session = std::make_shared<JobSession>(
        mode, keepalive, this, protocol, job, std::move(parser), handle,
        request.stream ? std::vector<std::pair<std::string, std::string>>{} : std::move(base_headers));
    session->want_logprobs = request.want_logprobs;
    session->has_explicit_cache_control = request.has_explicit_cache_control;
    session->echo_prefix = std::move(request.echo_prefix);
    session->suffix = std::move(request.suffix);

    if (handle.is_closed()) {
        job->release_completion_sentinel();
        return;
    }

    if (mode == JobSession::DeliveryMode::sse) {
        session->sink.target = &session->initial_frames;
        SinkGuard sguard{session->sink};
        session->writer = make_sse_writer(
            protocol, session->sink, session->job->id, static_cast<int64_t>(std::time(nullptr)),
            job->model_id, static_cast<int>(session->job->prompt_ids.size()),
            request.include_usage,
            session->want_logprobs ? &keepalive->lease->fmt.tokenizer() : nullptr,
            session->echo_prefix, session->suffix);
    }

    if (mode == JobSession::DeliveryMode::sync) {
        std::weak_ptr<JobSession> weak_session(session);
        session->job->set_wake_callback([weak_session = std::move(weak_session)] {
            if (auto s = weak_session.lock()) JobSession::schedule_sync_drain(s);
        });
    }

    std::shared_ptr<Scheduler> scheduler = keepalive->lease->scheduler;
    if (!scheduler || !scheduler->submit(session->job)) {
        session->job->set_wake_callback(nullptr);
        job->release_completion_sentinel();
        metrics_.record_rejection(503, RejectReason::server_busy);
        if (mode == JobSession::DeliveryMode::sync) {
            session->base_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                                std::move(session->base_headers));
        } else {
            base_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                                std::move(base_headers));
        }
        return;
    }
    const SchedulerStats qst = scheduler->stats();
    metrics_.set_running(session->model_id, qst.running);
    metrics_.set_waiting(session->model_id, qst.waiting);

    try {
        if (mode == JobSession::DeliveryMode::sse) {
            SseStreamOps sse;
            sse.headers = std::move(base_headers);
            sse.pump_ex = [session](std::string& out) { return session->pump_sse(out); };
            sse.abort_if_stalled = [session] { return session->should_abort_when_stalled(); };
            sse.on_disconnect = [session] { session->on_disconnect(); };
            handle.start_sse(std::move(sse));
            std::weak_ptr<JobSession> weak_session(session);
            session->job->set_wake_callback([weak_session = std::move(weak_session), handle] {
                if (auto s = weak_session.lock()) {
                    if (s->job->try_stats().has_value()) {
                        if (!s->terminal_wake_sent.exchange(true, std::memory_order_acq_rel)) {
                            handle.wake_sse();
                        }
                    } else if (!s->wake_pending.exchange(true, std::memory_order_seq_cst)) {
                        handle.wake_sse();
                    }
                }
            });
            if (handle.is_closed()) session->on_disconnect();
        } else {
            handle.set_disconnect_callback([session] { session->on_disconnect(); });
            if (handle.is_closed()) session->on_disconnect();
        }
    } catch (...) {
        scheduler->withdraw(session->job, CancelReason::client_disconnect);
        session->job->release_completion_sentinel();
        std::shared_ptr<JobKeepalive> released;
        {
            std::lock_guard lk(session->session_mu);
            session->finished = true;
            released = session->release_resources_locked();
        }
        released.reset();
        if (!handle.is_closed()) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, protocol, 500, "internal error", err_headers);
        }
    }
}

}  // namespace seppia::serve
