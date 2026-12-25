#include "serve/chat.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

double elapsed_s(Clock::duration d) noexcept { return std::chrono::duration<double>(d).count(); }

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

void feed_job_batch(JobBatch& batch, Job& job, text::StreamParser& parser, Metrics& metrics,
                    std::optional<Clock::time_point>& first_token_at,
                    std::optional<Clock::time_point>& last_token_at,
                    std::vector<TokenLogprob>& lp_rows, std::vector<text::Delta>& deltas,
                    std::optional<std::string>& failure, int& failure_status) {
    std::size_t lp_idx = 0;
    deltas.clear();
    for (const int32_t tok : batch.tokens) {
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
    if (batch.failure.has_value()) {
        failure = std::move(batch.failure);
        failure_status = batch.failure_status;
    }
    if (parser.finished() || batch.end) parser.finish(deltas);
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
    if (!router.has_model(target_out)) {
        if (allow_fallback_single && router.catalog_size() == 1) {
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

std::shared_ptr<std::atomic<uint8_t>> attach_disconnect_cancel(AsyncResponseHandle& handle) {
    auto cancel_reason = std::make_shared<std::atomic<uint8_t>>(0);
    handle.set_disconnect_callback([cancel_reason] {
        uint8_t expected = 0;
        cancel_reason->compare_exchange_strong(
            expected, static_cast<uint8_t>(CancelReason::client_disconnect),
            std::memory_order_acq_rel, std::memory_order_acquire);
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

struct ChatService::ActiveGuard {
    ChatService* svc = nullptr;
    explicit ActiveGuard(ChatService* s) noexcept : svc(s) {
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

struct ChatService::JobKeepalive {
    ModelLease lease;
    std::shared_ptr<ActiveGuard> active_guard;
    ChatService* svc = nullptr;
    std::string job_id;

    JobKeepalive(ModelLease lease_in, std::shared_ptr<ActiveGuard> guard_in,
                 ChatService* svc_in, std::string job_id_in) noexcept
        : lease(std::move(lease_in)),
          active_guard(std::move(guard_in)),
          svc(svc_in),
          job_id(std::move(job_id_in)) {}

    JobKeepalive(const JobKeepalive&) = delete;
    JobKeepalive& operator=(const JobKeepalive&) = delete;

    ~JobKeepalive() noexcept {
        if (svc && !job_id.empty()) svc->unregister_job_protocol(job_id);
    }
};

struct ChatService::SwapPool {
    explicit SwapPool(int num_threads) {
        const int n = std::max(1, num_threads);
        threads.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { worker(); });
    }
    ~SwapPool() noexcept { stop(); }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard lk(mu);
            if (stopping) return;
            tasks.push_back(std::move(fn));
        }
        cv.notify_one();
    }

    void stop() noexcept {
        {
            std::lock_guard lk(mu);
            if (stopping) return;
            stopping = true;
            tasks.clear();
        }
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
                fn = std::move(tasks.front());
                tasks.pop_front();
            }
            try {
                if (fn) fn();
            } catch (const std::exception& e) {
                if (!log::is_zdr()) log::error(std::string("swap worker error: ") + e.what());
            } catch (...) {
                if (!log::is_zdr()) log::error("swap worker error: unknown exception");
            }
        }
    }

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> tasks;
    bool stopping = false;
    std::vector<std::thread> threads;
};

ChatService::ChatService(ModelRouter& router, Metrics& metrics, ServerOptions options,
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
          swap_pool_(std::make_unique<SwapPool>(4)) {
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

ChatService::~ChatService() { close(); }

void ChatService::close() noexcept {
    image_cache_.set_enabled(false);
    if (swap_pool_) swap_pool_->stop();
}

void ChatService::wait_drained(double timeout_s) noexcept {
    if (timeout_s <= 0.0) return;
    std::unique_lock lk(drain_mu_);
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(timeout_s));
    drain_cv_.wait_until(lk, deadline, [&] {
        return active_requests_.load(std::memory_order_acquire) <= 0;
    });
}

int ChatService::max_model_len() const noexcept {
    const auto snap = router_.find(default_model_id_);
    if (snap.has_value() && snap->max_model_len > 0) return snap->max_model_len;
    return max_model_len_override_;
}

void ChatService::register_job_protocol(const std::string& job_id, ApiProtocol protocol) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_[job_id] = std::string(protocol_name(protocol));
}

void ChatService::unregister_job_protocol(const std::string& job_id) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_.erase(job_id);
}

std::string ChatService::protocol_for_job(std::string_view job_id) const {
    std::lock_guard lk(job_proto_mu_);
    const auto it = job_protocols_.find(std::string(job_id));
    return it == job_protocols_.end() ? std::string() : it->second;
}

void ChatService::record_completed(const Job& job, std::string_view model_id, ApiProtocol protocol,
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
            job, model_id, protocol_name(protocol), stats, output_tokens, e2e_s, ttft_s, spec_rate,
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

Json ChatService::model_card(const ModelSnapshot& snap) const {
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

Json ChatService::models_list_json() const {
    Json arr = Json::array();
    for (const ModelSnapshot& snap : router_.list()) arr.push_back(model_card(snap));
    return Json{{"object", "list"}, {"data", std::move(arr)}};
}

std::optional<Json> ChatService::model_card_by_id(std::string_view id) const {
    const auto snap = router_.find(id);
    if (!snap.has_value()) return std::nullopt;
    return model_card(*snap);
}

Json ChatService::health_json(bool is_ready, bool is_draining) const {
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

Json ChatService::live_stats_json() const {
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

void ChatService::handle_count_tokens(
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
    auto active_guard = std::make_shared<ActiveGuard>(this);
    auto run = [this, chat_body = std::move(chat_body), target_model = std::move(target_model),
                handle = std::move(handle), base_headers = std::move(base_headers),
                tenant_ns = tenant.ns, active_guard = std::move(active_guard)]() mutable {
        if (handle.is_closed()) return;
        auto cancel_reason = attach_disconnect_cancel(handle);
        auto acq = router_.acquire(target_model, CancelToken{cancel_reason.get()});
        if (!acq.status.ok()) {
            if (handle.is_closed()) return;
            const auto rm = map_router_err(acq.status.error);
            metrics_.record_rejection(rm.status, rm.reason);
            if (rm.status == 503) base_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, ApiProtocol::anthropic_messages, rm.status,
                                acq.status.detail, std::move(base_headers));
            return;
        }
        if (handle.is_closed()) return;
        try {
            ImageOptions img_opts = effective_image_options(image_options_, *acq.lease->engine);
            img_opts.allow_remote_urls = img_opts.allow_remote_urls && !zdr_;
            const ParseOptions opts{
                .structured_outputs = structured_outputs_,
                .check_room = false,
                .default_effort = default_effort_,
                .cancel = CancelToken{cancel_reason.get()},
                .image_cache = zdr_ ? nullptr : &image_cache_,
                .tenant_ns = tenant_ns,
            };
            const ChatRequest parsed = parse_request(
                chat_body, acq.lease->fmt, acq.lease->max_model_len, acq.lease->sampling_defaults,
                img_opts, opts);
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
        }
    };
    if (router_.is_ready(target_model)) run();
    else swap_pool_->submit(std::move(run));
}

bool ChatService::validate_protocol_cheap(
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

void ChatService::handle_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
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

    auto active_guard = std::make_shared<ActiveGuard>(this);
    if (router_.is_ready(target_model)) {
        execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                         std::move(base_headers), presented_api_key, std::move(body),
                         std::move(target_model), std::move(active_guard));
    } else {
        std::string api_key_copy(presented_api_key);
        swap_pool_->submit([this, req = std::move(req), handle = std::move(handle), protocol,
                            req_id = std::move(req_id), trace,
                            base_headers = std::move(base_headers),
                            api_key_copy = std::move(api_key_copy), body = std::move(body),
                            target_model = std::move(target_model),
                            active_guard = std::move(active_guard)]() mutable {
            if (handle.is_closed()) return;
            execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                             std::move(base_headers), api_key_copy, std::move(body),
                             std::move(target_model), std::move(active_guard));
        });
    }
}

bool ChatService::parse_protocol_request(
    const ModelLease& lease, ApiProtocol protocol, const Json& body, CancelToken cancel,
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
    }
    return false;
}

void ChatService::execute_protocol(HttpRequest req, AsyncResponseHandle handle,
                                   ApiProtocol protocol, std::string req_id, TraceContext trace,
                                   std::vector<std::pair<std::string, std::string>> base_headers,
                                   std::string_view presented_api_key, Json body,
                                   std::string target_model,
                                   std::shared_ptr<ActiveGuard> active_guard) {
    log::ScopedContext lctx(
        log::LogContext{req_id, trace_id_hex(trace), span_id_hex(trace), target_model});

    if (handle.is_closed()) return;
    auto cancel_reason = attach_disconnect_cancel(handle);
    const CancelToken cancel{cancel_reason.get()};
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
    if (handle.is_closed()) return;

    const tier::TenantKey tenant = derive_tenant_key(req.header("X-Seppia-Cache-Namespace"),
                                                     presented_api_key, cache_isolation_);
    ChatRequest parsed;
    if (!parse_protocol_request(acq.lease, protocol, body, cancel, tenant.ns, handle, base_headers,
                                parsed)) {
        return;
    }
    if (handle.is_closed()) return;

    if (parsed.want_logprobs && !acq.lease->engine->supports_logprobs()) {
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
            base_headers.emplace_back("Retry-After", std::to_string(std::max(1, adm.retry_after_s)));
            send_protocol_error(handle, protocol, 429, "rate limit exceeded",
                                std::move(base_headers));
            return;
        }
    }
    if (handle.is_closed()) return;

    const std::string prefix_hash =
        compute_prefix_hash_hex(acq.lease->model_id, tenant.ns, parsed.prompt_ids);
    base_headers.emplace_back("X-Seppia-Prefix-Hash", prefix_hash);
    launch_session(std::move(acq.lease), std::move(parsed), protocol, std::move(handle),
                   std::move(req_id), trace, prefix_hash, tenant, std::move(base_headers),
                   std::move(active_guard));
}

struct ChatService::JobSession {
    enum class DeliveryMode : uint8_t {
        sync = 0,
        sse = 1,
    };

    DeliveryMode mode = DeliveryMode::sync;
    std::shared_ptr<JobKeepalive> keepalive;
    ChatService* svc = nullptr;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::shared_ptr<Job> job;
    text::StreamParser parser;
    AsyncResponseHandle handle;
    std::vector<std::pair<std::string, std::string>> base_headers;
    std::string echo_prefix;
    std::string suffix;
    StringSseSink sink;
    std::unique_ptr<SseWriter> writer;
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

    std::mutex sync_mu;
    std::mutex session_mu;
    bool sync_running = false;
    bool sync_pending = false;

    JobSession(DeliveryMode m, std::shared_ptr<JobKeepalive> ka, ChatService* s, ApiProtocol p,
               std::shared_ptr<Job> j, text::StreamParser tp, AsyncResponseHandle h,
               std::vector<std::pair<std::string, std::string>> hdrs)
        : mode(m),
          keepalive(std::move(ka)),
          svc(s),
          protocol(p),
          job(std::move(j)),
          parser(std::move(tp)),
          handle(std::move(h)),
          base_headers(std::move(hdrs)) {}

    bool is_slow_loris_cancel() const noexcept {
        return failure.has_value() && *failure == "slow_loris_cancel";
    }

    void drain_batch_locked(bool emit_sse) {
        if (emit_sse && !prefill_notified && job->prefill_done()) {
            prefill_notified = true;
            const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
            writer->on_prefill_ready(job->reused_tokens(), created);
        }
        if (JobBatch batch = job->try_take(); !batch.empty()) {
            feed_job_batch(batch, *job, parser, svc->metrics_, first_token_at, last_token_at,
                           lp_rows, deltas, failure, failure_status);
            if (emit_sse && !deltas.empty()) {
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
        }
    }

    bool finish_sse_locked(const GenerateStats& stats) {
        finished = true;
        const std::string& model_id = keepalive->lease->model_id;
        log::ScopedContext lctx(
            log::LogContext{job->request_id, job->trace_id, job->span_id, model_id});
        log_completion(*job, parser.num_tokens(), parser.finish_reason(), first_token_at,
                       svc->zdr_);
        const int out_tok = parser.num_tokens();
        if (is_slow_loris_cancel() || job->cancel_reason() == CancelReason::client_disconnect) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            sink.target = nullptr;
            return false;
        }
        if (job->cancel_reason() == CancelReason::admin_cancel) {
            if (!recorded) {
                GenerateStats cstats = stats;
                cstats.finish = FinishReason::cancelled;
                svc->record_completed(*job, model_id, protocol, cstats, out_tok, first_token_at,
                                      "cancelled");
                recorded = true;
            }
            writer->fail("request cancelled by admin", out_tok, 503);
        } else if (failure.has_value()) {
            const int status = (failure_status == 400) ? 400 : 500;
            const RejectReason reason =
                status == 400 ? RejectReason::bad_request : RejectReason::internal_error;
            svc->metrics_.record_rejection(status, reason);
            writer->fail(svc->zdr_ ? log::sanitize_error_for_log(*failure) : *failure, out_tok,
                         status);
            recorded = true;
        } else {
            if (!lp_rows.empty()) {
                writer->push_logprobs(lp_rows);
                lp_rows.clear();
            }
            if (!recorded) {
                svc->record_completed(*job, model_id, protocol, stats, out_tok, first_token_at,
                                      parser.finish_reason());
                recorded = true;
            }
            const int created = has_explicit_cache_control ? stats.cache_created_tokens : 0;
            writer->finish(parser.finish_reason(), parser.stop_sequence(), out_tok,
                           stats.reused_tokens, parser.reasoning_tokens(), created);
        }
        sink.target = nullptr;
        return false;
    }

    bool pump_sse(std::string& out) {
        std::lock_guard lk(session_mu);
        if (finished) return false;
        sink.target = &out;
        if (!initial_frames.empty()) {
            out.append(initial_frames);
            initial_frames.clear();
            initial_frames.shrink_to_fit();
        }
        drain_batch_locked(true);
        if (parser.finish_reason().has_value()) {
            if (const auto stats = job->try_stats(); stats.has_value()) {
                return finish_sse_locked(*stats);
            }
        }
        sink.target = nullptr;
        return true;
    }

    void drain_sync_once() {
        std::optional<HttpResponse> response_to_send;
        bool should_withdraw = false;
        {
            std::lock_guard lk(session_mu);
            if (finished) return;
            if (handle.is_closed()) {
                finished = true;
                should_withdraw = true;
                if (!recorded) {
                    recorded = true;
                    GenerateStats cstats = job->try_stats().value_or(GenerateStats{
                        .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
                        .reused_tokens = job->reused_tokens(),
                        .cache_created_tokens = job->cache_created_tokens(),
                        .finish = FinishReason::cancelled,
                    });
                    cstats.finish = FinishReason::cancelled;
                    svc->record_completed(*job, keepalive->lease->model_id, protocol, cstats,
                                          parser.num_tokens(), first_token_at, "cancelled");
                }
            } else {
                drain_batch_locked(false);
                if (parser.finish_reason().has_value()) {
                    if (const auto stats = job->try_stats(); stats.has_value()) {
                        finished = true;
                        const std::string& model_id = keepalive->lease->model_id;
                        const int out_tok = parser.num_tokens();
                        log::ScopedContext lctx(log::LogContext{
                            job->request_id, job->trace_id, job->span_id, model_id});
                        log_completion(*job, out_tok, parser.finish_reason(), first_token_at,
                                       svc->zdr_);
                        if (is_slow_loris_cancel() ||
                            job->cancel_reason() == CancelReason::client_disconnect) {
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
                        } else if (job->cancel_reason() == CancelReason::admin_cancel) {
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
                            response_to_send = make_json_response(503, body, std::move(base_headers));
                        } else if (failure.has_value()) {
                            const int st = (failure_status == 400) ? 400 : 500;
                            const RejectReason rr =
                                st == 400 ? RejectReason::bad_request : RejectReason::internal_error;
                            svc->metrics_.record_rejection(st, rr);
                            recorded = true;
                            response_to_send = make_json_response(
                                st,
                                protocol_error_body(
                                    protocol, st,
                                    svc->zdr_ ? log::sanitize_error_for_log(*failure) : *failure),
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
                            const Json body_json = protocol_completion_json(
                                protocol, job->id, static_cast<int64_t>(std::time(nullptr)),
                                model_id, result, input_tokens, out_tok, stats->reused_tokens,
                                want_logprobs ? &lp_rows : nullptr,
                                &keepalive->lease->fmt.tokenizer(), created_tok, echo_prefix,
                                suffix);
                            response_to_send =
                                make_json_response(200, body_json, std::move(base_headers));
                        }
                    }
                }
            }
        }
        if (should_withdraw && keepalive && keepalive->lease && keepalive->lease->scheduler) {
            keepalive->lease->scheduler->withdraw(job, CancelReason::client_disconnect);
        }
        if (response_to_send.has_value()) {
            handle.send(std::move(*response_to_send));
        }
    }

    void run_sync_drain() {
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
            if (!self->handle.post_work([self] { self->run_sync_drain(); })) {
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
        if (keepalive && keepalive->lease && keepalive->lease->scheduler) {
            keepalive->lease->scheduler->withdraw(job, CancelReason::client_disconnect);
        }
        std::lock_guard lk(session_mu);
        const bool was_finished = finished;
        finished = true;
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
            svc->record_completed(*job, keepalive->lease->model_id, protocol, cstats,
                                  parser.num_tokens(), first_token_at, "cancelled");
        }
        if (!was_finished && !svc->zdr_) {
            log::ScopedContext lctx(log::LogContext{
                job->request_id, job->trace_id, job->span_id, keepalive->lease->model_id});
            char fields[192];
            std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                          job->id.c_str(), parser.num_tokens());
            log::emit("cancel", fields);
        }
    }
};

void ChatService::launch_session(
    ModelLease lease, ChatRequest request, ApiProtocol protocol, AsyncResponseHandle handle,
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
        .model_id = lease->model_id,
        .cache_prompt = request.cache_prompt,
    };
    auto job = std::make_shared<Job>(std::move(spec));
    register_job_protocol(job->id, protocol);

    auto keepalive = std::make_shared<JobKeepalive>(
        std::move(lease), std::move(active_guard), this, job->id);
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
        session->writer = make_sse_writer(
            protocol, session->sink, session->job->id, static_cast<int64_t>(std::time(nullptr)),
            keepalive->lease->model_id, static_cast<int>(session->job->prompt_ids.size()),
            request.include_usage,
            session->want_logprobs ? &keepalive->lease->fmt.tokenizer() : nullptr,
            session->echo_prefix, session->suffix);
        session->sink.target = nullptr;
    }

    if (!keepalive->lease->scheduler->submit(session->job)) {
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
    const SchedulerStats qst = keepalive->lease->scheduler->stats();
    metrics_.set_running(keepalive->lease->model_id, qst.running);
    metrics_.set_waiting(keepalive->lease->model_id, qst.waiting);

    if (mode == JobSession::DeliveryMode::sse) {
        SseStreamHandler sse;
        sse.headers = std::move(base_headers);
        sse.pump = [session](std::string& out) { return session->pump_sse(out); };
        sse.on_disconnect = [session] { session->on_disconnect(); };
        handle.start_sse(std::move(sse));
        session->job->set_wake_callback([handle] { handle.wake_sse(); });
        if (handle.is_closed()) session->on_disconnect();
    } else {
        handle.set_disconnect_callback([session] { session->on_disconnect(); });
        std::weak_ptr<JobSession> weak_session(session);
        session->job->set_wake_callback([weak_session = std::move(weak_session)] {
            if (auto s = weak_session.lock()) JobSession::schedule_sync_drain(s);
        });
        if (handle.is_closed()) session->on_disconnect();
    }
}

}  // namespace seppia::serve
