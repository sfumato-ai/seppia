#include "serve/chat.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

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
    if (const auto it = body.find("messages"); it != body.end()) {
        visit_remote_https_image_urls(*it, [&](const Json&) {
            found = true;
            return false;
        });
    }
    return found;
}

bool prefetch_remote_images_before_pin(Json& body, const ImageOptions& opts, CancelToken cancel,
                                       std::string& error_out) {
    const std::size_t max_imgs = static_cast<std::size_t>(std::max(1, opts.max_images));
    std::vector<Json*> targets;
    if (const auto it = body.find("messages"); it != body.end()) {
        collect_remote_https_urls(*it, targets, max_imgs + 1);
    }
    if (targets.empty() || targets.size() > max_imgs) return true;

    const auto deadline =
        Clock::now() + std::chrono::milliseconds(std::max(1, opts.fetch_total_timeout_ms));
    for (Json* slot : targets) {
        std::vector<uint8_t> body_bytes;
        if (!fetch_remote_image_bytes(slot->get_ref<const std::string&>(), deadline, cancel,
                                      body_bytes, error_out)) {
            return false;
        }
        *slot = "data:application/octet-stream;base64," + encode_base64(body_bytes);
    }
    return true;
}

}  // namespace

ImageOptions effective_image_options(const ImageOptions& base, const Engine& engine) {
    ImageOptions opts = base;
    opts.enabled = opts.enabled && engine.has_vision();
    if (!opts.enabled) return opts;
    const vision::GridSpec grid = engine.vision_grid();
    opts.limits.grid = grid;
    if (!engine.supports_sliced_vision()) {
        const int chunk_cap = engine.live_stats().prefill_chunk_tokens;
        if (chunk_cap > 0) {
            opts.limits.max_tokens = std::min(opts.limits.max_tokens, chunk_cap);
        }
    }
    return opts;
}

namespace {

void feed_job_batch(engine::JobBatch& batch, std::size_t& tok_idx, std::size_t& lp_idx,
                    std::size_t max_tokens, engine::Job& job, text::StreamParser& parser, Metrics& metrics,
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
        batch = engine::JobBatch{};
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
        batch = engine::JobBatch{};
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

void send_protocol_error(const AsyncResponseHandle& handle, ApiProtocol protocol, int status,
                         std::string_view message,
                         std::vector<std::pair<std::string, std::string>> headers,
                         const std::optional<std::string>& param = std::nullopt,
                         bool close_conn = false) {
    HttpResponse response = make_json_response(
        status, protocol_error_body(protocol, status, message, param), std::move(headers));
    response.close_connection = close_conn;
    handle.send(std::move(response));
}

std::optional<std::string> parse_model_field(const Json& body, std::string& err) {
    const Json* m = find_non_null(body, "model");
    if (m == nullptr) return std::nullopt;
    if (!m->is_string()) {
        err = "'model' must be a string";
        return std::nullopt;
    }
    return m->get<std::string>();
}

void log_completion(const engine::Job& job, int output_tokens, const std::optional<std::string>& finish,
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

bool pick_target_model(const ModelRouter& router, const Json& body, bool allow_fallback_single,
                          std::string& target_out, int& status_out, RejectReason& reason_out,
                          std::string& err_out) {
    std::string model_err;
    const std::optional<std::string> requested = parse_model_field(body, model_err);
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

void trigger_cancel_reason(const std::shared_ptr<std::atomic<uint8_t>>& cancel_reason,
                           CancelReason reason) noexcept {
    if (!cancel_reason) return;
    CancelToken::request(*cancel_reason, reason);
}

std::shared_ptr<std::atomic<uint8_t>> attach_disconnect_cancel(
    AsyncResponseHandle& handle, OnDisconnect::NotifyFn on_disconnect = nullptr,
    std::weak_ptr<void> notify_ctx = {}) {
    auto cancel_reason = std::make_shared<std::atomic<uint8_t>>(0);
    handle.set_disconnect(OnDisconnect{
        .cancel_reason = cancel_reason,
        .notify = on_disconnect,
        .notify_ctx = std::move(notify_ctx),
    });
    return cancel_reason;
}

}  // namespace

bool is_multi_model_vision_enabled(std::span<const ModelSpec> specs,
                                   MultiModelVisionInput input) noexcept {
    if (input.explicit_vision_off) return false;
    if (input.use_preset || input.initial_has_vision) return true;
    for (const ModelSpec& spec : specs) {
        const auto& options = spec.engine_options;
        if (options.overrides.vision_preference == gpu::VisionPreference::off) continue;
        const bool has_vision_path =
            options.vision_path.has_value() && !options.vision_path->empty();
        if (specs.size() > 1 || has_vision_path ||
            options.overrides.vision_preference != gpu::VisionPreference::auto_pick) {
            return true;
        }
    }
    return false;
}

struct Chat::ActivePin {
    Chat* chat = nullptr;
    RequestPin drain_pin;
    explicit ActivePin(Chat* chat_in, RequestPin pin = {}) noexcept
        : chat(chat_in), drain_pin(std::move(pin)) {
        if (chat) chat->active_requests_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ActivePin() noexcept {
        if (chat) {
            const int remaining = chat->active_requests_.fetch_sub(1, std::memory_order_acq_rel) - 1;
            if (remaining <= 0) chat->wake_drain_waiters();
        }
        drain_pin.release();
    }
    ActivePin(const ActivePin&) = delete;
    ActivePin& operator=(const ActivePin&) = delete;
};

struct Chat::JobKeepalive {
    ModelPin pin;
    std::shared_ptr<ActivePin> active_pin;
    Chat* chat = nullptr;
    std::string job_id;

    JobKeepalive(ModelPin pin_in, std::shared_ptr<ActivePin> active_pin_in, Chat* chat_in,
                 std::string job_id_in, ApiProtocol protocol)
        : pin(std::move(pin_in)),
          active_pin(std::move(active_pin_in)),
          chat(chat_in),
          job_id(std::move(job_id_in)) {
        if (chat && !job_id.empty()) chat->register_job_protocol(job_id, protocol);
    }

    JobKeepalive(const JobKeepalive&) = delete;
    JobKeepalive& operator=(const JobKeepalive&) = delete;

    ~JobKeepalive() noexcept {
        if (chat && !job_id.empty()) chat->unregister_job_protocol(job_id);
    }
};

struct Chat::PendingCall {
    HttpRequest request;
    AsyncResponseHandle handle;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::string request_id;
    Trace trace{};
    std::vector<std::pair<std::string, std::string>> base_headers;
    std::string presented_api_key;
    Json body;
    CacheBreakpointPlan cache_plan{};
    std::string target_model;
    bool count_tokens_only = false;
    std::shared_ptr<ActivePin> active_pin;
};

struct Chat::PendingSwapEntry {
    Chat* chat = nullptr;
    std::string request_id;
    std::string trace_id;
    std::string model_id;
    std::string protocol;
    Clock::time_point submitted_at = Clock::now();
    std::shared_ptr<std::atomic<uint8_t>> cancel_reason;
    TaskPool* pool = nullptr;
    uint64_t task_id = 0;
    AsyncResponseHandle handle;
    ApiProtocol api_protocol = ApiProtocol::chat_completions;
    std::vector<std::pair<std::string, std::string>> headers;
    bool tracked = false;
};

Chat::Chat(ModelRouter& router, Metrics& metrics, ServerOptions options,
           StatsHistory* stats_history, RateLimit* rate_limit)
    : router_(router),
      metrics_(metrics),
      stats_history_(stats_history),
      rate_limit_(rate_limit),
      default_model_id_(options.model_id.empty() ? router.default_model_id()
                                                 : std::move(options.model_id)),
      max_model_len_override_(options.max_model_len),
      sampling_defaults_(std::move(options.sampling)),
      image_options_(options.images),
      structured_outputs_(options.structured_outputs),
      default_effort_(normalize_default_effort(options.default_effort)),
      thinking_max_tokens_(options.thinking_max_tokens),
      thinking_answer_reserve_tokens_(options.thinking_answer_reserve_tokens),
      thinking_loop_ngram_tokens_(options.thinking_loop_ngram_tokens),
      thinking_close_note_(std::move(options.thinking_close_note)),
      thinking_loop_note_(std::move(options.thinking_loop_note)),
      cache_isolation_(options.cache_isolation),
      caches_(Zdr::make(options.zdr), ImageCacheConfig{.enabled = !options.zdr}, &router,
              stats_history),
      swap_pool_(std::make_unique<TaskPool>(
          4, "swap",
          std::max<std::size_t>(k_max_swap_queue,
                                static_cast<std::size_t>(std::max(1, options.max_queue)) * 4))),
      sync_drain_pool_(std::make_unique<TaskPool>(2, "sync drain")),
      media_pool_(std::make_unique<TaskPool>(4, "media fetch", k_max_media_queue)) {
    if (thinking_max_tokens_ < 0) {
        throw std::invalid_argument("thinking_max_tokens must be >= 0");
    }
    if (thinking_answer_reserve_tokens_ < 0) {
        throw std::invalid_argument("thinking_answer_reserve_tokens must be >= 0");
    }
    if (thinking_loop_ngram_tokens_ != 0 &&
        (thinking_loop_ngram_tokens_ < text::limits::k_min_thinking_loop_ngram_tokens ||
         thinking_loop_ngram_tokens_ > text::limits::k_max_thinking_loop_ngram_tokens)) {
        throw std::invalid_argument("thinking_loop_ngram_tokens must be 0 or in [8, 128]");
    }
    for (const ModelSnapshot& snap : router_.list()) metrics_.register_model(snap.id);
}

Chat::~Chat() { close(); }

bool Chat::try_cancel_queued_swap(const std::shared_ptr<PendingSwapEntry>& entry,
                                  CancelReason reason) noexcept {
    if (!entry || entry->pool == nullptr || entry->task_id == 0) return false;
    if (!entry->pool->cancel_queued(entry->task_id)) return false;
    if (entry->tracked) unregister_pending_swap(entry);
    try {
        send_cancelled_if_open(entry->handle, entry->api_protocol, reason, entry->headers);
    } catch (...) {
    }
    return true;
}

void Chat::cancel_all_pending(CancelReason reason) noexcept {
    std::vector<std::shared_ptr<PendingSwapEntry>> entries;
    {
        std::lock_guard lk(pending_mu_);
        entries = pending_swaps_;
    }
    for (const auto& entry : entries) {
        if (!entry) continue;
        trigger_cancel_reason(entry->cancel_reason, reason);
        (void)try_cancel_queued_swap(entry, reason);
    }
    wake_drain_waiters();
}

void Chat::stop_pools() noexcept {
    if (media_pool_) media_pool_->stop();
    if (swap_pool_) swap_pool_->stop();
    if (sync_drain_pool_) sync_drain_pool_->stop();
}

void Chat::close() noexcept {
    caches_.disable();
    cancel_all_pending(CancelReason::shutdown);
    stop_pools();
    std::vector<std::shared_ptr<PendingSwapEntry>> dropped_entries;
    {
        std::lock_guard lk(pending_mu_);
        dropped_entries.swap(pending_swaps_);
    }
    dropped_entries.clear();
}

void Chat::wake_drain_waiters() noexcept {
    std::lock_guard lk(drain_mu_);
    drain_cv_.notify_all();
}

void Chat::wait_drained(double timeout_s, const std::atomic<bool>* abort_wait) noexcept {
    if (timeout_s <= 0.0 || !std::isfinite(timeout_s)) return;
    std::unique_lock lk(drain_mu_);
    const auto deadline = Clock::now() + clamp_timeout_duration(timeout_s);
    drain_cv_.wait_until(lk, deadline, [&] {
        return active_requests_.load(std::memory_order_acquire) <= 0 ||
               (abort_wait != nullptr && abort_wait->load(std::memory_order_acquire));
    });
}

int Chat::max_model_len() const noexcept {
    const auto snap = router_.find(default_model_id_);
    if (snap.has_value() && snap->max_model_len > 0) return snap->max_model_len;
    return max_model_len_override_;
}

void Chat::register_job_protocol(const std::string& job_id, ApiProtocol protocol) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_[job_id] = std::string(protocol_name(protocol));
}

void Chat::unregister_job_protocol(const std::string& job_id) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_.erase(job_id);
}

void Chat::register_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry) {
    if (!entry) return;
    std::lock_guard lk(pending_mu_);
    pending_swaps_.push_back(entry);
}

void Chat::unregister_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry) noexcept {
    if (!entry) return;
    std::lock_guard lk(pending_mu_);
    pending_swaps_.erase(std::remove(pending_swaps_.begin(), pending_swaps_.end(), entry),
                         pending_swaps_.end());
}

std::vector<engine::JobSnapshot> Chat::pending_requests() const {
    std::vector<std::shared_ptr<PendingSwapEntry>> snap;
    {
        std::lock_guard lk(pending_mu_);
        snap = pending_swaps_;
    }
    const auto now = Clock::now();
    std::vector<engine::JobSnapshot> out;
    out.reserve(snap.size());
    for (const auto& e : snap) {
        if (!e) continue;
        engine::JobSnapshot js{};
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

bool Chat::cancel_pending(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::shared_ptr<PendingSwapEntry> match;
    {
        std::lock_guard lk(pending_mu_);
        for (const auto& entry : pending_swaps_) {
            if (entry && entry->request_id == id) {
                match = entry;
                break;
            }
        }
    }
    if (!match) return false;
    trigger_cancel_reason(match->cancel_reason, reason);
    (void)try_cancel_queued_swap(match, reason);
    return true;
}

std::string Chat::protocol_for_job(std::string_view job_id) const {
    {
        std::lock_guard lock(job_proto_mu_);
        const auto it = job_protocols_.find(job_id);
        if (it != job_protocols_.end()) return it->second;
    }
    std::lock_guard lock(pending_mu_);
    for (const auto& entry : pending_swaps_) {
        if (entry && entry->request_id == job_id) return entry->protocol;
    }
    return {};
}

void Chat::record_completed(const engine::Job& job, std::string_view model_id, ApiProtocol protocol,
                            const GenerateStats& stats, int output_tokens,
                            const std::optional<Clock::time_point>& first_token_at,
                            const std::optional<std::string>& finish_str) {
    const double e2e_s = std::max(0.0, elapsed_s(Clock::now() - job.submitted_at));
    metrics_.observe_queue_wait(stats.queue_wait_s);
    metrics_.observe_e2e(e2e_s);
    if (output_tokens > 1 && stats.decode_s > 0.0) {
        metrics_.observe_tpot(stats.decode_s / static_cast<double>(output_tokens - 1));
    }
    const int input_tokens = static_cast<int>(job.prompt_ids.size());
    metrics_.record_tokens(model_id, input_tokens, stats.reused_tokens, output_tokens, stats.reuse,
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
    if (rate_limit_ && output_tokens > 0) rate_limit_->charge_completion(output_tokens);

    if (stats_history_) {
        const double ttft_s = first_token_at.has_value()
                                  ? std::max(0.0, elapsed_s(*first_token_at - job.submitted_at))
                                  : stats.ttft_s;
        caches_.record_request(make_request_record(
            job, model_id, protocol_name(protocol), stats, output_tokens, e2e_s, ttft_s, spec_rate,
            finish_str));
    }
}

void Chat::reject(const AsyncResponseHandle& handle, ApiProtocol protocol, int status,
                  RejectReason reason, std::string_view message,
                  std::vector<std::pair<std::string, std::string>> headers,
                  const std::optional<std::string>& param,
                  std::string_view retry_after) {
    metrics_.record_rejection(reason);
    if (!retry_after.empty()) headers.emplace_back("Retry-After", std::string(retry_after));
    send_protocol_error(handle, protocol, status, message, std::move(headers), param);
}

void Chat::send_cancelled_if_open(
    const AsyncResponseHandle& handle, ApiProtocol protocol, CancelReason reason,
    std::vector<std::pair<std::string, std::string>> headers) {
    if (handle.is_closed() || reason == CancelReason::none ||
        reason == CancelReason::client_disconnect) {
        return;
    }
    if (reason == CancelReason::admin_cancel) {
        Json body = protocol == ApiProtocol::anthropic_messages
                        ? anthropic_error_body(503, "request cancelled by admin")
                        : Json{{"error",
                                {{"message", "request cancelled by admin"},
                                 {"type", "server_error"},
                                 {"param", nullptr},
                                 {"code", "request_cancelled"}}}};
        handle.send(make_json_response(503, body, std::move(headers)));
        return;
    }
    const bool is_timeout = (reason == CancelReason::timeout);
    reject(handle, protocol, is_timeout ? 504 : 503,
           is_timeout ? RejectReason::server_busy : RejectReason::draining,
           is_timeout ? "request timed out" : "server is shutting down", std::move(headers));
}

void Chat::send_caught_request_error(
    ApiProtocol protocol, const AsyncResponseHandle& handle,
    std::vector<std::pair<std::string, std::string>> base_headers,
    std::optional<std::string> grammar_param) {
    try {
        throw;
    } catch (const RequestCancelled&) {
        return;
    } catch (const BadRequest& e) {
        reject(handle, protocol, e.status, RejectReason::bad_request,
               caches_.zdr().redact_error(e.what()), std::move(base_headers), e.param);
    } catch (const text::ChatError& e) {
        reject(handle, protocol, 400, RejectReason::bad_request,
               caches_.zdr().redact_error(e.what()), std::move(base_headers), e.param);
    } catch (const text::GrammarError& e) {
        reject(handle, protocol, 400, RejectReason::bad_request,
               caches_.zdr().redact_error(e.what()), std::move(base_headers),
               std::move(grammar_param));
    } catch (const std::invalid_argument& e) {
        reject(handle, protocol, 400, RejectReason::bad_request,
               caches_.zdr().redact_error(e.what()), std::move(base_headers));
    } catch (const std::exception& e) {
        if (caches_.zdr().allows_telemetry_payload()) {
            log::error(std::string("completions error: ") + e.what());
        }
        reject(handle, protocol, 500, RejectReason::internal_error,
               caches_.zdr().redact_internal("internal error: ", e.what()),
               std::move(base_headers));
    } catch (...) {
        reject(handle, protocol, 500, RejectReason::internal_error, "internal error",
               std::move(base_headers));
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

Json Chat::model_card(const ModelSnapshot& snapshot) const {
    return Json{
        {"id", snapshot.id},
        {"object", "model"},
        {"created", snapshot.created},
        {"owned_by", "seppia"},
        {"state", std::string(name_of(snapshot.phase))},
        {"max_model_len", snapshot.max_model_len},
        {"input_modalities",
         (image_options_.enabled && snapshot.has_vision) ? Json::array({"text", "image"})
                                                         : Json::array({"text"})},
        {"sampling_defaults", sampling_defaults_json(snapshot.sampling_defaults)},
    };
}

Json Chat::models_list_json() const {
    Json list = Json::array();
    for (const ModelSnapshot& snapshot : router_.list()) list.push_back(model_card(snapshot));
    return Json{{"object", "list"}, {"data", std::move(list)}};
}

std::optional<Json> Chat::model_card_by_id(std::string_view id) const {
    const auto snapshot = router_.find(id);
    if (!snapshot.has_value()) return std::nullopt;
    return model_card(*snapshot);
}

Json Chat::health_json(bool is_ready, bool is_draining) const {
    int waiting = 0;
    int running = 0;
    int max_queue = 0;
    for (const ModelSnapshot& snapshot : router_.list()) {
        if (snapshot.phase == ModelPhase::ready) {
            waiting += snapshot.queue.waiting;
            running += snapshot.queue.running;
            max_queue = std::max(max_queue, snapshot.queue.max_queue);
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

Json Chat::live_stats_json() const {
    Json out;
    bool found = false;
    int fallback_device = -1;
    for (const ModelSnapshot& snapshot : router_.list()) {
        if (fallback_device < 0 && !snapshot.device_indices.empty()) {
            fallback_device = snapshot.device_indices[0];
        }
        if (snapshot.phase == ModelPhase::ready && snapshot.live.has_value()) {
            LiveStats live = *snapshot.live;
            if (!snapshot.id.empty()) live.model_id = snapshot.id;
            if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = snapshot.max_model_len;
            if (live.memory_map.tiers.empty()) {
                if (auto mm = router_.memory_map(snapshot.id)) live.memory_map = std::move(*mm);
            }
            const int device_index = snapshot.device_indices.empty() ? 0 : snapshot.device_indices[0];
            out = stats_json(live, snapshot.queue, nullptr, device_index);
            out["sampling_defaults"] = sampling_defaults_json(snapshot.sampling_defaults);
            found = true;
            break;
        }
    }
    if (!found) {
        out = stats_json(LiveStats{.model_id = default_model_id_}, engine::SchedulerStats{}, nullptr,
                         fallback_device < 0 ? 0 : fallback_device);
        out["sampling_defaults"] = sampling_defaults_json(sampling_defaults_);
    }
    if (caches_.zdr().allows_telemetry_payload()) {
        const ImageCacheStats img_stats = caches_.image_cache().stats();
        out["image_cache"] = Json{
            {"enabled", caches_.image_cache().is_enabled()},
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

void Chat::submit_count_tokens(HttpRequest request, AsyncResponseHandle handle,
                               std::vector<std::pair<std::string, std::string>> base_headers,
                               std::string_view presented_api_key, RequestPin drain_pin) {
    dispatch(std::move(request), std::move(handle), ApiProtocol::anthropic_messages, {}, Trace{},
             std::move(base_headers), presented_api_key, true, std::move(drain_pin));
}

void Chat::submit(HttpRequest request, AsyncResponseHandle handle, ApiProtocol protocol,
                  std::string request_id, Trace trace,
                  std::vector<std::pair<std::string, std::string>> base_headers,
                  std::string_view presented_api_key, RequestPin drain_pin) {
    dispatch(std::move(request), std::move(handle), protocol, std::move(request_id), trace,
             std::move(base_headers), presented_api_key, false, std::move(drain_pin));
}

void Chat::enqueue_work(TaskPool& pool, std::string_view busy_message, bool prefetch_media,
                        PendingCall call) {
    const uint64_t task_id = pool.alloc_id();
    auto entry = std::make_shared<PendingSwapEntry>();
    entry->request_id = call.request_id;
    entry->trace_id = trace_id_hex(call.trace);
    entry->model_id = call.target_model;
    entry->protocol = std::string(protocol_name(call.protocol));
    entry->pool = &pool;
    entry->task_id = task_id;
    entry->chat = this;
    entry->handle = call.handle;
    entry->api_protocol = call.protocol;
    entry->headers = call.base_headers;
    entry->tracked = !call.count_tokens_only;
    auto on_swap_disconnect = [](const std::shared_ptr<void>& ctx) noexcept {
        auto locked = std::static_pointer_cast<PendingSwapEntry>(ctx);
        if (locked && locked->chat != nullptr) {
            try {
                (void)locked->chat->try_cancel_queued_swap(locked, CancelReason::client_disconnect);
            } catch (...) {
            }
        }
    };
    entry->cancel_reason = attach_disconnect_cancel(call.handle, on_swap_disconnect, entry);
    if (!call.count_tokens_only) register_pending_swap(entry);

    const AsyncResponseHandle fail_handle = call.handle;
    const ApiProtocol fail_protocol = call.protocol;
    const bool fail_untrack = !call.count_tokens_only;
    auto fail_headers = call.base_headers;
    const bool submitted = pool.submit(
        task_id, [this, prefetch_media, call = std::move(call), entry]() mutable {
            struct PendingScope {
                Chat* chat;
                std::shared_ptr<PendingSwapEntry> entry;
                bool active;
                ~PendingScope() noexcept {
                    if (active) chat->unregister_pending_swap(entry);
                }
            } unreg{this, entry, !call.count_tokens_only};
            const CancelToken cancel{entry->cancel_reason.get()};
            if (call.handle.is_closed()) return;
            if (cancel.is_requested()) {
                send_cancelled_if_open(call.handle, call.protocol, cancel.cancel_reason(),
                                       std::move(call.base_headers));
                return;
            }
            if (prefetch_media) {
                const auto snapshot = router_.find(call.target_model);
                const bool skip_fetch = snapshot.has_value() &&
                                        snapshot->phase == ModelPhase::ready &&
                                        !snapshot->has_vision;
                if (!skip_fetch) {
                    std::string fetch_error;
                    if (!prefetch_remote_images_before_pin(call.body, image_options_, cancel,
                                                           fetch_error)) {
                        if (call.handle.is_closed()) return;
                        if (cancel.is_requested()) {
                            send_cancelled_if_open(call.handle, call.protocol,
                                                   cancel.cancel_reason(),
                                                   std::move(call.base_headers));
                            return;
                        }
                        reject(call.handle, call.protocol, 400, RejectReason::bad_request,
                               fetch_error, std::move(call.base_headers), "messages");
                        return;
                    }
                }
            }
            run_request(std::move(call), ModelPin{}, entry->cancel_reason);
        });
    if (!submitted) {
        if (fail_untrack) unregister_pending_swap(entry);
        reject(fail_handle, fail_protocol, 503, RejectReason::server_busy, busy_message,
               std::move(fail_headers), std::nullopt, "1");
    }
}

void Chat::dispatch(HttpRequest request, AsyncResponseHandle handle, ApiProtocol protocol,
                    std::string request_id, Trace trace,
                    std::vector<std::pair<std::string, std::string>> base_headers,
                    std::string_view presented_api_key, bool count_tokens_only,
                    RequestPin drain_pin) {
    Json raw_body;
    std::string parse_error;
    if (!parse_json_object(request.body, false, caches_.is_zdr(), raw_body, parse_error)) {
        if (!count_tokens_only && caches_.zdr().allows_telemetry_payload()) {
            log::warn("chat bad JSON: " + parse_error);
        }
        reject(handle, protocol, 400, RejectReason::bad_request, parse_error,
               std::move(base_headers));
        return;
    }
    request.body.clear();
    request.body.shrink_to_fit();

    std::string target_model;
    int status = 0;
    RejectReason reject_reason = RejectReason::bad_request;
    std::string model_error;
    if (!pick_target_model(router_, raw_body, true, target_model, status, reject_reason,
                              model_error)) {
        reject(handle, protocol, status, reject_reason, model_error, std::move(base_headers),
               "model");
        return;
    }

    CacheBreakpointPlan cache_plan{};
    Json work_body;
    try {
        if (protocol == ApiProtocol::legacy_completions) {
            validate_completions_body_cheap(raw_body);
            work_body = std::move(raw_body);
        } else if (protocol == ApiProtocol::anthropic_messages) {
            work_body = anthropic_to_chat_body(raw_body, !count_tokens_only,
                                               count_tokens_only ? nullptr : &cache_plan);
            validate_chat_body_cheap(work_body, structured_outputs_);
        } else if (protocol == ApiProtocol::openai_responses) {
            work_body = responses_to_chat_body(raw_body);
            validate_chat_body_cheap(work_body, structured_outputs_);
        } else {
            validate_chat_body_cheap(raw_body, structured_outputs_);
            work_body = std::move(raw_body);
        }
    } catch (...) {
        send_caught_request_error(protocol, handle, std::move(base_headers));
        return;
    }

    if (rate_limit_) {
        const RateLimit::Check adm = rate_limit_->try_admit_rpm();
        if (adm.status != LimitStatus::ok) {
            reject(handle, protocol, 429, RejectReason::rate_limit, "rate limit exceeded",
                   std::move(base_headers), std::nullopt,
                   std::to_string(std::max(1, adm.retry_after_s)));
            return;
        }
    }
    if (handle.is_closed()) return;

    const bool needs_remote_fetch = image_options_.enabled && image_options_.allow_remote_urls &&
                                    caches_.zdr().allows_remote_fetch() &&
                                    protocol != ApiProtocol::legacy_completions &&
                                    has_remote_https_image_url(work_body);

    PendingCall call{
        .request = std::move(request),
        .handle = std::move(handle),
        .protocol = protocol,
        .request_id = std::move(request_id),
        .trace = trace,
        .base_headers = std::move(base_headers),
        .presented_api_key = std::string(presented_api_key),
        .body = std::move(work_body),
        .cache_plan = cache_plan,
        .target_model = std::move(target_model),
        .count_tokens_only = count_tokens_only,
        .active_pin = std::make_shared<ActivePin>(this, std::move(drain_pin)),
    };

    if (needs_remote_fetch) {
        enqueue_work(*media_pool_, "server busy: media fetch queue is full", true, std::move(call));
        return;
    }

    ModelAcquire ready_acq = router_.try_acquire_ready(call.target_model);
    if (ready_acq.status.ok()) {
        run_request(std::move(call), std::move(ready_acq.pin));
        return;
    }
    if (ready_acq.status.error != RouterError::busy) {
        const auto mapped = map_router_err(ready_acq.status.error);
        reject(call.handle, call.protocol, mapped.status, mapped.reason, ready_acq.status.detail,
               std::move(call.base_headers), std::nullopt, mapped.status == 503 ? "1" : "");
        return;
    }

    const std::string_view busy_message =
        call.count_tokens_only ? "server busy: swap queue is full"
                               : "server busy: model swap queue is full";
    enqueue_work(*swap_pool_, busy_message, false, std::move(call));
}

bool Chat::parse_protocol_request(const ModelPin& pin, PendingCall& call, CancelToken cancel,
                                  uint64_t tenant_ns, ChatRequest& parsed) {
    try {
        if (call.protocol == ApiProtocol::legacy_completions) {
            parsed = parse_completions_request(call.body, pin->fmt, pin->max_model_len,
                                               pin->sampling_defaults,
                                               pin->engine->supports_prompt_logprobs());
            return true;
        }
        ImageOptions img_opts = effective_image_options(image_options_, *pin->engine);
        img_opts.allow_remote_urls =
            img_opts.allow_remote_urls && caches_.zdr().allows_remote_fetch();
        const ParseOptions opts{
            .structured_outputs = structured_outputs_,
            .check_room = !call.count_tokens_only,
            .cache_plan = (!call.count_tokens_only &&
                           (call.cache_plan.count > 0 || call.cache_plan.has_tools_breakpoint))
                              ? &call.cache_plan
                              : nullptr,
            .default_effort = default_effort_,
            .cancel = cancel,
            .image_cache = caches_.image_cache_for_request(),
            .tenant_ns = tenant_ns,
            .cache_prompt_allowed = caches_.zdr().allows_cache(),
        };
        parsed = parse_request(call.body, pin->fmt, pin->max_model_len, pin->sampling_defaults,
                               img_opts, opts);

        if (cancel.is_requested()) {
            send_cancelled_if_open(call.handle, call.protocol, cancel.cancel_reason(),
                                   std::move(call.base_headers));
            return false;
        }
        if (call.count_tokens_only) return true;

        std::shared_ptr<TokenConstraint> inner;
        if (parsed.response_format.is_constrained()) {
            inner = pin->grammar.create_constraint(parsed.response_format, parsed.prefill_ids);
            caches_.suppress_grammar_if_zdr(pin->grammar);
        } else if (parsed.tool_choice.is_constrained()) {
            inner = pin->grammar.create_tool_constraint(
                parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                parsed.enable_thinking, parsed.prefill_ids);
            caches_.suppress_grammar_if_zdr(pin->grammar);
        }
        const bool has_tools = parsed.tools.is_array() && !parsed.tools.empty() &&
                               parsed.tool_choice.kind != text::ToolChoiceKind::none;
        const int budget = effective_thinking_budget(
            parsed.max_new_tokens, parsed.thinking_budget_tokens,
            thinking_answer_reserve_tokens_, has_tools, thinking_max_tokens_);
        if (parsed.enable_thinking && (budget > 0 || thinking_loop_ngram_tokens_ > 0)) {
            const text::ThinkingBudget guard{
                .budget_tokens = budget,
                .loop_ngram_tokens = thinking_loop_ngram_tokens_,
                .max_new_tokens = parsed.max_new_tokens,
                .close_note = thinking_close_note_,
                .loop_note = thinking_loop_note_,
            };
            parsed.sampling.constraint =
                pin->grammar.wrap_thinking_budget(guard, parsed.prefill_ids, std::move(inner));
        } else {
            parsed.sampling.constraint = std::move(inner);
        }
        return true;
    } catch (...) {
        const std::string grammar_param =
            parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_caught_request_error(call.protocol, call.handle, std::move(call.base_headers),
                                  grammar_param);
        return false;
    }
}

void Chat::run_request(PendingCall call, ModelPin pre_acquired_pin,
                       std::shared_ptr<std::atomic<uint8_t>> existing_cancel) {
    const std::string trace_id = call.count_tokens_only ? std::string{} : trace_id_hex(call.trace);
    const std::string span_id = call.count_tokens_only ? std::string{} : span_id_hex(call.trace);
    log::Scope lctx(
        log::Fields{call.request_id, trace_id, span_id, call.target_model});

    const auto error_headers = call.base_headers;
    try {
        if (call.handle.is_closed()) return;
        auto cancel_reason =
            existing_cancel ? std::move(existing_cancel) : attach_disconnect_cancel(call.handle);
        const CancelToken cancel{cancel_reason.get()};
        auto check_cancelled = [&]() -> bool {
            if (call.handle.is_closed()) return true;
            if (!cancel.is_requested()) return false;
            send_cancelled_if_open(call.handle, call.protocol, cancel.cancel_reason(),
                                   std::move(call.base_headers));
            return true;
        };
        if (check_cancelled()) return;

        ModelPin pin = std::move(pre_acquired_pin);
        if (!pin) {
            ModelAcquire acq = router_.acquire(call.target_model, cancel);
            if (!acq.status.ok()) {
                if (check_cancelled()) return;
                const auto mapped = map_router_err(acq.status.error);
                reject(call.handle, call.protocol, mapped.status, mapped.reason, acq.status.detail,
                       std::move(call.base_headers), std::nullopt, mapped.status == 503 ? "1" : "");
                return;
            }
            pin = std::move(acq.pin);
        }
        if (check_cancelled()) return;

        const tier::TenantKey tenant = caches_.derive_tenant(
            call.request.header("X-Seppia-Cache-Namespace"), call.presented_api_key,
            cache_isolation_);
        ChatRequest parsed;
        if (!parse_protocol_request(pin, call, cancel, tenant.ns, parsed)) {
            return;
        }
        if (check_cancelled()) return;
        if (call.count_tokens_only) {
            call.handle.send(make_json_response(
                200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}},
                std::move(call.base_headers)));
            return;
        }

        if (parsed.want_logprobs && !pin->engine->supports_logprobs()) {
            reject(call.handle, call.protocol, 400, RejectReason::bad_request,
                   "'logprobs' is not supported by this model", std::move(call.base_headers),
                   "logprobs");
            return;
        }
        if (rate_limit_) {
            const RateLimit::Check adm =
                rate_limit_->try_admit_tpm(static_cast<int>(parsed.prompt_ids.size()));
            if (adm.status == LimitStatus::exceeds_tpm_limit) {
                reject(call.handle, call.protocol, 400, RejectReason::bad_request,
                       "prompt token count exceeds configured tpm_limit",
                       std::move(call.base_headers));
                return;
            }
            if (adm.status == LimitStatus::rate_limited) {
                reject(call.handle, call.protocol, 429, RejectReason::rate_limit,
                       "rate limit exceeded", std::move(call.base_headers), std::nullopt,
                       std::to_string(std::max(1, adm.retry_after_s)));
                return;
            }
        }
        if (check_cancelled()) return;

        const std::string prefix_hash = compute_prefix_hash_hex(
            pin->model_id, tenant.ns, parsed.prompt_ids, pin->model_hash, pin->edit_hash);
        call.base_headers.emplace_back("X-Seppia-Prefix-Hash", prefix_hash);
        start_session(std::move(pin), std::move(parsed), call.protocol, call.handle,
                      std::move(call.request_id), call.trace, prefix_hash, tenant,
                      std::move(call.base_headers), std::move(call.active_pin));
    } catch (const std::exception& e) {
        if (!call.handle.is_closed()) {
            if (caches_.zdr().allows_telemetry_payload()) {
                log::error(std::string("run_request error: ") + e.what());
            }
            reject(call.handle, call.protocol, 500, RejectReason::internal_error,
                   caches_.zdr().redact_internal("internal error: ", e.what()), error_headers);
        }
    } catch (...) {
        if (!call.handle.is_closed()) {
            reject(call.handle, call.protocol, 500, RejectReason::internal_error, "internal error",
                   error_headers);
        }
    }
}

struct Chat::JobSession final : SseStream {
    enum class DeliveryMode : uint8_t {
        sync = 0,
        sse = 1,
    };

    DeliveryMode mode = DeliveryMode::sync;
    std::shared_ptr<JobKeepalive> keepalive;
    Chat* chat = nullptr;
    const std::string model_id;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::shared_ptr<engine::Job> job;
    text::StreamParser parser;
    AsyncResponseHandle handle;
    std::vector<std::pair<std::string, std::string>> base_headers;
    std::string echo_prefix;
    std::string suffix;
    std::optional<SseWriter> writer;
    engine::JobBatch pending_batch;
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

    JobSession(DeliveryMode m, std::shared_ptr<JobKeepalive> keepalive_in, Chat* chat_in,
               ApiProtocol p, std::shared_ptr<engine::Job> j, text::StreamParser tp,
               AsyncResponseHandle h, std::vector<std::pair<std::string, std::string>> headers)
        : mode(m),
          keepalive(std::move(keepalive_in)),
          chat(chat_in),
          model_id(keepalive && keepalive->pin ? keepalive->pin->model_id : std::string{}),
          protocol(p),
          job(std::move(j)),
          parser(std::move(tp)),
          handle(std::move(h)),
          base_headers(std::move(headers)) {}

    bool is_slow_loris_cancel() const noexcept {
        return failure.has_value() && *failure == "slow_loris_cancel";
    }

    int effective_output_tokens() const noexcept {
        return std::max(parser.num_tokens(), job->generated_tokens());
    }

    std::shared_ptr<JobKeepalive> clear_resources_locked() noexcept {
        pending_batch = engine::JobBatch{};
        pending_tok_idx = 0;
        pending_lp_idx = 0;
        writer.reset();
        return std::move(keepalive);
    }

    bool is_terminal_locked() const noexcept {
        return parser.finish_reason().has_value() || batch_ended || failure.has_value() ||
               is_abort_cancel(job->cancel_reason());
    }

    void drain_batch_locked(std::string* sse_out) {
        const bool emit_sse = (sse_out != nullptr);
        if (emit_sse && !prefill_notified && job->prefill_done() && writer) {
            prefill_notified = true;
            const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
            writer->on_prefill_ready(*sse_out, job->reused_tokens(), created);
        }
        const std::size_t max_tokens =
            emit_sse ? k_max_sse_tokens_per_pump : std::numeric_limits<std::size_t>::max();
        for (;;) {
            if (pending_batch.empty()) {
                pending_batch = job->try_take();
                pending_tok_idx = 0;
                pending_lp_idx = 0;
            }
            if (pending_batch.empty()) break;
            feed_job_batch(pending_batch, pending_tok_idx, pending_lp_idx, max_tokens, *job, parser,
                           chat->metrics_, first_token_at, last_token_at, lp_rows, deltas, failure,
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
                    writer->write_delta(*sse_out, delta, n);
                }
            }
            if (is_terminal_locked()) break;
            if (emit_sse && !sse_out->empty()) break;
        }
    }

    struct TerminalOutcome {
        bool ok = true;
        bool abort_close = false;
        bool is_admin_cancel = false;
        int status = 200;
        int out_tokens = 0;
        std::string message;
    };

    GenerateStats fallback_cancel_stats() const noexcept {
        return job->try_stats().value_or(GenerateStats{
            .prompt_tokens = static_cast<int>(job->prompt_ids.size()),
            .reused_tokens = job->reused_tokens(),
            .cache_created_tokens = job->cache_created_tokens(),
            .finish = FinishReason::cancelled,
        });
    }

    void record_once_locked(const GenerateStats& stats, int output_tokens,
                            const std::optional<std::string>& finish_str) {
        if (recorded) return;
        chat->record_completed(*job, model_id, protocol, stats, output_tokens, first_token_at,
                               finish_str);
        recorded = true;
    }

    TerminalOutcome classify_terminal_locked(const GenerateStats& stats) {
        const CancelReason cancel_reason = job->cancel_reason();
        const bool is_abort =
            is_slow_loris_cancel() || is_abort_cancel(cancel_reason) || failure.has_value();
        const int output_tokens = is_abort ? effective_output_tokens() : parser.num_tokens();
        log::Scope lctx(
            log::Fields{job->request_id, job->trace_id, job->span_id, model_id});
        log_completion(*job, output_tokens, parser.finish_reason(), first_token_at, chat->is_zdr());

        auto record_cancel = [&] {
            GenerateStats cancel_stats = stats;
            cancel_stats.finish = FinishReason::cancelled;
            record_once_locked(cancel_stats, output_tokens, "cancelled");
        };
        if (is_slow_loris_cancel() || cancel_reason == CancelReason::client_disconnect) {
            record_cancel();
            return TerminalOutcome{false, true, false, 503, output_tokens, "client disconnected"};
        }
        if (cancel_reason == CancelReason::shutdown) {
            record_cancel();
            chat->metrics_.record_rejection(RejectReason::draining);
            return TerminalOutcome{false, false, false, 503, output_tokens,
                                   "server is shutting down"};
        }
        if (cancel_reason == CancelReason::timeout) {
            record_cancel();
            chat->metrics_.record_rejection(RejectReason::server_busy);
            return TerminalOutcome{false, false, false, 504, output_tokens, "request timed out"};
        }
        if (cancel_reason == CancelReason::admin_cancel) {
            record_cancel();
            return TerminalOutcome{false, false, true, 503, output_tokens,
                                   "request cancelled by admin"};
        }
        if (failure.has_value()) {
            const int status_code = (failure_status == 400) ? 400 : 500;
            chat->metrics_.record_rejection(
                status_code == 400 ? RejectReason::bad_request : RejectReason::internal_error);
            record_once_locked(stats, output_tokens, "error");
            return TerminalOutcome{false, false, false, status_code, output_tokens,
                                   chat->caches_.zdr().redact_error(*failure)};
        }
        record_once_locked(stats, output_tokens, parser.finish_reason());
        return TerminalOutcome{true, false, false, 200, output_tokens, {}};
    }

    void abort_on_exception_locked(std::string* sse_out, std::string_view raw_message,
                                   bool record_500, std::shared_ptr<engine::Scheduler>& scheduler_out,
                                   std::shared_ptr<JobKeepalive>& keepalive_out) {
        finished = true;
        job->cancel(CancelReason::client_disconnect);
        if (keepalive && keepalive->pin) scheduler_out = keepalive->pin->scheduler;
        if (record_500) chat->metrics_.record_rejection(RejectReason::internal_error);
        record_once_locked(fallback_cancel_stats(), effective_output_tokens(), "error");
        if (sse_out && writer) {
            try {
                writer->fail(*sse_out, chat->caches_.zdr().redact_internal("", raw_message),
                             effective_output_tokens(), 500);
            } catch (...) {
            }
        }
        keepalive_out = clear_resources_locked();
    }

    PumpStatus finish_sse_locked(std::string& out, const GenerateStats& stats,
                                 std::shared_ptr<JobKeepalive>& released_keepalive) {
        finished = true;
        const TerminalOutcome outcome = classify_terminal_locked(stats);
        PumpStatus status_out = PumpStatus::eof_clean;
        if (!outcome.ok) {
            if (outcome.abort_close) {
                status_out = PumpStatus::abort_close;
            } else if (writer) {
                writer->fail(out, outcome.message, outcome.out_tokens, outcome.status);
            }
        } else {
            if (!lp_rows.empty() && writer) {
                writer->push_logprobs(lp_rows);
                lp_rows.clear();
            }
            const int created = has_explicit_cache_control ? stats.cache_created_tokens : 0;
            if (writer) {
                writer->finish(out, parser.finish_reason(), parser.stop_sequence(),
                               outcome.out_tokens, stats.reused_tokens, parser.reasoning_tokens(),
                               created);
            }
        }
        released_keepalive = clear_resources_locked();
        return status_out;
    }

    bool check_stall() override {
        if (!job->try_stats().has_value()) return false;
        return is_abort_cancel(job->cancel_reason());
    }

    PumpStatus pump(std::string& out) override {
        wake_pending.store(false, std::memory_order_seq_cst);
        std::shared_ptr<JobKeepalive> released_keepalive;
        std::shared_ptr<engine::Scheduler> scheduler_to_withdraw;
        PumpStatus result = PumpStatus::more;
        {
            std::lock_guard lock(session_mu);
            if (finished) return PumpStatus::eof_clean;
            try {
                if (!initial_frames.empty()) {
                    out.append(initial_frames);
                    initial_frames.clear();
                    initial_frames.shrink_to_fit();
                }
                drain_batch_locked(&out);
                if (is_terminal_locked()) {
                    if (const auto stats = job->try_stats(); stats.has_value()) {
                        result = finish_sse_locked(out, *stats, released_keepalive);
                    }
                }
            } catch (const std::exception& e) {
                if (chat->caches_.zdr().allows_telemetry_payload()) {
                    log::error(std::string("pump_sse error: ") + e.what());
                }
                abort_on_exception_locked(&out, e.what(), false, scheduler_to_withdraw,
                                          released_keepalive);
                result = PumpStatus::abort_close;
            } catch (...) {
                abort_on_exception_locked(&out, "internal error", false, scheduler_to_withdraw,
                                          released_keepalive);
                result = PumpStatus::abort_close;
            }
        }
        if (scheduler_to_withdraw) {
            scheduler_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            scheduler_to_withdraw.reset();
        }
        released_keepalive.reset();
        return result;
    }

    void drain_sync_once() {
        std::optional<HttpResponse> response_to_send;
        std::shared_ptr<JobKeepalive> released_keepalive;
        std::shared_ptr<engine::Scheduler> scheduler_to_withdraw;
        {
            std::lock_guard lock(session_mu);
            if (finished) return;
            try {
                if (handle.is_closed()) {
                    finished = true;
                    if (keepalive && keepalive->pin) {
                        scheduler_to_withdraw = keepalive->pin->scheduler;
                    }
                    GenerateStats cancel_stats = fallback_cancel_stats();
                    cancel_stats.finish = FinishReason::cancelled;
                    record_once_locked(cancel_stats, effective_output_tokens(), "cancelled");
                    released_keepalive = clear_resources_locked();
                } else {
                    drain_batch_locked(nullptr);
                    if (is_terminal_locked()) {
                        if (const auto stats = job->try_stats(); stats.has_value()) {
                            finished = true;
                            const TerminalOutcome out = classify_terminal_locked(*stats);
                            if (!out.ok) {
                                Json error_json =
                                    (out.is_admin_cancel &&
                                     protocol != ApiProtocol::anthropic_messages)
                                        ? Json{{"error",
                                                {{"message", out.message},
                                                 {"type", "server_error"},
                                                 {"param", nullptr},
                                                 {"code", "request_cancelled"}}}}
                                        : protocol_error_body(protocol, out.status, out.message);
                                response_to_send = make_json_response(
                                    out.status, error_json, std::move(base_headers));
                            } else {
                                const text::Completion result = parser.result();
                                const int input_tokens = static_cast<int>(job->prompt_ids.size());
                                const int created_tokens =
                                    has_explicit_cache_control ? stats->cache_created_tokens : 0;
                                const text::Tokenizer* tokenizer =
                                    (keepalive && keepalive->pin)
                                        ? &keepalive->pin->fmt.tokenizer()
                                        : nullptr;
                                const Json body_json = protocol_completion_json(
                                    protocol, job->id, static_cast<int64_t>(std::time(nullptr)),
                                    model_id, result, input_tokens, out.out_tokens,
                                    stats->reused_tokens, want_logprobs ? &lp_rows : nullptr,
                                    tokenizer, created_tokens, echo_prefix, suffix);
                                response_to_send =
                                    make_json_response(200, body_json, std::move(base_headers));
                            }
                            released_keepalive = clear_resources_locked();
                        }
                    }
                }
            } catch (const std::exception& e) {
                abort_on_exception_locked(nullptr, e.what(), true, scheduler_to_withdraw,
                                          released_keepalive);
                if (!handle.is_closed()) {
                    response_to_send = make_json_response(
                        500,
                        protocol_error_body(protocol, 500,
                                            chat->caches_.zdr().redact_internal("", e.what())),
                        std::move(base_headers));
                }
            } catch (...) {
                abort_on_exception_locked(nullptr, "internal error", true, scheduler_to_withdraw,
                                          released_keepalive);
                if (!handle.is_closed()) {
                    response_to_send = make_json_response(
                        500, protocol_error_body(protocol, 500, "internal error"),
                        std::move(base_headers));
                }
            }
        }
        if (scheduler_to_withdraw) {
            scheduler_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            scheduler_to_withdraw.reset();
        }
        if (response_to_send.has_value()) {
            handle.send(std::move(*response_to_send));
        }
        released_keepalive.reset();
    }

    void run_sync_drain() {
        struct RunningReset {
            JobSession& self;
            bool cleared = false;
            ~RunningReset() noexcept {
                if (cleared) return;
                std::lock_guard lock(self.sync_mu);
                self.sync_running = false;
                self.sync_pending = false;
            }
        } reset_scope{*this};

        for (;;) {
            drain_sync_once();
            std::lock_guard lock(sync_mu);
            bool done = false;
            {
                std::lock_guard session_lock(session_mu);
                done = finished;
            }
            if (done || !sync_pending) {
                sync_running = false;
                sync_pending = false;
                reset_scope.cleared = true;
                return;
            }
            sync_pending = false;
        }
    }

    static void schedule_sync_drain(const std::shared_ptr<JobSession>& self) noexcept {
        {
            std::lock_guard lock(self->sync_mu);
            if (self->sync_running) {
                self->sync_pending = true;
                return;
            }
            self->sync_running = true;
        }
        try {
            if (!self->chat->sync_drain_pool_ ||
                !self->chat->sync_drain_pool_->submit([self] { self->run_sync_drain(); })) {
                std::lock_guard lock(self->sync_mu);
                self->sync_running = false;
            }
        } catch (...) {
            std::lock_guard lock(self->sync_mu);
            self->sync_running = false;
        }
    }

    void on_disconnect() override {
        job->cancel(CancelReason::client_disconnect);
        std::shared_ptr<JobKeepalive> released_keepalive;
        std::shared_ptr<engine::Scheduler> scheduler_to_withdraw;
        {
            std::lock_guard lock(session_mu);
            if (keepalive && keepalive->pin) scheduler_to_withdraw = keepalive->pin->scheduler;
            const bool was_finished = finished;
            finished = true;
            const int output_tokens = effective_output_tokens();
            if (!recorded) {
                recorded = true;
                GenerateStats cancel_stats{};
                if (auto st = job->try_stats()) {
                    cancel_stats = *st;
                } else {
                    cancel_stats.prompt_tokens = static_cast<int>(job->prompt_ids.size());
                    cancel_stats.reused_tokens = job->reused_tokens();
                    cancel_stats.cache_created_tokens = job->cache_created_tokens();
                }
                cancel_stats.finish = FinishReason::cancelled;
                chat->record_completed(*job, model_id, protocol, cancel_stats, output_tokens,
                                       first_token_at, "cancelled");
            }
            if (!was_finished && !chat->is_zdr()) {
                log::Scope lctx(
                    log::Fields{job->request_id, job->trace_id, job->span_id, model_id});
                char fields[192];
                std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                              job->id.c_str(), output_tokens);
                log::emit("cancel", fields);
            }
            released_keepalive = clear_resources_locked();
        }
        if (scheduler_to_withdraw) {
            scheduler_to_withdraw->withdraw(job, CancelReason::client_disconnect);
            scheduler_to_withdraw.reset();
        }
        released_keepalive.reset();
    }
};

void Chat::start_session(ModelPin pin, ChatRequest request, ApiProtocol protocol,
                         AsyncResponseHandle handle, std::string request_id, Trace trace,
                         std::string prefix_hash, tier::TenantKey tenant,
                         std::vector<std::pair<std::string, std::string>> base_headers,
                         std::shared_ptr<ActivePin> active_pin) {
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
            ? pin->fmt.parser({}, std::move(stream_opts))
            : pin->fmt.parser(request.prefill_ids, std::move(stream_opts));

    engine::JobSpec spec{
        .prompt_ids = std::move(request.prompt_ids),
        .images = std::move(request.images),
        .checkpoint_splits = request.checkpoint_splits,
        .checkpoint_split_count = request.checkpoint_split_count,
        .tenant_ns = tenant.ns,
        .cache_parkable = tenant.parkable && !caches_.is_zdr(),
        .max_new_tokens = request.max_new_tokens,
        .sampling = request.sampling,
        .request_id = std::move(request_id),
        .prefix_hash_hex = std::move(prefix_hash),
        .trace_id = trace_id_hex(trace),
        .span_id = span_id_hex(trace),
        .model_id = pin->model_id,
        .cache_prompt = caches_.allow_prompt_cache(request.cache_prompt),
    };
    auto job = std::make_shared<engine::Job>(std::move(spec));

    const auto error_headers = base_headers;
    auto keepalive = std::make_shared<JobKeepalive>(
        std::move(pin), std::move(active_pin), this, job->id, protocol);
    job->set_completion_sentinel(keepalive);

    const auto mode =
        request.stream ? JobSession::DeliveryMode::sse : JobSession::DeliveryMode::sync;
    auto session = std::make_shared<JobSession>(
        mode, keepalive, this, protocol, job, std::move(parser), handle,
        request.stream ? std::vector<std::pair<std::string, std::string>>{}
                       : std::move(base_headers));
    session->want_logprobs = request.want_logprobs;
    session->has_explicit_cache_control = request.has_explicit_cache_control;
    session->echo_prefix = std::move(request.echo_prefix);
    session->suffix = std::move(request.suffix);

    if (handle.is_closed()) {
        job->release_completion_sentinel();
        return;
    }

    if (mode == JobSession::DeliveryMode::sse) {
        session->writer.emplace(
            protocol, session->initial_frames, session->job->id,
            static_cast<int64_t>(std::time(nullptr)), keepalive->pin->model_id,
            static_cast<int>(session->job->prompt_ids.size()), request.include_usage,
            session->want_logprobs ? &keepalive->pin->fmt.tokenizer() : nullptr,
            session->echo_prefix, session->suffix);
    }

    if (mode == JobSession::DeliveryMode::sync) {
        try {
            handle.set_disconnect(OnDisconnect{.stream = session});
        } catch (...) {
            job->release_completion_sentinel();
            std::shared_ptr<JobKeepalive> released;
            {
                std::lock_guard lock(session->session_mu);
                session->finished = true;
                session->recorded = true;
                released = session->clear_resources_locked();
            }
            released.reset();
            if (!handle.is_closed()) {
                metrics_.record_rejection(RejectReason::internal_error);
                send_protocol_error(handle, protocol, 500, "internal error", error_headers);
            }
            return;
        }
        if (handle.is_closed()) {
            job->release_completion_sentinel();
            std::shared_ptr<JobKeepalive> released;
            {
                std::lock_guard lock(session->session_mu);
                session->finished = true;
                session->recorded = true;
                released = session->clear_resources_locked();
            }
            released.reset();
            return;
        }
        auto wake_sync = [](const std::shared_ptr<void>& ctx) noexcept {
            JobSession::schedule_sync_drain(std::static_pointer_cast<JobSession>(ctx));
        };
        session->job->set_wake(wake_sync, session);
    }

    std::shared_ptr<engine::Scheduler> scheduler = keepalive->pin->scheduler;
    if (!scheduler || !scheduler->submit(session->job)) {
        session->job->clear_wake();
        job->release_completion_sentinel();
        if (mode == JobSession::DeliveryMode::sync) {
            std::shared_ptr<JobKeepalive> released;
            {
                std::lock_guard lock(session->session_mu);
                session->finished = true;
                session->recorded = true;
                released = session->clear_resources_locked();
            }
            released.reset();
        }
        metrics_.record_rejection(RejectReason::server_busy);
        if (mode == JobSession::DeliveryMode::sync) {
            auto busy_headers = error_headers;
            busy_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                                std::move(busy_headers));
        } else {
            base_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                                std::move(base_headers));
        }
        return;
    }
    const engine::SchedulerStats queue_stats = scheduler->stats();
    metrics_.set_running(session->model_id, queue_stats.running);
    metrics_.set_waiting(session->model_id, queue_stats.waiting);

    try {
        if (mode == JobSession::DeliveryMode::sse) {
            handle.start_sse(session, std::move(base_headers));
            auto wake_sse = [](const std::shared_ptr<void>& ctx) noexcept {
                auto s = std::static_pointer_cast<JobSession>(ctx);
                if (s->job->try_stats().has_value()) {
                    if (!s->terminal_wake_sent.exchange(true, std::memory_order_acq_rel)) {
                        s->handle.wake_sse();
                    }
                } else if (!s->wake_pending.exchange(true, std::memory_order_seq_cst)) {
                    s->handle.wake_sse();
                }
            };
            session->job->set_wake(wake_sse, session);
            if (handle.is_closed()) session->on_disconnect();
        } else {
            if (handle.is_closed()) session->on_disconnect();
        }
    } catch (...) {
        scheduler->withdraw(session->job, CancelReason::client_disconnect);
        session->job->release_completion_sentinel();
        std::shared_ptr<JobKeepalive> released;
        {
            std::lock_guard lock(session->session_mu);
            session->finished = true;
            released = session->clear_resources_locked();
        }
        released.reset();
        if (!handle.is_closed()) {
            metrics_.record_rejection(RejectReason::internal_error);
            send_protocol_error(handle, protocol, 500, "internal error", error_headers);
        }
    }
}

}  // namespace seppia::serve
