#include "serve/chat.h"

#include "core/log.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <iterator>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_poll_interval = std::chrono::milliseconds(50);
constexpr auto k_heartbeat_interval = std::chrono::seconds(5);
constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";

struct ClientDisconnected final : std::exception {
    const char* what() const noexcept override { return "client disconnected"; }
};

class SseTransport final : public SseSink {
  public:
    SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled)
        : sink_(sink), cancelled_(cancelled), last_write_(Clock::now()) {}

    void write(std::string_view payload) override {
        if (cancelled_.load(std::memory_order_acquire) || !sink_.write(payload.data(), payload.size())) {
            cancelled_.store(true, std::memory_order_release);
            throw ClientDisconnected{};
        }
        last_write_ = Clock::now();
    }

    bool poll() {
        if (cancelled_.load(std::memory_order_acquire)) return true;
        if (sink_.is_writable && !sink_.is_writable()) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        const Clock::time_point now = Clock::now();
        if (now - last_write_ < k_heartbeat_interval) return false;
        if (!sink_.write(k_heartbeat_comment.data(), k_heartbeat_comment.size())) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        last_write_ = now;
        return false;
    }

  private:
    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    Clock::time_point last_write_;
};

void send_protocol_error(httplib::Response& res, ApiProtocol protocol, int status,
                         std::string_view message,
                         const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, protocol_error_body(protocol, status, message, param));
}

bool parse_json_body(const httplib::Request& req, httplib::Response& res, ApiProtocol protocol,
                     Json& out) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_protocol_error(res, protocol, 411, "Content-Length required");
        return false;
    }
    try {
        out = Json::parse(req.body);
    } catch (const Json::parse_error& e) {
        send_protocol_error(res, protocol, 400, std::string("invalid JSON body: ") + e.what());
        return false;
    }
    if (!out.is_object()) {
        send_protocol_error(res, protocol, 400, "request body must be a JSON object");
        return false;
    }
    return true;
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in, ApiProtocol protocol_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          protocol(protocol_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    bool want_logprobs = false;
    std::vector<TokenLogprob> lp_rows;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    int64_t created = 0;
    std::optional<Clock::time_point> first_token_at;
    std::optional<std::string> failure;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

void pump(Exchange& x, const std::function<bool()>& is_gone,
          const std::function<void(std::vector<text::Delta>&)>& emit) {
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    for (;;) {
        JobBatch batch = x.job->take(k_poll_interval);
        const Clock::time_point now = Clock::now();
        if (now - last_check >= k_poll_interval) {
            last_check = now;
            if (is_gone()) throw ClientDisconnected{};
        }
        if (batch.empty()) continue;

        std::size_t lp_idx = 0;
        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            const bool have_lp =
                lp_idx < batch.logprobs.size() && batch.logprobs[lp_idx].token_id == tok;
            if (x.parser.finished()) {
                if (have_lp) ++lp_idx;
                continue;
            }
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            const int before = x.parser.num_tokens();
            x.parser.feed(tok, deltas);
            if (have_lp && x.parser.num_tokens() > before) {
                x.lp_rows.push_back(std::move(batch.logprobs[lp_idx]));
            }
            if (have_lp) ++lp_idx;
            if (x.parser.finished()) x.job->cancel();
        }
        if (batch.failure.has_value()) x.failure = std::move(batch.failure);
        if (x.parser.finished() || batch.end) x.parser.finish(deltas);
        if (!deltas.empty()) emit(deltas);
        if (x.parser.finish_reason().has_value()) break;
    }
}

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.parser.num_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    const std::string finish = x.parser.finish_reason().value_or("none");

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), n, finish.c_str(), queued_s, ttft_s, tok_s);
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                  x.job->id.c_str(), x.parser.num_tokens());
    log::emit("cancel", fields);
}

}  // namespace

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens) noexcept {
    if (max_new_tokens <= 0) return 0;
    if (explicit_budget.has_value()) {
        return (*explicit_budget > 0 && *explicit_budget < max_new_tokens) ? *explicit_budget : 0;
    }
    if (reserve_tokens > 0 && max_new_tokens >= 2) {
        const int min_res = std::min(64, max_new_tokens / 2);
        const int eff_reserve = std::min(reserve_tokens, std::max(min_res, max_new_tokens / 3));
        return max_new_tokens - eff_reserve;
    }
    return 0;
}

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

ChatService::ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : engine_(engine),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? std::string(engine.model_id()) : std::move(options.model_id)),
      max_model_len_(options.max_model_len > 0
                         ? std::min(options.max_model_len, engine.max_ctx_tokens())
                         : engine.max_ctx_tokens()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
          ImageOptions img = options.images;
          img.enabled = img.enabled && engine.has_vision();
          return img;
      }()),
      structured_outputs_(options.structured_outputs),
      thinking_answer_reserve_tokens_(options.thinking_answer_reserve_tokens),
      thinking_loop_ngram_tokens_(options.thinking_loop_ngram_tokens),
      thinking_close_note_(std::move(options.thinking_close_note)),
      thinking_loop_note_(std::move(options.thinking_loop_note)),
      created_(static_cast<int64_t>(std::time(nullptr))),
      grammar_(fmt),
      scheduler_(engine, fmt.stop_ids(), options.max_queue) {
    if (thinking_answer_reserve_tokens_ < 0) {
        throw std::invalid_argument("thinking_answer_reserve_tokens must be >= 0");
    }
    if (thinking_loop_ngram_tokens_ != 0 &&
        (thinking_loop_ngram_tokens_ < text::k_min_thinking_loop_ngram_tokens ||
         thinking_loop_ngram_tokens_ > text::k_max_thinking_loop_ngram_tokens)) {
        throw std::invalid_argument("thinking_loop_ngram_tokens must be 0 or in [8, 128]");
    }
}

ChatService::~ChatService() { close(); }

void ChatService::close() { scheduler_.close(); }

Json ChatService::model_card() const {
    return Json{
        {"id", model_id_},
        {"object", "model"},
        {"created", created_},
        {"owned_by", "seppia"},
        {"max_model_len", max_model_len_},
        {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})},
    };
}

Json ChatService::health_json() const {
    const SchedulerStats st = scheduler_.stats();
    return Json{
        {"status", "ok"},
        {"model", model_id_},
        {"waiting", st.waiting},
        {"running", st.running},
        {"max_queue", st.max_queue},
    };
}

Json ChatService::live_stats_json() const {
    LiveStats live = engine_.live_stats();
    if (!model_id_.empty()) live.model_id = model_id_;
    if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = max_model_len_;
    return stats_json(live, scheduler_.stats());
}

void ChatService::handle_completions(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::chat_completions);
}

void ChatService::handle_messages(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::anthropic_messages);
}

void ChatService::handle_responses(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::openai_responses);
}

void ChatService::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    Json body;
    if (!parse_json_body(req, res, ApiProtocol::anthropic_messages, body)) return;
    try {
        const Json chat_body = anthropic_to_chat_body(body, false);
        const ParseOptions opts{.structured_outputs = structured_outputs_, .check_room = false};
        const ChatRequest parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_,
                                                 image_options_, opts);
        send_json(res, 200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}});
    } catch (const BadRequest& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, e.status, e.what(), e.param);
    } catch (const text::ChatError& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, 400, e.what(), e.param);
    } catch (const std::exception& e) {
        log::error(std::string("count_tokens error: ") + e.what());
        send_protocol_error(res, ApiProtocol::anthropic_messages, 500,
                            std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_protocol(const httplib::Request& req, httplib::Response& res,
                                  ApiProtocol protocol) {
    Json body;
    if (!parse_json_body(req, res, protocol, body)) return;

    ChatRequest parsed;
    try {
        const bool needs_translation = protocol == ApiProtocol::anthropic_messages ||
                                       protocol == ApiProtocol::openai_responses;
        const Json translated =
            protocol == ApiProtocol::anthropic_messages ? anthropic_to_chat_body(body)
            : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                        : Json();
        const Json& chat_body = needs_translation ? translated : body;
        const ParseOptions opts{.structured_outputs = structured_outputs_, .check_room = true};
        parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_, image_options_,
                               opts);
        std::shared_ptr<TokenConstraint> inner_constraint;
        if (parsed.response_format.is_constrained()) {
            inner_constraint =
                grammar_.create_constraint(parsed.response_format, parsed.prefill_ids);
        } else if (parsed.tool_choice.is_constrained()) {
            inner_constraint = grammar_.create_tool_constraint(
                parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                parsed.enable_thinking, parsed.prefill_ids);
        }
        const int budget_tokens = effective_thinking_budget(
            parsed.max_new_tokens, parsed.thinking_budget_tokens, thinking_answer_reserve_tokens_);
        if (parsed.enable_thinking && (budget_tokens > 0 || thinking_loop_ngram_tokens_ > 0)) {
            const text::ThinkingGuardOptions guard_opts{
                .budget_tokens = budget_tokens,
                .loop_ngram_tokens = thinking_loop_ngram_tokens_,
                .max_new_tokens = parsed.max_new_tokens,
                .close_note = thinking_close_note_,
                .loop_note = thinking_loop_note_,
            };
            parsed.sampling.constraint = grammar_.wrap_thinking_guard(
                guard_opts, parsed.prefill_ids, std::move(inner_constraint));
        } else {
            parsed.sampling.constraint = std::move(inner_constraint);
        }
    } catch (const BadRequest& e) {
        send_protocol_error(res, protocol, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_protocol_error(res, protocol, 400, e.what(), e.param);
        return;
    } catch (const text::GrammarError& e) {
        const char* param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_protocol_error(res, protocol, 400, e.what(), param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed), protocol);
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                           ApiProtocol protocol) {
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.parallel_tool_calls = request.parallel_tool_calls;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));

    if (request.want_logprobs && !engine_.supports_logprobs()) {
        send_protocol_error(res, protocol, 400, "'logprobs' is not supported by this model",
                            "logprobs");
        return;
    }
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     request.checkpoint_split);
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_protocol_error(res, protocol, 503, "server busy: request queue is full");
        return;
    }
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage, protocol);
    x->want_logprobs = request.want_logprobs;

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_protocol_error(res, x->protocol, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_protocol_error(res, x->protocol, 500, *x->failure);
            return;
        }
        const GenerateStats stats = x->job->wait_stats();
        const text::Completion result = x->parser.result();
        const int input_tokens = static_cast<int>(x->job->prompt_ids.size());
        const int output_tokens = x->parser.num_tokens();
        send_json(res, 200,
                  protocol_completion_json(x->protocol, x->job->id, x->created, model_id_, result,
                                           input_tokens, output_tokens, stats.reused_tokens,
                                           stats, x->want_logprobs ? &x->lp_rows : nullptr,
                                           &fmt_.tokenizer()));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                const int input_tokens = static_cast<int>(ex.job->prompt_ids.size());
                std::unique_ptr<SseWriter> writer;
                try {
                    writer = make_sse_writer(ex.protocol, transport, ex.job->id, ex.created,
                                             model_id_, input_tokens, ex.include_usage,
                                             ex.want_logprobs ? &fmt_.tokenizer() : nullptr);
                    pump(
                        ex, [&transport] { return transport.poll(); },
                        [&writer, &ex](std::vector<text::Delta>& deltas) {
                            writer->set_cached_tokens(ex.job->reused_tokens());
                            if (!ex.lp_rows.empty()) {
                                writer->push_logprobs(ex.lp_rows);
                                ex.lp_rows.clear();
                            }
                            const int n = ex.parser.num_tokens();
                            for (const text::Delta& delta : text::merge_deltas(deltas)) writer->write_delta(delta, n);
                        });
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        writer->fail(*ex.failure, ex.parser.num_tokens());
                    } else {
                        if (!ex.lp_rows.empty()) writer->push_logprobs(ex.lp_rows);
                        const GenerateStats stats = ex.job->wait_stats();
                        writer->finish(ex.parser.finish_reason(), ex.parser.stop_sequence(),
                                       ex.parser.num_tokens(), stats.reused_tokens,
                                       ex.parser.reasoning_tokens(), stats);
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("sse stream error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("sse stream error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

}  // namespace seppia::serve
