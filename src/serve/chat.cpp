#include "serve/chat.h"

#include "serve/anthropic.h"
#include "serve/responses.h"

#include "core/host/log.h"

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
#include <thread>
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

class SseTransport final {
  public:
    SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled)
        : sink_(sink), cancelled_(cancelled), last_write_(Clock::now()) {}

    void write(std::string_view payload) {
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

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, error_body(status, message, param));
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    int64_t created = 0;
    std::optional<std::string> failure;
    std::optional<Clock::time_point> first_token_at;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

struct ResponsesStream {
    struct Tool {
        int index = 0;
        int item_index = 0;
        std::string id;
        std::string call_id;
        std::string name;
        std::string args;
    };

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
    std::string id;
    int64_t created = 0;
    std::string model;
    int next_index = 0;
    bool message_open = false;
    int message_index = 0;
    std::string message_id;
    std::string text;
    std::vector<Tool> tools;
    bool reasoning_open = false;
    int reasoning_index = 0;
    std::string reasoning_id;
    std::string reasoning_text;
    Json chat_messages;
    bool store = true;
    bool parallel = true;
    Json metadata;

    void close_reasoning(SseTransport& transport) {
        if (!reasoning_open) return;
        reasoning_open = false;
        transport.write(responses_sse(
            "response.reasoning_summary_text.done",
            Json{{"type", "response.reasoning_summary_text.done"},
                 {"item_id", reasoning_id},
                 {"output_index", reasoning_index},
                 {"summary_index", 0},
                 {"text", reasoning_text}}));
        transport.write(responses_sse(
            "response.output_item.done",
            Json{{"type", "response.output_item.done"},
                 {"output_index", reasoning_index},
                 {"item", Json{{"id", reasoning_id},
                               {"type", "reasoning"},
                               {"summary", Json::array({Json{{"type", "summary_text"},
                                                             {"text", reasoning_text}}})}}}}));
    }
};

Json responses_stub(const ResponsesStream& st, std::string_view status) {
    return Json{
        {"id", st.id},
        {"object", "response"},
        {"created_at", st.created},
        {"status", std::string(status)},
        {"model", st.model},
        {"output", Json::array()},
        {"usage", nullptr},
    };
}

void responses_emit(SseTransport& transport, std::string_view type, Json payload) {
    transport.write(responses_sse(type, std::move(payload)));
}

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

        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            if (x.parser.finished()) continue;
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            x.parser.feed(tok, deltas);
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
      created_(static_cast<int64_t>(std::time(nullptr))),
      scheduler_(engine, fmt.stop_ids(), options.max_queue) {}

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
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }

    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) throw BadRequest("request body must be a JSON object");
        parsed = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_);
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed));
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }

    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage);

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  completion_json(x->job->id, x->created, model_id_, result,
                                  static_cast<int>(x->job->prompt_ids.size()), x->parser.num_tokens(),
                                  x->parser.reasoning_tokens()));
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
                try {
                    transport.write(sse_frame(dump(chunk_json(
                        ex.job->id, ex.created, model_id_, Json{{"role", "assistant"}, {"content", ""}},
                        std::nullopt, ex.include_usage))));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 transport.write(sse_frame(dump(chunk_json(
                                     ex.job->id, ex.created, model_id_, delta_json(d), std::nullopt,
                                     ex.include_usage, ex.parser.num_tokens()))));
                             }
                         });
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        transport.write(sse_frame(dump(error_body(500, *ex.failure))));
                    } else {
                        transport.write(sse_frame(dump(chunk_json(
                            ex.job->id, ex.created, model_id_, Json::object(), ex.parser.finish_reason(),
                            ex.include_usage, ex.parser.num_tokens()))));
                        if (ex.include_usage) {
                            transport.write(sse_frame(dump(usage_chunk_json(
                                ex.job->id, ex.created, model_id_,
                                static_cast<int>(ex.job->prompt_ids.size()), ex.parser.num_tokens()))));
                        }
                    }
                    transport.write(sse_frame("[DONE]"));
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

int job_reused_tokens(const std::shared_ptr<Job>& job) {
    for (int i = 0; i < 25; ++i) {
        if (const auto stats = job->stats()) return stats->reused_tokens;
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    return 0;
}

void ChatService::handle_responses(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }
    ChatRequest parsed;
    Json chat_body;
    Json metadata;
    bool store = true;
    bool parallel = true;
    bool background = false;
    try {
        Json body = Json::parse(req.body);
        const Json* prev = body.contains("previous_response_id") ? &body["previous_response_id"] : nullptr;
        Json history = Json();
        if (prev != nullptr && prev->is_string() && !prev->get<std::string>().empty()) {
            history = load_stored_messages(prev->get<std::string>());
            if (history.is_null()) {
                throw BadRequest("unknown previous_response_id", "previous_response_id", 404);
            }
        }
        if (body.contains("store") && body["store"].is_boolean()) store = body["store"].get<bool>();
        if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean()) {
            parallel = body["parallel_tool_calls"].get<bool>();
        }
        if (body.contains("background") && body["background"].is_boolean()) {
            background = body["background"].get<bool>();
        }
        if (body.contains("metadata") && body["metadata"].is_object()) metadata = body["metadata"];
        chat_body = responses_to_chat_body(body, history);
        const bool auto_trunc = body.contains("truncation") && body["truncation"].is_string() &&
                                body["truncation"].get<std::string>() == "auto";
        Json messages = chat_body["messages"];
        for (;;) {
            Json attempt = chat_body;
            attempt["messages"] = messages;
            try {
                parsed = parse_request(attempt, fmt_, max_model_len_, sampling_defaults_, image_options_);
                break;
            } catch (const BadRequest& e) {
                const std::string what = e.what();
                const bool overflow = what.find("prompt has") != std::string::npos;
                if (!auto_trunc || !overflow || messages.size() <= 1) throw;
                std::size_t drop = 0;
                while (drop < messages.size() && messages[drop].value("role", "") == "system") ++drop;
                if (drop >= messages.size()) drop = 0;
                messages.erase(messages.begin() + static_cast<std::ptrdiff_t>(drop));
            }
        }
        chat_body["messages"] = messages;
    } catch (const Json::parse_error& e) {
        send_error(res, 400, std::string("invalid JSON body: ") + e.what());
        return;
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("responses error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }
    if (background) store = true;
    try {
        if (background) {
            const std::string id = new_response_id();
            start_background(id, std::move(parsed), std::move(chat_body["messages"]), store,
                             std::move(metadata), parallel);
            Json stub = Json{{"id", id},
                             {"object", "response"},
                             {"created_at", static_cast<int64_t>(std::time(nullptr))},
                             {"status", "queued"},
                             {"model", model_id_},
                             {"output", Json::array()}};
            send_json(res, 200, stub);
            return;
        }
        run_responses(req, res, std::move(parsed), std::move(chat_body["messages"]), store,
                      std::move(metadata), parallel);
    } catch (const std::exception& e) {
        log::error(std::string("responses error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

namespace {

Json assistant_message(const text::Completion& result, bool parallel) {
    Json message = Json::object();
    message["role"] = "assistant";
    message["content"] = result.content;
    if (!result.tool_calls.empty()) {
        Json calls = Json::array();
        const std::size_t limit = parallel ? result.tool_calls.size() : std::size_t{1};
        for (std::size_t i = 0; i < limit && i < result.tool_calls.size(); ++i) {
            const text::ToolCall& call = result.tool_calls[i];
            calls.push_back(Json{{"id", call.id},
                                 {"type", "function"},
                                 {"function", Json{{"name", call.name}, {"arguments", call.arguments}}}});
        }
        message["tool_calls"] = std::move(calls);
    }
    return message;
}

}  // namespace

void ChatService::run_responses(const httplib::Request& req, httplib::Response& res,
                                ChatRequest request, Json chat_messages, bool store, Json metadata,
                                bool parallel) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }

    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = true;
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage);
    const int prompt_tokens = static_cast<int>(x->job->prompt_ids.size());
    const std::string response_id = new_response_id();

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        text::Completion result = x->parser.result();
        if (!parallel && result.tool_calls.size() > 1) result.tool_calls.resize(1);
        const int cached = job_reused_tokens(x->job);
        const bool truncated = result.finish_reason.has_value() && *result.finish_reason == "length";
        Json response = responses_json(response_id, x->created, model_id_, result, prompt_tokens,
                                       x->parser.num_tokens(), truncated ? "incomplete" : "completed",
                                       cached, truncated ? "max_output_tokens" : "",
                                       x->parser.reasoning_tokens());
        if (metadata.is_object()) response["metadata"] = metadata;
        if (store) {
            Json messages = chat_messages;
            messages.push_back(assistant_message(result, parallel));
            store_response(response_id, std::move(messages), response);
        }
        send_json(res, 200, response);
        return;
    }

    auto st = std::make_shared<ResponsesStream>();
    st->x = x;
    st->id = response_id;
    st->created = x->created;
    st->model = model_id_;
    st->chat_messages = std::move(chat_messages);
    st->store = store;
    st->parallel = parallel;
    st->metadata = std::move(metadata);
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, st, prompt_tokens](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (st->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *st->x;
                SseTransport transport(sink, st->cancelled);
                responses_emit(transport, "response.created",
                               Json{{"type", "response.created"}, {"response", responses_stub(*st, "in_progress")}});
                responses_emit(transport, "response.in_progress",
                               Json{{"type", "response.in_progress"}, {"response", responses_stub(*st, "in_progress")}});
                try {
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 if (!d.reasoning_content.empty()) {
                                     if (!st->reasoning_open) {
                                         st->reasoning_open = true;
                                         st->reasoning_index = st->next_index++;
                                         st->reasoning_id = new_item_id("rs_");
                                         responses_emit(transport, "response.output_item.added",
                                                        Json{{"type", "response.output_item.added"},
                                                             {"output_index", st->reasoning_index},
                                                             {"item", Json{{"id", st->reasoning_id},
                                                                           {"type", "reasoning"},
                                                                           {"summary", Json::array()}}}});
                                         responses_emit(transport, "response.reasoning_summary_part.added",
                                                        Json{{"type", "response.reasoning_summary_part.added"},
                                                             {"item_id", st->reasoning_id},
                                                             {"output_index", st->reasoning_index},
                                                             {"summary_index", 0},
                                                             {"part", Json{{"type", "summary_text"}, {"text", ""}}}});
                                     }
                                     st->reasoning_text += d.reasoning_content;
                                     responses_emit(transport, "response.reasoning_summary_text.delta",
                                                    Json{{"type", "response.reasoning_summary_text.delta"},
                                                         {"item_id", st->reasoning_id},
                                                         {"output_index", st->reasoning_index},
                                                         {"summary_index", 0},
                                                         {"delta", d.reasoning_content}});
                                 }
                                 if (!d.content.empty()) {
                                     if (!st->message_open) {
                                         st->close_reasoning(transport);
                                         st->message_open = true;
                                         st->message_index = st->next_index++;
                                         st->message_id = new_item_id("msg_");
                                         responses_emit(transport, "response.output_item.added",
                                                        Json{{"type", "response.output_item.added"},
                                                             {"output_index", st->message_index},
                                                             {"item", Json{{"id", st->message_id},
                                                                           {"type", "message"},
                                                                           {"status", "in_progress"},
                                                                           {"role", "assistant"},
                                                                           {"content", Json::array()}}}});
                                         responses_emit(transport, "response.content_part.added",
                                                        Json{{"type", "response.content_part.added"},
                                                             {"item_id", st->message_id},
                                                             {"output_index", st->message_index},
                                                             {"content_index", 0},
                                                             {"part", Json{{"type", "output_text"},
                                                                           {"text", ""},
                                                                           {"annotations", Json::array()}}}});
                                     }
                                     st->text += d.content;
                                     responses_emit(transport, "response.output_text.delta",
                                                    Json{{"type", "response.output_text.delta"},
                                                         {"item_id", st->message_id},
                                                         {"output_index", st->message_index},
                                                         {"content_index", 0},
                                                         {"delta", d.content}});
                                 }
                                 if (d.tool_call.has_value()) {
                                     const text::ToolCallDelta& tc = *d.tool_call;
                                     if (!st->parallel && tc.index > 0) continue;
                                     if (tc.index == 0) st->close_reasoning(transport);
                                     ResponsesStream::Tool* item = nullptr;
                                     for (auto& candidate : st->tools) {
                                         if (candidate.index == tc.index) item = &candidate;
                                     }
                                     if (item == nullptr) {
                                         st->tools.push_back(ResponsesStream::Tool{});
                                         item = &st->tools.back();
                                         item->index = tc.index;
                                         item->item_index = st->next_index++;
                                         item->id = new_item_id("fc_");
                                         if (tc.id.has_value()) item->call_id = *tc.id;
                                         if (tc.name.has_value()) item->name = *tc.name;
                                         responses_emit(transport, "response.output_item.added",
                                                        Json{{"type", "response.output_item.added"},
                                                             {"output_index", item->item_index},
                                                             {"item", Json{{"id", item->id},
                                                                           {"type", "function_call"},
                                                                           {"status", "in_progress"},
                                                                           {"call_id", item->call_id},
                                                                           {"name", item->name},
                                                                           {"arguments", ""}}}});
                                     } else if (tc.name.has_value() && !tc.name->empty()) {
                                         item->name = *tc.name;
                                     } else if (tc.id.has_value() && !tc.id->empty()) {
                                         item->call_id = *tc.id;
                                     }
                                     if (!tc.arguments.empty()) {
                                         item->args += tc.arguments;
                                         responses_emit(transport, "response.function_call_arguments.delta",
                                                        Json{{"type", "response.function_call_arguments.delta"},
                                                             {"item_id", item->id},
                                                             {"output_index", item->item_index},
                                                             {"delta", tc.arguments}});
                                     }
                                 }
                             }
                         });
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                text::Completion result = ex.parser.result();
                if (!st->parallel && result.tool_calls.size() > 1) result.tool_calls.resize(1);
                const int cached = job_reused_tokens(ex.job);
                const bool truncated = result.finish_reason.has_value() && *result.finish_reason == "length";
                try {
                    if (ex.failure.has_value()) {
                        responses_emit(transport, "response.failed",
                                       Json{{"type", "response.failed"},
                                            {"response", responses_stub(*st, "failed")}});
                    }
                    st->close_reasoning(transport);
                    if (st->message_open) {
                        responses_emit(transport, "response.output_text.done",
                                       Json{{"type", "response.output_text.done"},
                                            {"item_id", st->message_id},
                                            {"output_index", st->message_index},
                                            {"content_index", 0},
                                            {"text", st->text}});
                        responses_emit(transport, "response.output_item.done",
                                       Json{{"type", "response.output_item.done"},
                                            {"output_index", st->message_index},
                                            {"item", Json{{"id", st->message_id},
                                                          {"type", "message"},
                                                          {"status", "completed"},
                                                          {"role", "assistant"},
                                                          {"content", Json::array({Json{{"type", "output_text"},
                                                                                        {"text", st->text},
                                                                                        {"annotations", Json::array()}}})}}}});
                    }
                    for (const ResponsesStream::Tool& item : st->tools) {
                        responses_emit(transport, "response.function_call_arguments.done",
                                       Json{{"type", "response.function_call_arguments.done"},
                                            {"item_id", item.id},
                                            {"output_index", item.item_index},
                                            {"arguments", item.args}});
                        responses_emit(transport, "response.output_item.done",
                                       Json{{"type", "response.output_item.done"},
                                            {"output_index", item.item_index},
                                            {"item", Json{{"id", item.id},
                                                          {"type", "function_call"},
                                                          {"status", "completed"},
                                                          {"call_id", item.call_id},
                                                          {"name", item.name},
                                                          {"arguments", item.args}}}});
                    }
                    if (!ex.failure.has_value()) {
                        Json final_response = responses_json(st->id, st->created, model_id_, result,
                                                             prompt_tokens, ex.parser.num_tokens(),
                                                             truncated ? "incomplete" : "completed",
                                                             cached,
                                                             truncated ? "max_output_tokens" : "",
                                                             ex.parser.reasoning_tokens());
                        if (st->metadata.is_object()) final_response["metadata"] = st->metadata;
                        std::size_t tool_index = 0;
                        for (auto& item : final_response["output"]) {
                            const std::string type = item.value("type", "");
                            if (type == "reasoning" && !st->reasoning_id.empty()) {
                                item["id"] = st->reasoning_id;
                            } else if (type == "message" && st->message_open) {
                                item["id"] = st->message_id;
                            } else if (type == "function_call" && tool_index < st->tools.size()) {
                                item["id"] = st->tools[tool_index++].id;
                            }
                        }
                        responses_emit(transport, "response.completed",
                                       Json{{"type", "response.completed"}, {"response", std::move(final_response)}});
                        if (st->store) {
                            Json messages = st->chat_messages;
                            messages.push_back(assistant_message(result, st->parallel));
                            store_response(st->id, std::move(messages), final_response);
                        }
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                st->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(st->x->job);
                log::error(std::string("responses stream error: ") + e.what());
                return false;
            } catch (...) {
                st->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(st->x->job);
                log::error("responses stream error: unknown exception");
                return false;
            }
        },
        [this, st](bool success) {
            if (!success || !st->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(st->x->job);
            }
        });
}

void ChatService::start_background(const std::string& id, ChatRequest request, Json chat_messages,
                                   bool store, Json metadata, bool parallel) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) throw std::runtime_error("server busy: request queue is full");
    text::StreamOptions opts;
    opts.stop = std::move(request.stop);
    opts.accumulate = true;
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(opts));
    const int prompt_tokens = static_cast<int>(job->prompt_ids.size());
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    if (store) {
        store_response(id, Json::array(),
                       Json{{"id", id},
                            {"object", "response"},
                            {"created_at", created},
                            {"status", "in_progress"},
                            {"model", model_id_},
                            {"output", Json::array()}});
    }
    std::thread([this, id, job, parser = std::move(parser), chat_messages = std::move(chat_messages),
                 store, metadata = std::move(metadata), parallel, prompt_tokens, created]() mutable {
        Exchange x(job, std::move(parser), false, false);
        try {
            pump(x, [] { return false; }, [](std::vector<text::Delta>&) {});
        } catch (...) {
        }
        text::Completion result = x.parser.result();
        if (!parallel && result.tool_calls.size() > 1) result.tool_calls.resize(1);
        const bool truncated = result.finish_reason.has_value() && *result.finish_reason == "length";
        const int cached = job_reused_tokens(job);
        Json response = responses_json(id, created, model_id_, result, prompt_tokens,
                                       x.parser.num_tokens(),
                                       truncated ? "incomplete" : "completed", cached,
                                       truncated ? "max_output_tokens" : "",
                                       x.parser.reasoning_tokens());
        if (x.failure.has_value()) {
            response["status"] = "failed";
            response["error"] = Json{{"message", *x.failure}};
        }
        if (metadata.is_object()) response["metadata"] = metadata;
        if (store) {
            Json messages = chat_messages;
            messages.push_back(assistant_message(result, parallel));
            store_response(id, std::move(messages), response);
        }
    }).detach();
}


void ChatService::handle_messages(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }
    ChatRequest parsed;
    bool thinking = false;
    try {
        Json body = Json::parse(req.body);
        const Json chat_body = anthropic_to_chat_body(body);
        const Json* think = body.contains("thinking") ? &body["thinking"] : nullptr;
        thinking = think != nullptr && think->is_object() && think->value("type", "") == "enabled";
        parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_, image_options_);
    } catch (const Json::parse_error& e) {
        send_error(res, 400, std::string("invalid JSON body: ") + e.what());
        return;
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("messages error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }
    try {
        run_messages(req, res, std::move(parsed), thinking);
    } catch (const std::exception& e) {
        log::error(std::string("messages error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    try {
        const Json body = Json::parse(req.body);
        const ChatRequest parsed =
            parse_request(anthropic_to_chat_body(body), fmt_, max_model_len_, sampling_defaults_,
                          image_options_);
        send_json(res, 200, Json{{"input_tokens", static_cast<int64_t>(parsed.prompt_ids.size())}});
    } catch (const std::exception& e) {
        send_error(res, 400, std::string("invalid request: ") + e.what());
    }
}

void ChatService::run_messages(const httplib::Request& req, httplib::Response& res,
                               ChatRequest request, bool thinking) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage);
    const int prompt_tokens = static_cast<int>(x->job->prompt_ids.size());
    const std::string message_id = new_message_id();

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        send_json(res, 200,
                  anthropic_message_json(message_id, model_id_, x->parser.result(), prompt_tokens,
                                         x->parser.num_tokens(), thinking));
        return;
    }

    struct State {
        std::shared_ptr<Exchange> x;
        std::atomic<bool> cancelled{false};
        std::atomic<bool> started{false};
        std::string id;
        int next_index = 0;
        bool thinking_open = false;
        int thinking_index = 0;
        bool text_open = false;
        int text_index = 0;
        std::string text;
        struct Tool {
            int index = 0;
            int block_index = 0;
            std::string id;
            std::string name;
            std::string args;
            bool open = false;
        };
        std::vector<Tool> tools;
        bool thinking = false;
    };
    auto st = std::make_shared<State>();
    st->x = x;
    st->id = message_id;
    st->thinking = thinking;

    auto emit = [](SseTransport& transport, std::string_view type, Json payload) {
        transport.write(anthropic_sse(type, std::move(payload)));
    };

    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, st, prompt_tokens, emit](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (st->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *st->x;
                SseTransport transport(sink, st->cancelled);
                emit(transport, "message_start",
                     Json{{"type", "message_start"},
                          {"message", Json{{"id", st->id},
                                           {"type", "message"},
                                           {"role", "assistant"},
                                           {"model", model_id_},
                                           {"content", Json::array()},
                                           {"stop_reason", nullptr},
                                           {"stop_sequence", nullptr},
                                           {"usage", Json{{"input_tokens", prompt_tokens},
                                                          {"output_tokens", 0}}}}}});
                emit(transport, "ping", Json{{"type", "ping"}});

                auto close_thinking = [&] {
                    if (!st->thinking_open) return;
                    st->thinking_open = false;
                    emit(transport, "content_block_stop", Json{{"type", "content_block_stop"},
                                                               {"index", st->thinking_index}});
                };
                auto close_text = [&] {
                    if (!st->text_open) return;
                    st->text_open = false;
                    emit(transport, "content_block_stop", Json{{"type", "content_block_stop"},
                                                               {"index", st->text_index}});
                };

                try {
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 if (!d.reasoning_content.empty()) {
                                     if (!st->thinking_open) {
                                         st->thinking_open = true;
                                         st->thinking_index = st->next_index++;
                                         emit(transport, "content_block_start",
                                              Json{{"type", "content_block_start"},
                                                   {"index", st->thinking_index},
                                                   {"content_block", Json{{"type", "thinking"},
                                                                          {"thinking", ""}}}});
                                     }
                                     emit(transport, "content_block_delta",
                                          Json{{"type", "content_block_delta"},
                                               {"index", st->thinking_index},
                                               {"delta", Json{{"type", "thinking_delta"},
                                                              {"thinking", d.reasoning_content}}}});
                                 }
                                 if (!d.content.empty()) {
                                     close_thinking();
                                     if (!st->text_open) {
                                         st->text_open = true;
                                         st->text_index = st->next_index++;
                                         emit(transport, "content_block_start",
                                              Json{{"type", "content_block_start"},
                                                   {"index", st->text_index},
                                                   {"content_block", Json{{"type", "text"},
                                                                          {"text", ""}}}});
                                     }
                                     st->text += d.content;
                                     emit(transport, "content_block_delta",
                                          Json{{"type", "content_block_delta"},
                                               {"index", st->text_index},
                                               {"delta", Json{{"type", "text_delta"},
                                                              {"text", d.content}}}});
                                 }
                                 if (d.tool_call.has_value()) {
                                     const text::ToolCallDelta& tc = *d.tool_call;
                                     close_thinking();
                                     close_text();
                                     State::Tool* item = nullptr;
                                     for (auto& candidate : st->tools) {
                                         if (candidate.block_index == tc.index) item = &candidate;
                                     }
                                     if (item == nullptr) {
                                         st->tools.push_back(State::Tool{});
                                         item = &st->tools.back();
                                         item->block_index = tc.index;
                                         item->index = st->next_index++;
                                         if (tc.id.has_value()) item->id = *tc.id;
                                         if (tc.name.has_value()) item->name = *tc.name;
                                         item->open = true;
                                         emit(transport, "content_block_start",
                                              Json{{"type", "content_block_start"},
                                                   {"index", item->index},
                                                   {"content_block",
                                                    Json{{"type", "tool_use"},
                                                         {"id", item->id},
                                                         {"name", item->name},
                                                         {"input", Json::object()}}}});
                                     }
                                     if (!tc.arguments.empty()) {
                                         item->args += tc.arguments;
                                         emit(transport, "content_block_delta",
                                              Json{{"type", "content_block_delta"},
                                                   {"index", item->index},
                                                   {"delta", Json{{"type", "input_json_delta"},
                                                                  {"partial_json", tc.arguments}}}});
                                     }
                                 }
                             }
                         });
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                const text::Completion result = ex.parser.result();
                try {
                    close_thinking();
                    close_text();
                    for (const State::Tool& item : st->tools) {
                        emit(transport, "content_block_stop",
                             Json{{"type", "content_block_stop"}, {"index", item.index}});
                    }
                    emit(transport, "message_delta",
                         Json{{"type", "message_delta"},
                              {"delta", Json{{"stop_reason", anthropic_message_json(
                                                             st->id, model_id_, result, prompt_tokens,
                                                             ex.parser.num_tokens(), false)["stop_reason"]},
                                             {"stop_sequence", nullptr}}},
                              {"usage", Json{{"output_tokens", ex.parser.num_tokens()}}}});
                    emit(transport, "message_stop", Json{{"type", "message_stop"}});
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                st->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(st->x->job);
                log::error(std::string("messages stream error: ") + e.what());
                return false;
            } catch (...) {
                st->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(st->x->job);
                log::error("messages stream error: unknown exception");
                return false;
            }
        },
        [this, st](bool success) {
            if (!success || !st->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(st->x->job);
            }
        });
}

Json ChatService::load_stored_response(const std::string& id) {
    std::lock_guard lock(store_mu_);
    const auto it = store_.find(id);
    if (it == store_.end()) return Json();
    return it->second.response;
}

Json ChatService::load_stored_messages(const std::string& id) {
    std::lock_guard lock(store_mu_);
    const auto it = store_.find(id);
    if (it == store_.end()) return Json();
    return it->second.messages;
}

void ChatService::store_response(const std::string& id, Json messages, Json response) {
    constexpr std::size_t k_max_entries = 32;
    constexpr std::size_t k_max_bytes = 64u * 1024u * 1024u;
    StoredResponse entry;
    entry.bytes = messages.dump().size() + response.dump().size();
    entry.messages = std::move(messages);
    entry.response = std::move(response);
    std::lock_guard lock(store_mu_);
    const auto existing = store_.find(id);
    if (existing != store_.end()) store_bytes_ -= existing->second.bytes;
    store_[id] = std::move(entry);
    store_bytes_ += store_[id].bytes;
    store_order_.push_back(id);
    while ((store_.size() > k_max_entries || store_bytes_ > k_max_bytes) && !store_order_.empty()) {
        const std::string oldest = store_order_.front();
        store_order_.pop_front();
        const auto it = store_.find(oldest);
        if (it == store_.end()) continue;
        store_bytes_ -= it->second.bytes;
        store_.erase(it);
    }
}

}  // namespace seppia::serve
