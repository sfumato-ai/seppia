#include "serve/protocol.h"

#include <string>
#include <utility>

namespace seppia::serve {
namespace {

class OpenAiSseWriter final : public SseWriter {
  public:
    OpenAiSseWriter(SseSink& sink, std::string_view job_id, int64_t created,
                    std::string_view model_id, int input_tokens, bool include_usage,
                    const text::Tokenizer* tok = nullptr)
        : sink_(sink),
          job_id_(job_id),
          created_(created),
          model_id_(model_id),
          input_tokens_(input_tokens),
          include_usage_(include_usage),
          tok_(tok) {
        sink_.write(sse_frame(dump(chunk_json(job_id_, created_, model_id_,
                                              Json{{"role", "assistant"}, {"content", ""}},
                                              std::nullopt, include_usage_))));
    }

    void write_delta(const text::Delta& delta, int output_tokens) override {
        const Json d = delta_json(delta);
        if (!d.empty()) {
            const std::vector<TokenLogprob>* lp =
                lp_pending_.empty() ? nullptr : &lp_pending_;
            sink_.write(sse_frame(dump(chunk_json(job_id_, created_, model_id_, d, std::nullopt,
                                                  include_usage_, output_tokens,
                                                  std::nullopt, lp, tok_))));
            lp_pending_.clear();
        }
    }

    void push_logprobs(const std::vector<TokenLogprob>& rows) override {
        lp_pending_.insert(lp_pending_.end(), rows.begin(), rows.end());
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>&, int output_tokens, int cached_tokens,
                int reasoning_tokens, const std::optional<GenerateStats>& timings) override {
        const std::vector<TokenLogprob>* lp =
            lp_pending_.empty() ? nullptr : &lp_pending_;
        sink_.write(sse_frame(dump(chunk_json(
            job_id_, created_, model_id_, Json::object(), finish_reason, include_usage_,
            output_tokens, include_usage_ ? std::nullopt : timings, lp, tok_))));
        lp_pending_.clear();
        if (include_usage_) {
            sink_.write(sse_frame(dump(usage_chunk_json(job_id_, created_, model_id_, input_tokens_,
                                                        output_tokens, cached_tokens,
                                                        reasoning_tokens, timings))));
        }
        sink_.write(sse_frame("[DONE]"));
    }

    void fail(std::string_view message, int) override {
        sink_.write(sse_frame(dump(error_body(500, message))));
        sink_.write(sse_frame("[DONE]"));
    }

  private:
    SseSink& sink_;
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    bool include_usage_ = false;
    const text::Tokenizer* tok_ = nullptr;
    std::vector<TokenLogprob> lp_pending_;
};

}  // namespace

const std::string* str_at(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

std::string flatten_text_blocks(const Json& content, const char* param) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_null()) return {};
    if (!content.is_array()) {
        throw BadRequest("content must be a string or an array of blocks", param);
    }
    std::string out;
    for (const Json& block : content) {
        if (block.is_string()) {
            out += block.get<std::string>();
            continue;
        }
        if (!block.is_object()) {
            throw BadRequest("content block must be a string or an object", param);
        }
        const std::string* type = str_at(block, "type");
        if (type && (*type == "text" || *type == "input_text" || *type == "output_text")) {
            const std::string* t = str_at(block, "text");
            if (!t) throw BadRequest("text block requires string 'text'", param);
            out += *t;
        } else if (type && (*type == "image" || *type == "input_image" || *type == "image_url")) {
            continue;
        } else {
            throw BadRequest(
                "unsupported content block type: " + (type ? *type : std::string("<missing>")),
                param);
        }
    }
    return out;
}

Json make_function_tool(const Json& t, const char* schema_key, const char* param) {
    const std::string* name = str_at(t, "name");
    if (!name || name->empty()) throw BadRequest("tool entry requires 'name'", param);
    Json fn{{"name", *name}};
    if (const std::string* desc = str_at(t, "description")) fn["description"] = *desc;
    if (const auto s = t.find(schema_key); s != t.end() && !s->is_null()) {
        fn["parameters"] = *s;
    } else {
        fn["parameters"] = Json{{"type", "object"}, {"properties", Json::object()}};
    }
    return Json{{"type", "function"}, {"function", std::move(fn)}};
}

Json make_named_tool_choice(std::string_view name) {
    return Json{{"type", "function"}, {"function", {{"name", name}}}};
}

void flush_pending_assistant(Json& pending_calls, Json& out_messages) {
    if (pending_calls.empty()) return;
    if (!out_messages.empty() && out_messages.back().is_object() &&
        str_at(out_messages.back(), "role") != nullptr &&
        *str_at(out_messages.back(), "role") == "assistant") {
        Json& prev = out_messages.back();
        if (!prev.contains("tool_calls") || !prev["tool_calls"].is_array()) {
            prev["tool_calls"] = Json::array();
        }
        for (Json& tc : pending_calls) prev["tool_calls"].push_back(std::move(tc));
    } else {
        out_messages.push_back(
            Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", std::move(pending_calls)}});
    }
    pending_calls = Json::array();
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

std::string sse_event_frame(std::string_view event, const Json& payload) {
    const std::string data = dump(payload);
    std::string out;
    out.reserve(event.size() + data.size() + 18);
    out.append("event: ").append(event).append("\ndata: ").append(data).append("\n\n");
    return out;
}

Json protocol_error_body(ApiProtocol protocol, int status, std::string_view message,
                         const std::optional<std::string>& param) {
    if (protocol == ApiProtocol::anthropic_messages) {
        return anthropic_error_body(status, message);
    }
    return error_body(status, message, param);
}

Json protocol_completion_json(ApiProtocol protocol, std::string_view id, int64_t created,
                              std::string_view model_id, const text::Completion& result,
                              int input_tokens, int output_tokens, int cached_tokens,
                              const std::optional<GenerateStats>& timings,
                              const std::vector<TokenLogprob>* logprobs,
                              const text::Tokenizer* tok) {
    if (protocol == ApiProtocol::anthropic_messages) {
        return anthropic_message_json(id, model_id, result, input_tokens, output_tokens,
                                      cached_tokens);
    }
    if (protocol == ApiProtocol::openai_responses) {
        return responses_object_json(id, created, model_id, result, input_tokens, output_tokens,
                                     "completed", cached_tokens);
    }
    return completion_json(id, created, model_id, result, input_tokens, output_tokens,
                           cached_tokens, timings, logprobs, tok);
}

std::unique_ptr<SseWriter> make_sse_writer(ApiProtocol protocol, SseSink& sink,
                                           std::string_view job_id, int64_t created,
                                           std::string_view model_id, int input_tokens,
                                           bool include_usage,
                                           const text::Tokenizer* tok) {
    if (protocol == ApiProtocol::anthropic_messages) {
        return make_anthropic_sse_writer(sink, job_id, model_id, input_tokens);
    }
    if (protocol == ApiProtocol::openai_responses) {
        return make_responses_sse_writer(sink, job_id, created, model_id, input_tokens);
    }
    return std::make_unique<OpenAiSseWriter>(sink, job_id, created, model_id, input_tokens,
                                             include_usage, tok);
}

}  // namespace seppia::serve
