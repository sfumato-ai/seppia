#include "serve/protocol.h"

#include "core/json.h"
#include "core/os.h"

#include <string>
#include <type_traits>
#include <utility>

namespace seppia::serve {
OpenAiSse::OpenAiSse(std::string& out, std::string_view job_id, int64_t created,
                     std::string_view model_id, int input_tokens, bool include_usage,
                     const text::Tokenizer* tokenizer)
    : job_id_(job_id),
      created_(created),
      model_id_(model_id),
      input_tokens_(input_tokens),
      include_usage_(include_usage),
      tokenizer_(tokenizer) {
    out.append(sse_frame(dump(chunk_json(job_id_, created_, model_id_,
                                         Json{{"role", "assistant"}, {"content", ""}},
                                         std::nullopt, include_usage_))));
}

void OpenAiSse::write_delta(std::string& out, const text::Delta& delta, int) {
    const Json payload = delta_json(delta);
    if (!payload.empty()) {
        const std::vector<TokenLogprob>* lp =
            logprobs_pending_.empty() ? nullptr : &logprobs_pending_;
        out.append(sse_frame(dump(chunk_json(job_id_, created_, model_id_, payload, std::nullopt,
                                             include_usage_, lp, tokenizer_))));
        logprobs_pending_.clear();
    }
}

void OpenAiSse::push_logprobs(const std::vector<TokenLogprob>& rows) {
    logprobs_pending_.insert(logprobs_pending_.end(), rows.begin(), rows.end());
}

void OpenAiSse::finish(std::string& out, const std::optional<std::string>& finish_reason,
                       const std::optional<std::string>&, int output_tokens, int cached_tokens,
                       int reasoning_tokens, int) {
    const std::vector<TokenLogprob>* lp = logprobs_pending_.empty() ? nullptr : &logprobs_pending_;
    out.append(sse_frame(dump(chunk_json(job_id_, created_, model_id_, Json::object(),
                                         finish_reason, include_usage_, lp, tokenizer_))));
    logprobs_pending_.clear();
    if (include_usage_) {
        out.append(sse_frame(dump(usage_chunk_json(job_id_, created_, model_id_, input_tokens_,
                                                   output_tokens, cached_tokens,
                                                   reasoning_tokens))));
    }
    out.append(sse_frame("[DONE]"));
}

void OpenAiSse::fail(std::string& out, std::string_view message, int, int status) {
    out.append(sse_frame(dump(error_body(status, message))));
    out.append(sse_frame("[DONE]"));
}

LegacySse::LegacySse(std::string& out, std::string_view job_id, int64_t created,
                     std::string_view model_id, int input_tokens, bool include_usage,
                     const text::Tokenizer* tokenizer, std::string_view echo_prefix,
                     std::string_view suffix)
    : job_id_(job_id),
      created_(created),
      model_id_(model_id),
      input_tokens_(input_tokens),
      include_usage_(include_usage),
      tokenizer_(tokenizer),
      suffix_(suffix) {
    if (!echo_prefix.empty()) {
        out.append(sse_frame(dump(legacy_chunk_json(job_id_, created_, model_id_, echo_prefix,
                                                    std::nullopt, include_usage_, nullptr,
                                                    tokenizer_, 0))));
        text_offset_ = echo_prefix.size();
    }
}

void LegacySse::write_delta(std::string& out, const text::Delta& delta, int) {
    std::string piece = delta.reasoning_content + delta.content;
    if (piece.empty() && logprobs_pending_.empty()) return;
    const std::vector<TokenLogprob>* lp = logprobs_pending_.empty() ? nullptr : &logprobs_pending_;
    out.append(sse_frame(dump(legacy_chunk_json(job_id_, created_, model_id_, piece, std::nullopt,
                                                include_usage_, lp, tokenizer_, text_offset_))));
    text_offset_ += piece.size();
    logprobs_pending_.clear();
}

void LegacySse::push_logprobs(const std::vector<TokenLogprob>& rows) {
    logprobs_pending_.insert(logprobs_pending_.end(), rows.begin(), rows.end());
}

void LegacySse::finish(std::string& out, const std::optional<std::string>& finish_reason,
                       const std::optional<std::string>&, int output_tokens, int cached_tokens, int,
                       int) {
    const std::vector<TokenLogprob>* lp = logprobs_pending_.empty() ? nullptr : &logprobs_pending_;
    out.append(sse_frame(dump(legacy_chunk_json(job_id_, created_, model_id_, suffix_,
                                                finish_reason, include_usage_, lp, tokenizer_,
                                                text_offset_))));
    logprobs_pending_.clear();
    if (include_usage_) {
        out.append(sse_frame(dump(legacy_usage_chunk_json(
            job_id_, created_, model_id_, input_tokens_, output_tokens, cached_tokens))));
    }
    out.append(sse_frame("[DONE]"));
}

void LegacySse::fail(std::string& out, std::string_view message, int, int status) {
    out.append(sse_frame(dump(error_body(status, message))));
    out.append(sse_frame("[DONE]"));
}

const std::string* string_at(const Json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

bool parse_json_object(std::string_view raw, bool allow_empty, bool zdr, Json& out,
                       std::string& error_out, int max_depth) {
    if (parse::trim_ascii(raw).empty()) {
        if (!allow_empty) {
            error_out = "request body must be a JSON object";
            return false;
        }
        out = Json::object();
        return true;
    }
    try {
        out = parse::json_checked<Json>(raw, max_depth);
    } catch (const Json::parse_error& e) {
        error_out = zdr ? std::string("invalid JSON body")
                        : (std::string("invalid JSON body: ") + e.what());
        return false;
    } catch (const std::exception& e) {
        error_out = zdr ? std::string("invalid JSON body") : std::string(e.what());
        return false;
    }
    if (!out.is_object()) {
        error_out = "request body must be a JSON object";
        return false;
    }
    return true;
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
        const std::string* type = string_at(block, "type");
        if (type && (*type == "text" || *type == "input_text" || *type == "output_text")) {
            const std::string* text = string_at(block, "text");
            if (!text) throw BadRequest("text block requires string 'text'", param);
            out += *text;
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

Json normalize_tool_content(const Json& content, const char* param, bool allow_responses_types,
                            std::string_view error_prefix) {
    bool has_images = false;
    if (content.is_array()) {
        for (const Json& sub : content) {
            if (sub.is_string()) continue;
            if (!sub.is_object()) {
                throw BadRequest("tool content block must be a string or an object", param);
            }
            const std::string* sub_type = string_at(sub, "type");
            const bool is_image =
                sub_type && (*sub_type == "image" ||
                             (allow_responses_types &&
                              (*sub_type == "input_image" || *sub_type == "image_url")));
            const bool is_text =
                sub_type && (*sub_type == "text" ||
                             (allow_responses_types &&
                              (*sub_type == "input_text" || *sub_type == "output_text")));
            if (is_image) {
                has_images = true;
            } else if (!is_text) {
                throw BadRequest("unsupported tool content block type: " +
                                     (sub_type ? *sub_type : std::string("<missing>")),
                                 param);
            }
        }
    }
    if (!has_images) {
        std::string text = content.is_null() ? std::string{} : flatten_text_blocks(content, param);
        if (!error_prefix.empty()) text.insert(0, error_prefix);
        return Json(std::move(text));
    }
    Json parts = Json::array();
    if (!error_prefix.empty()) {
        parts.push_back(Json{{"type", "text"}, {"text", std::string(error_prefix)}});
    }
    for (const Json& sub : content) {
        if (sub.is_string()) {
            parts.push_back(Json{{"type", "text"}, {"text", sub}});
            continue;
        }
        const std::string* sub_type = string_at(sub, "type");
        if (sub_type && (*sub_type == "text" || *sub_type == "input_text" ||
                         *sub_type == "output_text")) {
            const std::string* text = string_at(sub, "text");
            if (!text) throw BadRequest("text block requires string 'text'", param);
            parts.push_back(Json{{"type", "text"}, {"text", *text}});
        } else if (sub_type && *sub_type == "input_image") {
            Json normalized = sub;
            normalized["type"] = "image";
            parts.push_back(std::move(normalized));
        } else {
            parts.push_back(sub);
        }
    }
    return parts;
}

Json make_function_tool(const Json& tool, const char* schema_key, const char* param) {
    const std::string* name = string_at(tool, "name");
    if (!name || name->empty()) throw BadRequest("tool entry requires 'name'", param);
    Json fn{{"name", *name}};
    if (const std::string* desc = string_at(tool, "description")) fn["description"] = *desc;
    if (const auto schema = tool.find(schema_key); schema != tool.end() && !schema->is_null()) {
        fn["parameters"] = *schema;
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
        string_at(out_messages.back(), "role") != nullptr &&
        *string_at(out_messages.back(), "role") == "assistant") {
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
                              const std::vector<TokenLogprob>* logprobs,
                              const text::Tokenizer* tokenizer, int cache_created_tokens,
                              std::string_view echo_prefix, std::string_view suffix) {
    if (protocol == ApiProtocol::legacy_completions) {
        std::string full_text;
        full_text.reserve(echo_prefix.size() + result.reasoning_content.size() +
                          result.content.size() + suffix.size());
        full_text.append(echo_prefix);
        full_text.append(result.reasoning_content);
        full_text.append(result.content);
        full_text.append(suffix);
        return legacy_completion_json(id, created, model_id, full_text, result.finish_reason,
                                      input_tokens, output_tokens, cached_tokens, logprobs,
                                      tokenizer, echo_prefix.size());
    }
    if (protocol == ApiProtocol::anthropic_messages) {
        return anthropic_message_json(id, model_id, result, input_tokens, output_tokens,
                                      cached_tokens, cache_created_tokens);
    }
    if (protocol == ApiProtocol::openai_responses) {
        return responses_object_json(id, created, model_id, result, input_tokens, output_tokens,
                                     "completed", cached_tokens);
    }
    return completion_json(id, created, model_id, result, input_tokens, output_tokens,
                           cached_tokens, logprobs, tokenizer);
}

SseWriter::SseWriter(ApiProtocol protocol, std::string& out, std::string_view job_id,
                     int64_t created, std::string_view model_id, int input_tokens,
                     bool include_usage, const text::Tokenizer* tokenizer,
                     std::string_view echo_prefix, std::string_view suffix)
    : impl_([&]() -> Impl {
          switch (protocol) {
              case ApiProtocol::legacy_completions:
                  return LegacySse(out, job_id, created, model_id, input_tokens, include_usage,
                                   tokenizer, echo_prefix, suffix);
              case ApiProtocol::anthropic_messages:
                  return AnthropicSse(job_id, model_id, input_tokens);
              case ApiProtocol::openai_responses:
                  return ResponsesSse(out, job_id, created, model_id, input_tokens);
              case ApiProtocol::chat_completions:
                  return OpenAiSse(out, job_id, created, model_id, input_tokens, include_usage,
                                   tokenizer);
          }
          return OpenAiSse(out, job_id, created, model_id, input_tokens, include_usage, tokenizer);
      }()) {}

void SseWriter::on_prefill_ready(std::string& out, int cached_tokens, int cache_created_tokens) {
    std::visit(
        [&](auto& state) {
            if constexpr (std::is_same_v<std::decay_t<decltype(state)>, AnthropicSse>) {
                state.on_prefill_ready(out, cached_tokens, cache_created_tokens);
            }
        },
        impl_);
}

void SseWriter::set_cache_usage(int cached_tokens, int cache_created_tokens) noexcept {
    std::visit(
        [&](auto& state) {
            if constexpr (std::is_same_v<std::decay_t<decltype(state)>, AnthropicSse>) {
                state.set_cache_usage(cached_tokens, cache_created_tokens);
            }
        },
        impl_);
}

void SseWriter::write_delta(std::string& out, const text::Delta& delta, int output_tokens) {
    std::visit([&](auto& state) { state.write_delta(out, delta, output_tokens); }, impl_);
}

void SseWriter::push_logprobs(const std::vector<TokenLogprob>& rows) {
    std::visit(
        [&](auto& state) {
            using State = std::decay_t<decltype(state)>;
            if constexpr (std::is_same_v<State, OpenAiSse> || std::is_same_v<State, LegacySse>) {
                state.push_logprobs(rows);
            }
        },
        impl_);
}

void SseWriter::finish(std::string& out, const std::optional<std::string>& finish_reason,
                       const std::optional<std::string>& stop_sequence, int output_tokens,
                       int cached_tokens, int reasoning_tokens, int cache_created_tokens) {
    std::visit(
        [&](auto& state) {
            state.finish(out, finish_reason, stop_sequence, output_tokens, cached_tokens,
                         reasoning_tokens, cache_created_tokens);
        },
        impl_);
}

void SseWriter::fail(std::string& out, std::string_view message, int output_tokens, int status) {
    std::visit([&](auto& state) { state.fail(out, message, output_tokens, status); }, impl_);
}

std::string normalize_default_effort(std::string_view raw) {
    const std::string_view trimmed = parse::trim_ascii(raw);
    if (trimmed.empty()) return {};
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "off") return "none";
    for (const std::string_view level : text::k_effort_levels) {
        if (lower == level) return lower;
    }
    throw std::invalid_argument(
        "invalid --default-effort '" + std::string(raw) +
        "': expected none, off, minimal, low, medium, high, xhigh, or max");
}

namespace {

int plan_answer_reserve(int max_new_tokens, int reserve_tokens, bool has_tools) noexcept {
    if (max_new_tokens <= 1) return 0;
    if (reserve_tokens > 0) {
        if (max_new_tokens >= 8) {
            constexpr int k_tool_min_reserve_tokens = 1024;
            const int target_reserve =
                has_tools ? std::max(reserve_tokens,
                                     std::min(max_new_tokens / 3, k_tool_min_reserve_tokens))
                          : reserve_tokens;
            const int min_reserve = std::min(64, max_new_tokens / 2);
            return std::min(
                {target_reserve, max_new_tokens - 1, std::max(min_reserve, max_new_tokens / 3)});
        }
        return std::min(reserve_tokens, max_new_tokens - 1);
    }
    return 1;
}

}  // namespace

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens, bool has_tools,
                              int thinking_max_tokens) noexcept {
    if (max_new_tokens <= 0) return 0;
    if (explicit_budget.has_value()) {
        if (*explicit_budget <= 0) return 0;
        if (*explicit_budget < max_new_tokens) return *explicit_budget;
        const int answer_reserve = plan_answer_reserve(max_new_tokens, reserve_tokens, has_tools);
        return std::max(1, max_new_tokens - answer_reserve);
    }
    int budget = 0;
    if (reserve_tokens > 0 && max_new_tokens >= 8) {
        budget = max_new_tokens - plan_answer_reserve(max_new_tokens, reserve_tokens, has_tools);
    }
    if (thinking_max_tokens > 0 && thinking_max_tokens < max_new_tokens) {
        budget = budget > 0 ? std::min(budget, thinking_max_tokens) : thinking_max_tokens;
    }
    return budget;
}

HttpResponse make_json_response(int status, const Json& body,
                                std::vector<std::pair<std::string, std::string>> headers) {
    HttpResponse response;
    response.status = status;
    response.content_type = "application/json";
    response.headers = std::move(headers);
    response.body = dump(body);
    return response;
}

}  // namespace seppia::serve
