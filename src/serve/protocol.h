#pragma once

#include "serve/openai.h"
#include "serve/reactor.h"

#include "text/chat.h"
#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>

namespace seppia::serve {

enum class ApiProtocol {
    chat_completions,
    legacy_completions,
    anthropic_messages,
    openai_responses,
};

struct OpenAiSse {
    OpenAiSse(std::string& out, std::string_view job_id, int64_t created, std::string_view model_id,
              int input_tokens, bool include_usage, const text::Tokenizer* tokenizer = nullptr);

    void write_delta(std::string& out, const text::Delta& delta, int output_tokens);
    void push_logprobs(const std::vector<TokenLogprob>& rows);
    void finish(std::string& out, const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens, int reasoning_tokens, int cache_created_tokens);
    void fail(std::string& out, std::string_view message, int output_tokens, int status);

  private:
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    bool include_usage_ = false;
    const text::Tokenizer* tokenizer_ = nullptr;
    std::vector<TokenLogprob> logprobs_pending_;
};

struct LegacySse {
    LegacySse(std::string& out, std::string_view job_id, int64_t created, std::string_view model_id,
              int input_tokens, bool include_usage, const text::Tokenizer* tokenizer,
              std::string_view echo_prefix, std::string_view suffix);

    void write_delta(std::string& out, const text::Delta& delta, int output_tokens);
    void push_logprobs(const std::vector<TokenLogprob>& rows);
    void finish(std::string& out, const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens, int reasoning_tokens, int cache_created_tokens);
    void fail(std::string& out, std::string_view message, int output_tokens, int status);

  private:
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    bool include_usage_ = false;
    const text::Tokenizer* tokenizer_ = nullptr;
    std::string suffix_;
    std::size_t text_offset_ = 0;
    std::vector<TokenLogprob> logprobs_pending_;
};

struct AnthropicSse {
    AnthropicSse(std::string_view job_id, std::string_view model_id, int input_tokens);

    void on_prefill_ready(std::string& out, int cached_tokens, int cache_created_tokens);
    void set_cache_usage(int cached_tokens, int cache_created_tokens) noexcept;
    void write_delta(std::string& out, const text::Delta& delta, int output_tokens);
    void finish(std::string& out, const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens, int reasoning_tokens, int cache_created_tokens);
    void fail(std::string& out, std::string_view message, int output_tokens, int status);

  private:
    enum class Block : uint8_t { none, thinking, text, tool };

    void emit(std::string& out, std::string_view event, Json payload);
    void emit_delta(std::string& out, Json delta);
    void open_block(std::string& out, Block next, Json content_block);
    void ensure_started(std::string& out, int cached_tokens, int cache_created_tokens);
    void close_block(std::string& out);

    std::string job_id_;
    std::string model_id_;
    int prompt_tokens_ = 0;
    int cached_tokens_ = 0;
    int cache_created_tokens_ = 0;
    bool started_ = false;
    Block block_ = Block::none;
    bool emitted_any_block_ = false;
    int block_index_ = -1;
    int active_tool_index_ = -1;
};

struct ResponsesSse {
    ResponsesSse(std::string& out, std::string_view job_id, int64_t created,
                 std::string_view model_id, int input_tokens);

    void write_delta(std::string& out, const text::Delta& delta, int output_tokens);
    void finish(std::string& out, const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens, int reasoning_tokens, int cache_created_tokens);
    void fail(std::string& out, std::string_view message, int output_tokens, int status);

  private:
    enum class Item : uint8_t { none, reasoning, message, function_call };

    void send_typed(std::string& out, std::string_view event, Json payload);
    void open_message_item(std::string& out);
    void close_item(std::string& out, std::string_view item_status = "completed");

    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    Item item_ = Item::none;
    int output_index_ = -1;
    int active_tool_index_ = -1;
    int sequence_ = 0;
    std::string active_item_id_;
    std::string item_reasoning_;
    std::string item_text_;
    text::ToolCall item_tool_;
    std::unordered_set<int> closed_tool_indices_;
    Json completed_output_ = Json::array();
};

class SseWriter {
  public:
    SseWriter(ApiProtocol protocol, std::string& out, std::string_view job_id, int64_t created,
              std::string_view model_id, int input_tokens, bool include_usage,
              const text::Tokenizer* tokenizer = nullptr, std::string_view echo_prefix = {},
              std::string_view suffix = {});

    void on_prefill_ready(std::string& out, int cached_tokens, int cache_created_tokens);
    void set_cache_usage(int cached_tokens, int cache_created_tokens) noexcept;
    void write_delta(std::string& out, const text::Delta& delta, int output_tokens);
    void push_logprobs(const std::vector<TokenLogprob>& rows);
    void finish(std::string& out, const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens = 0, int reasoning_tokens = 0, int cache_created_tokens = 0);
    void fail(std::string& out, std::string_view message, int output_tokens, int status = 500);

  private:
    using Impl = std::variant<OpenAiSse, LegacySse, AnthropicSse, ResponsesSse>;
    Impl impl_;
};

const std::string* string_at(const Json& object, const char* key);
bool parse_json_object(std::string_view raw, bool allow_empty, bool zdr, Json& out,
                       std::string& error_out, int max_depth = 64);
std::string flatten_text_blocks(const Json& content, const char* param);
Json normalize_tool_content(const Json& content, const char* param, bool allow_responses_types,
                            std::string_view error_prefix = {});
Json make_function_tool(const Json& t, const char* schema_key, const char* param);
Json make_named_tool_choice(std::string_view name);
void flush_pending_assistant(Json& pending_calls, Json& out_messages);

std::string sse_frame(std::string_view payload);
std::string sse_event_frame(std::string_view event, const Json& payload);

Json anthropic_to_chat_body(const Json& body, bool require_max_tokens = true,
                            CacheBreakpointPlan* cache_plan_out = nullptr);
Json responses_to_chat_body(const Json& body);

std::string anthropic_stop_reason(const std::optional<std::string>& finish_reason,
                                  bool has_stop_sequence = false);
Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens,
                            int output_tokens, int cached_tokens = 0,
                            int cache_created_tokens = 0);
Json anthropic_error_body(int status, std::string_view message);

Json responses_object_json(std::string_view id, int64_t created, std::string_view model_id,
                           const text::Completion& result, int input_tokens,
                           int output_tokens, std::string_view status = "completed",
                           int cached_tokens = 0);

std::string normalize_default_effort(std::string_view raw);
int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens, bool has_tools = false,
                              int thinking_max_tokens = 0) noexcept;
HttpResponse make_json_response(int status, const Json& body,
                                std::vector<std::pair<std::string, std::string>> headers = {});

Json protocol_error_body(ApiProtocol protocol, int status, std::string_view message,
                         const std::optional<std::string>& param = std::nullopt);
Json protocol_completion_json(ApiProtocol protocol, std::string_view id, int64_t created,
                              std::string_view model_id, const text::Completion& result,
                              int input_tokens, int output_tokens, int cached_tokens = 0,
                              const std::vector<TokenLogprob>* logprobs = nullptr,
                              const text::Tokenizer* tokenizer = nullptr,
                              int cache_created_tokens = 0,
                              std::string_view echo_prefix = {}, std::string_view suffix = {});

}  // namespace seppia::serve
