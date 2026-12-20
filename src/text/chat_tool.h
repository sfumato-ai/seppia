#pragma once

#include "text/chat_internal.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace seppia::text::detail {

struct JsonStringTracker {
    bool is_in_string = false;
    bool is_escaped = false;

    void feed(char ch) noexcept {
        if (is_in_string) {
            if (is_escaped) {
                is_escaped = false;
            } else if (ch == '\\') {
                is_escaped = true;
            } else if (ch == '"') {
                is_in_string = false;
            }
        } else if (ch == '"') {
            is_in_string = true;
        }
    }

    void feed(std::string_view chunk) noexcept {
        for (const char ch : chunk) feed(ch);
    }

    void reset() noexcept {
        is_in_string = false;
        is_escaped = false;
    }
};

enum class ToolControlToken : uint8_t {
    call_id_sep = 0,
    args_sep,
};

enum class ToolParseStatus : uint8_t {
    need_more = 0,
    closed,
    limit_reached,
};

struct ToolParseResult {
    ToolParseStatus status = ToolParseStatus::need_more;
    std::string remainder;
};

struct StreamDriver;

struct ToolSink {
    StreamDriver* driver = nullptr;

    int open_call(std::string_view name, std::string_view explicit_id = {}) const;
    void append_args(int call_index, std::string_view args) const;
    bool finish_call() const;
    void emit_fallback_content(std::string_view fallback) const;
    const nlohmann::ordered_json& tools() const noexcept;
};

static_assert(!std::is_polymorphic_v<ToolSink>);

class JsonToolParser {
  public:
    JsonToolParser(std::string fallback_name, std::string_view close_tag,
                   bool close_on_complete_object);

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    void feed_control(ToolControlToken token, const ToolSink& sink);
    bool flush(const ToolSink& sink);
    void reset();
    bool in_json_string() const noexcept { return json_str_.is_in_string; }
    bool at_call_boundary() const noexcept {
        return has_open_brace_ && brace_depth_ == 0 && !json_str_.is_in_string;
    }

  private:
    void consume_payload(std::string_view payload, const ToolSink& sink);
    void flush_pending_args(const ToolSink& sink);

    std::string fallback_name_;
    std::string_view close_tag_;
    bool close_on_complete_object_ = false;
    int call_index_ = -1;
    std::string prefix_buf_;
    std::string pending_args_;
    std::string close_hold_;
    std::optional<std::string> parsed_name_;
    JsonStringTracker json_str_{};
    JsonStringTracker close_scan_str_{};
    bool is_prefix_matched_ = false;
    bool has_open_brace_ = false;
    int brace_depth_ = 0;
};

class TagToolParser {
  public:
    TagToolParser(TagToolSpec tag_spec, std::string_view open_tag, std::string_view close_tag,
                  bool close_on_non_tag_after_invoke);

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    void feed_control(ToolControlToken token, const ToolSink& sink);
    bool flush(const ToolSink& sink);
    void reset();
    bool in_json_string() const noexcept {
        return phase_ == Phase::raw && is_raw_json_ && raw_json_str_.is_in_string;
    }
    bool at_call_boundary() const noexcept;

  private:
    enum class Phase : uint8_t { open, invoke, value, raw };

    enum class StepOutcome : uint8_t { continue_loop, need_more, closed, limit_reached };

    StepOutcome step(const ToolSink& sink);
    void open_invoke(std::string_view name, const ToolSink& sink);
    void emit_param(std::string_view value, const ToolSink& sink);
    bool close_invoke(const ToolSink& sink);
    bool close_raw(std::string_view body, const ToolSink& sink);

    TagToolSpec tag_spec_{};
    std::string_view open_tag_;
    std::string_view close_tag_;
    bool close_on_non_tag_after_invoke_ = false;
    Phase phase_ = Phase::open;
    std::string buf_;
    std::string param_key_;
    std::size_t scanned_bytes_ = 0;
    JsonStringTracker raw_json_str_{};
    bool is_raw_json_ = false;
    bool has_any_invoke_ = false;
    bool has_any_param_ = false;
    std::optional<bool> param_is_string_;
    std::optional<int> active_call_index_;
    std::string active_fn_name_;
    std::string pending_remainder_;
};

class TokenToolParser {
  public:
    TokenToolParser() = default;

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    void feed_control(ToolControlToken token, const ToolSink& sink);
    bool flush(const ToolSink& sink);
    void reset();
    bool in_json_string() const noexcept {
        return phase_ == Phase::args && json_str_.is_in_string;
    }
    bool at_call_boundary() const noexcept { return phase_ == Phase::between_calls; }

  private:
    enum class Phase : uint8_t { name, call_id, args, between_calls };

    bool commit_call(const ToolSink& sink, bool& hit_limit);
    void emit_fallback(const ToolSink& sink);

    Phase phase_ = Phase::name;
    std::string call_id_;
    std::string fn_name_;
    std::string args_buf_;
    int brace_depth_ = 0;
    JsonStringTracker json_str_{};
    bool is_args_started_ = false;
    bool has_open_brace_ = false;
};

using ToolParser = std::variant<std::monostate, JsonToolParser, TagToolParser, TokenToolParser>;

}  // namespace seppia::text::detail
