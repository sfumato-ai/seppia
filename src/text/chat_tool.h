#pragma once

#include "text/chat_internal.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::text::detail {

struct JsonStringState {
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
    std::vector<Delta>* out = nullptr;

    int open_call(std::string_view name, std::string_view explicit_id = {}) const;
    void append_args(int call_index, std::string_view args) const;
    bool finish_call() const;
    void emit_fallback_content(std::string_view fallback) const;
    void emit_remainder(std::string remainder) const;
    const nlohmann::ordered_json& tools() const noexcept;
};


class JsonToolParser {
  public:
    JsonToolParser(std::string fallback_name, std::string_view close_tag,
                   bool close_on_complete_object);

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    bool flush(const ToolSink& sink, bool is_truncated = false);
    void reset();
    bool in_json_string() const noexcept { return json_str_.is_in_string; }

  private:
    void consume_payload(std::string_view payload, const ToolSink& sink);
    void stream_args_object(std::string_view chunk, const ToolSink& sink);

    std::string fallback_name_;
    std::string_view close_tag_;
    bool close_on_complete_object_ = false;
    int call_index_ = -1;
    std::string prefix_buf_;
    std::string close_hold_;
    JsonStringState json_str_{};
    JsonStringState close_scan_str_{};
    JsonStringState args_str_{};
    bool is_prefix_matched_ = false;
    bool defer_to_full_parse_ = false;
    bool args_object_closed_ = false;
    bool has_open_brace_ = false;
    int brace_depth_ = 0;
    int args_brace_depth_ = 0;
};

class TagToolParser {
  public:
    TagToolParser(TagToolSpec tag_spec, std::string_view open_tag, std::string_view close_tag,
                  bool close_on_non_tag_after_invoke);

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    bool flush(const ToolSink& sink, bool is_truncated = false);
    void reset();
    bool in_json_string() const noexcept {
        return phase_ == Phase::raw && is_raw_json_ && raw_json_str_.is_in_string;
    }
    bool is_in_param_value() const noexcept { return phase_ == Phase::value; }

  private:
    enum class Phase : uint8_t { open, invoke, value, raw };
    enum class StepOutcome : uint8_t { continue_loop, need_more, closed, limit_reached };
    enum class CloseVerdict : uint8_t { no_candidate, need_more, confirm_close, reject_literal };

    struct ValueScanState {
        std::size_t scanned_bytes = 0;
        std::size_t depth_scanned_bytes = 0;
        int inner_tool_depth = 0;
        int inner_invoke_depth = 0;
        int inner_param_depth = 0;
        int same_line_param_depth = 0;
        char last_flushed_char = '\0';

        void reset() noexcept { *this = ValueScanState{}; }
        bool is_nested() const noexcept { return inner_tool_depth > 0 || inner_invoke_depth > 0; }
    };

    std::size_t max_tag_bytes() const noexcept;
    StepOutcome step_raw(const ToolSink& sink);
    StepOutcome step_value(const ToolSink& sink, bool is_eof);
    StepOutcome step_open(const ToolSink& sink);
    StepOutcome step_invoke(const ToolSink& sink);
    void update_nesting_depth(std::size_t scan_limit) noexcept;
    void flush_streaming_prefix(std::size_t limit, const ToolSink& sink);
    CloseVerdict validate_close_tail(std::string_view after_close, bool nested_active,
                                     bool is_eof) const;
    CloseVerdict validate_invoke_tail(std::string_view after_invoke, bool nested_active,
                                      bool is_eof) const;
    struct ParamCloseProbe {
        std::string_view after_param_open;
        std::string_view param_name;
        std::size_t probe_bytes = 0;
        bool has_string_attr = false;
        bool nested_active = false;
        bool has_explicit_close = false;
        bool is_eof = false;
    };

    CloseVerdict validate_next_param(const ParamCloseProbe& probe,
                                     const nlohmann::ordered_json& tools) const;
    CloseVerdict classify_value_close(std::size_t pos, std::string_view matched_tag, bool is_eof,
                                      const nlohmann::ordered_json& tools) const;
    void open_invoke(std::string_view name, const ToolSink& sink);
    void begin_streaming_string(const ToolSink& sink);
    void finish_streaming_string(std::string_view tail, const ToolSink& sink);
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
    ValueScanState scan_{};
    JsonStringState raw_json_str_{};
    bool is_raw_json_ = false;
    bool has_any_invoke_ = false;
    bool has_any_param_ = false;
    bool is_streaming_string_ = false;
    bool is_probing_nullable_string_ = false;
    bool has_checked_leading_nl_ = false;
    std::optional<bool> param_is_string_;
    std::optional<int> active_call_index_;
    std::string active_fn_name_;
    std::vector<std::string> seen_params_;
    std::string pending_remainder_;
};

class TokenToolParser {
  public:
    TokenToolParser() = default;

    ToolParseResult feed(std::string_view chunk, const ToolSink& sink);
    void feed_control(ToolControlToken token);
    bool flush(const ToolSink& sink, bool is_truncated = false);
    void reset();
    bool in_json_string() const noexcept {
        return phase_ == Phase::args && json_str_.is_in_string;
    }

  private:
    enum class Phase : uint8_t { name, call_id, args, between_calls };

    bool commit_call(const ToolSink& sink, bool& hit_limit, bool is_truncated = false);
    void emit_fallback(const ToolSink& sink);

    Phase phase_ = Phase::name;
    std::string call_id_;
    std::string fn_name_;
    std::string args_buf_;
    int brace_depth_ = 0;
    JsonStringState json_str_{};
    bool is_args_started_ = false;
    bool has_open_brace_ = false;
};

using ToolParser = std::variant<std::monostate, JsonToolParser, TagToolParser, TokenToolParser>;

}  // namespace seppia::text::detail
