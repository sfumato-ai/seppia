#pragma once

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::weights::gguf {
class File;
}

namespace seppia::text {

inline constexpr std::string_view k_effort_levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};

enum class ChatFraming : uint8_t {
    structured_header = 0,
    inline_tags,
    recipient_header,
};

enum class EffortMode : uint8_t {
    passthrough = 0,
    quantized_four_tier,
    three_tier_lhm,
    four_tier_lmhx,
};

enum class ToolFraming : uint8_t {
    structured_channel = 0,
    inline_xml = 1,
    control_token_json = 2,
};

enum class CallIdStyle : uint8_t {
    call_hex24 = 0,
    alnum9 = 1,
};

struct CallIdGen {
    enum class Mode : uint8_t {
        random = 0,
        sequence = 1,
        fixed = 2,
    };

    Mode mode = Mode::random;
    CallIdStyle style = CallIdStyle::call_hex24;
    std::string prefix = "call_";
    uint64_t next = 0;

    std::string operator()();
};

struct TagToolSpec {
    std::string_view invoke_open;
    std::string_view invoke_name_close;
    std::string_view invoke_close;
    std::string_view param_open;
    std::string_view param_name_close;
    std::string_view param_close;
    std::string_view param_string_true_attr;
    std::string_view param_string_false_attr;
    bool unwrap_param_newlines = true;
    bool collapse_repeated_invoke_name = false;

    constexpr bool active() const noexcept {
        return !invoke_open.empty() && !invoke_name_close.empty() && !invoke_close.empty() &&
               !param_open.empty() && !param_name_close.empty() && !param_close.empty();
    }
};

static_assert(std::is_trivially_copyable_v<TagToolSpec>);

struct ChatDialect {
    std::string_view name;
    ChatFraming framing = ChatFraming::structured_header;
    EffortMode effort_mode = EffortMode::passthrough;

    bool strip_generation_tags = false;
    bool require_template = false;
    bool add_generation_prompt = false;
    bool normalize_content_parts = false;
    bool trim_stream_text = false;
    bool strip_leading_newline_after_think = false;

    std::string_view probe_token;
    std::string_view probe_token_alt;

    std::string_view turn_open;
    std::string_view turn_close;
    std::string_view text_channel;
    std::string_view thinking_channel;
    std::string_view tool_json_channel;
    std::string_view tool_text_channel;
    std::string_view tool_error_channel;

    std::string_view think_open;
    std::string_view think_close;
    std::string_view tool_open;
    std::string_view tool_close;

    std::array<std::string_view, 5> required_stops{};
    std::array<std::string_view, 2> optional_stops{};
    std::array<std::string_view, 2> grammar_hard_stops{};

    std::string_view image_placeholder;
    int32_t fallback_image_placeholder_id = -1;
    std::string_view fallback_template{};
    std::array<std::string_view, 2> required_template_tokens{};
    TagToolSpec tag_tools{};
    ToolFraming tool_framing = ToolFraming::structured_channel;
    std::string_view tool_args_sep{};
    std::string_view tool_call_id_sep{};

    std::string_view recipient_prefix{};
    std::string_view message_sep{};
    std::string_view header_modifier_prefix{};
    std::string_view structured_output_header{};
    bool allow_bare_recipient_switch = false;
    bool inject_json_schema_in_system = false;
    std::string_view image_start{};
    std::string_view image_end{};
    CallIdStyle call_id_style = CallIdStyle::call_hex24;
};

static_assert(std::is_trivially_copyable_v<ChatDialect>);
static_assert(std::is_aggregate_v<ChatDialect>);

struct ChatError : std::runtime_error {
    std::string param;
    explicit ChatError(const std::string& message, std::string param_name = "messages")
        : std::runtime_error(message), param(std::move(param_name)) {}
};

struct ChatOptions {
    nlohmann::ordered_json reasoning_effort;
    nlohmann::ordered_json enable_thinking = true;
    nlohmann::ordered_json template_kwargs = nlohmann::ordered_json::object();
    bool force_tool_call = false;
    bool constrain_json = false;
    std::string response_json_schema;
    uint64_t tenant_ns = 0;
    bool cache_prompt = true;
};

struct StreamOptions {
    std::vector<std::string> stop;
    CallIdGen call_id;
    bool accumulate = true;
    bool parse_think_tags = false;
    bool parallel_tool_calls = true;
    bool parse_tool_calls = true;
    bool raw_passthrough = false;
    nlohmann::ordered_json tools;
};

struct RenderedPrompt {
    std::vector<int32_t> ids;
    std::string text;
    std::vector<int32_t> prefill_ids;
    int gen_prompt_tokens = 0;
    int trailing_turn_tokens = 0;
};

struct ToolCallDelta {
    int index = 0;
    std::optional<std::string> id;
    std::optional<std::string> name;
    std::string arguments;
    bool operator==(const ToolCallDelta&) const = default;
};

struct Delta {
    std::string reasoning_content;
    std::string content;
    std::optional<ToolCallDelta> tool_call;
    bool operator==(const Delta&) const = default;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
    bool operator==(const ToolCall&) const = default;
};

struct Completion {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::optional<std::string> finish_reason;
    std::optional<std::string> stop_sequence;
    int reasoning_tokens = 0;
};

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas);
nlohmann::ordered_json normalize_effort(const nlohmann::ordered_json& effort);

namespace detail {
struct FormatData;
struct StreamDriver;
}

class StreamParser {
  public:
    ~StreamParser() noexcept;
    StreamParser(StreamParser&&) noexcept;
    StreamParser& operator=(StreamParser&&) noexcept;
    StreamParser(const StreamParser&) = delete;
    StreamParser& operator=(const StreamParser&) = delete;

    void feed(int32_t token, std::vector<Delta>& out);
    std::vector<Delta> feed(int32_t token);
    void finish(std::vector<Delta>& out);
    std::vector<Delta> finish();

    bool finished() const noexcept;
    Completion result() const;
    int num_tokens() const noexcept;
    int reasoning_tokens() const noexcept;
    const std::optional<std::string>& finish_reason() const noexcept;
    const std::optional<std::string>& stop_sequence() const noexcept;
    std::size_t pending_utf8_bytes() const noexcept;
    std::size_t held_stop_bytes() const noexcept;
    std::size_t pending_tag_bytes() const noexcept;

  private:
    friend class ChatFormat;

    StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options);
    void reset_counters_after_prefill() noexcept;

    std::unique_ptr<detail::StreamDriver> driver_;
};

class ChatFormat {
  public:
    static const ChatDialect* match_dialect(const Tokenizer& tokenizer,
                                            std::span<const ChatDialect> dialects) noexcept;
    static ChatFormat load(const std::filesystem::path& model_path, const ChatDialect& dialect,
                           std::string_view template_override = {});
    static ChatFormat load(const std::filesystem::path& model_path,
                           std::span<const ChatDialect> dialects,
                           std::string_view template_override = {});
    static ChatFormat from_gguf(const weights::gguf::File& file, const ChatDialect& dialect);
    static ChatFormat from_gguf(const weights::gguf::File& file, std::span<const ChatDialect> dialects);
    static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                 const ChatDialect& dialect);
    static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                 std::span<const ChatDialect> dialects);

    RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                          const ChatOptions& options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, StreamOptions options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop = {},
                        CallIdGen call_id = {}) const;
    Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids = {},
                     std::vector<std::string> stop = {}, CallIdGen call_id = {}) const;
    struct GrammarSpec {
        ChatFraming framing = ChatFraming::structured_header;
        std::optional<int32_t> trigger_token;
        std::vector<int32_t> trigger_sequence;
        std::vector<int32_t> structured_trigger_sequence;
        std::optional<int32_t> soft_stop_token;
        std::vector<int32_t> hard_stop_ids;
        std::optional<int32_t> think_open_token;
        std::optional<int32_t> think_close_token;
        std::optional<int32_t> tool_open_token;
        std::optional<int32_t> tool_close_token;
        std::optional<int32_t> turn_open_token;
        std::optional<int32_t> tool_json_channel_token;
        std::string_view tool_open;
        std::string_view tool_close;
        TagToolSpec tag_tools{};
        ToolFraming tool_framing = ToolFraming::structured_channel;
        std::optional<int32_t> tool_args_sep_token;
        std::optional<int32_t> tool_call_id_sep_token;
        std::optional<int32_t> message_sep_token;
        std::string_view recipient_prefix;
        std::string_view thinking_channel;
        std::string_view text_channel;
        bool allow_bare_recipient_switch = false;
        CallIdStyle call_id_style = CallIdStyle::call_hex24;
    };

    std::vector<int32_t> stop_ids() const;
    std::vector<int32_t> no_thinking_prefill() const;
    GrammarSpec grammar_spec() const;
    void clear_render_cache() const noexcept;
    std::string decode(std::span<const int32_t> ids) const;
    const Tokenizer& tokenizer() const;
    const ChatDialect& dialect() const noexcept;
    int32_t image_placeholder_id() const noexcept;
    int32_t image_start_id() const noexcept;
    int32_t image_end_id() const noexcept;

  private:
    static ChatFormat from_parts_impl(Tokenizer tokenizer, const std::string& chat_template,
                                      const ChatDialect& dialect, bool explicit_override);
    static ChatFormat load_override(Tokenizer tokenizer, const ChatDialect& dialect,
                                    std::string_view trimmed_override);
    explicit ChatFormat(std::shared_ptr<const detail::FormatData> data) : data_(std::move(data)) {}
    std::shared_ptr<const detail::FormatData> data_;
};

}  // namespace seppia::text
