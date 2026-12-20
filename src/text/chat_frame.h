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

inline constexpr std::size_t k_max_header_tokens = 1024;
inline constexpr std::size_t k_max_recipient_header_bytes = 256;
inline constexpr int k_max_think_tool_probe_tokens = 16;

struct StreamDriver;

struct FrameSink {
    StreamDriver* driver = nullptr;

    void on_reasoning(std::string_view chunk) const;
    void on_content(std::string_view chunk) const;
    void on_tool_begin(ToolFraming framing, std::string_view fallback_name = {}) const;
    bool on_tool_chunk(std::string_view chunk) const;
    void on_tool_end() const;
    void on_body_end() const;
    void on_post_think_close() const;
    void adjust_reasoning_tokens(int delta) const;
    std::string detok_push(int32_t token) const;
    std::string detok_flush() const;
    bool has_tools() const noexcept;
    bool is_stopped() const noexcept;
    bool is_in_think_tag() const noexcept;
};

static_assert(!std::is_polymorphic_v<FrameSink>);

class HeaderFramer {
  public:
    explicit HeaderFramer(const FormatData& fmt) noexcept : fmt_(&fmt) {}

    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink);
    void reset();
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept { return 0; }
    bool in_reasoning() const noexcept { return state_ == State::body && body_kind_ == BodyKind::thinking; }

  private:
    enum class State : uint8_t { outside, header, body };
    enum class BodyKind : uint8_t { none, thinking, content, tool };

    void close_body(const FrameSink& sink);

    const FormatData* fmt_ = nullptr;
    State state_ = State::outside;
    BodyKind body_kind_ = BodyKind::none;
    std::vector<int32_t> header_ids_;
    std::string header_;
};

class TagFramer {
  public:
    explicit TagFramer(const FormatData& fmt) noexcept : fmt_(&fmt) {}

    bool has_active_probe() const noexcept { return probe_.has_value(); }
    bool probe_token(int32_t token, const FrameSink& sink);
    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink);
    void reset();
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept { return tool_tag_buf_.size(); }
    bool in_reasoning() const noexcept { return body_kind_ == BodyKind::thinking; }

  private:
    enum class BodyKind : uint8_t { thinking, content, tool };

    struct ThinkToolProbe {
        std::string held;
        std::size_t open_tag_bytes = 0;
        int token_count = 0;
    };

    void release_probe(const FrameSink& sink);
    void flush_tool_tag_buf(const FrameSink& sink);
    void close_body(const FrameSink& sink);
    void route_content(std::string_view chunk, const FrameSink& sink);

    const FormatData* fmt_ = nullptr;
    BodyKind body_kind_ = BodyKind::content;
    std::string tool_tag_buf_;
    std::optional<ThinkToolProbe> probe_;
};

class RecipientFramer {
  public:
    explicit RecipientFramer(const FormatData& fmt) noexcept;

    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink);
    void reset();
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept {
        return candidate_buf_.size() + inter_turn_ws_.size();
    }
    bool in_reasoning() const noexcept { return state_ == State::body_reasoning; }

  private:
    enum class State : uint8_t {
        turn_start,
        body_reasoning,
        body_content,
        body_tool,
        after_tool,
    };

    enum class HeaderPhase : uint8_t {
        idle,
        prefix,
        recipient,
        modifier_key,
        modifier_value,
        message_sep,
    };

    void scan_bytes(std::string_view chunk, const FrameSink& sink);
    void emit_literal(std::string_view chunk, const FrameSink& sink);
    void abort_candidate(const FrameSink& sink);
    void commit_header(const FrameSink& sink);
    void flush_inter_turn_ws(const FrameSink& sink);
    void clear_candidate() noexcept;
    void update_word_boundary(std::string_view emitted) noexcept;

    const FormatData* fmt_ = nullptr;
    std::string_view prefix_full_;
    std::string_view prefix_bare_;
    std::string_view message_sep_;
    std::string_view modifier_prefix_;
    bool allow_bare_switch_ = false;

    State state_ = State::turn_start;
    HeaderPhase header_phase_ = HeaderPhase::idle;
    bool is_matching_full_prefix_ = false;
    bool is_after_word_char_ = false;
    std::size_t sub_pos_ = 0;
    std::size_t recipient_offset_ = 0;
    std::size_t recipient_len_ = 0;
    std::size_t modifier_len_ = 0;
    std::string candidate_buf_;
    std::string inter_turn_ws_;
};

using Framer = std::variant<HeaderFramer, TagFramer, RecipientFramer>;

}  // namespace seppia::text::detail
