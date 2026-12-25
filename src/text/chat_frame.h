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
inline constexpr int k_max_tag_probe_tokens = 16;
inline constexpr std::size_t k_max_tag_probe_bytes = 256;

struct StreamDriver;

struct FrameSink {
    StreamDriver* driver = nullptr;
    std::vector<Delta>* out = nullptr;

    void on_reasoning(std::string_view chunk) const;
    void on_content(std::string_view chunk) const;
    void on_tool_begin(ToolFraming framing, std::string_view fallback_name = {}) const;
    void on_tool_chunk(std::string_view chunk) const;
    void on_tool_end(bool is_truncated = false) const;
    void on_body_end() const;
    void on_post_think_close() const;
    void adjust_reasoning_tokens(int delta) const;
    void drain_pending_text() const;
    std::string detok_push(int32_t token) const;
    std::string detok_flush() const;
    bool has_tools() const noexcept;
    bool parse_tool_calls() const noexcept;
    bool is_stopped() const noexcept;
    bool is_in_think_tag() const noexcept;
    bool is_in_xml_param_value() const noexcept;
};

static_assert(!std::is_polymorphic_v<FrameSink>);

struct ThinkBacktickState {
    uint8_t inline_ticks = 0;
    bool in_fence = false;
    bool at_line_start = true;
    bool prev_backslash = false;
    uint8_t pending_run = 0;

    void reset() noexcept { *this = ThinkBacktickState{}; }
    void advance(std::string_view text) noexcept;
    uint8_t open_inline_ticks_at_end() const noexcept {
        return (!in_fence && inline_ticks == 0u && (pending_run == 1u || pending_run == 2u))
                   ? pending_run
                   : uint8_t{0};
    }
    bool in_code_span_before_non_tick() const noexcept {
        if (pending_run > 0u) {
            if (pending_run >= 3u && at_line_start) return !in_fence;
            if (!in_fence && (pending_run == 1u || pending_run == 2u)) {
                if (inline_ticks == 0u) return true;
                if (inline_ticks == pending_run) return false;
                return true;
            }
        }
        return in_fence || inline_ticks > 0u;
    }
};

static_assert(std::is_trivially_copyable_v<ThinkBacktickState>);

class HeaderFramer {
  public:
    explicit HeaderFramer(const FormatData& fmt) noexcept : fmt_(&fmt) {}

    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink, bool is_truncated = false);
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept { return 0; }

  private:
    enum class State : uint8_t { outside, header, body };
    enum class BodyKind : uint8_t { none, thinking, content, tool };

    void close_body(const FrameSink& sink, bool is_truncated = false);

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
    void flush_probe(const FrameSink& sink);
    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink, bool is_truncated = false);
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept {
        std::size_t bytes = tool_tag_buf_.size();
        if (probe_.has_value()) {
            bytes += probe_->held.size() + static_cast<std::size_t>(probe_->seen_ticks);
        }
        return bytes;
    }

  private:
    enum class BodyKind : uint8_t { thinking, content, tool };
    enum class ProbeOrigin : uint8_t { thinking, tool_open, tool_close, think_close };

    struct TagProbe {
        ProbeOrigin origin = ProbeOrigin::thinking;
        std::string held;
        std::size_t trigger_tag_bytes = 0;
        int probed_tokens = 0;
        uint8_t expected_ticks = 0;
        uint8_t seen_ticks = 0;
    };

    bool probe_think_close(int32_t token, const FrameSink& sink);
    void commit_think_close_hit(TagProbe& probe, int extra_tokens, const FrameSink& sink);
    void commit_think_close_miss(const TagProbe& probe, const FrameSink& sink);
    void release_probe(const FrameSink& sink);
    void commit_probe_as_tool(const FrameSink& sink);
    void flush_tool_tag_buf(const FrameSink& sink);
    void close_body(const FrameSink& sink, bool is_truncated = false, bool flush_utf8 = true);
    void route_content(std::string_view chunk, const FrameSink& sink);

    const FormatData* fmt_ = nullptr;
    BodyKind body_kind_ = BodyKind::content;
    ThinkBacktickState think_bt_{};
    ThinkBacktickState content_bt_{};
    std::string tool_tag_buf_;
    std::optional<TagProbe> probe_;
};

class RecipientFramer {
  public:
    explicit RecipientFramer(const FormatData& fmt) noexcept;

    void feed_token(int32_t token, const FrameSink& sink);
    void feed(std::string_view chunk, const FrameSink& sink);
    void flush(const FrameSink& sink, bool is_truncated = false);
    void on_tool_closed();
    std::size_t pending_bytes() const noexcept {
        return candidate_buf_.size() + inter_turn_whitespace_.size();
    }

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
        role,
        prefix,
        recipient,
        modifier_key,
        modifier_value,
        message_sep,
    };

    enum class CandidateStep : uint8_t {
        accepted,
        committed,
        rejected,
    };

    void scan_bytes(std::string_view chunk, const FrameSink& sink);
    bool try_start_candidate(std::string_view piece, const FrameSink& sink);
    CandidateStep advance_candidate(std::string_view piece);
    void emit_candidate_head_and_queue_replay(std::string& replay_buf, std::size_t& replay_pos,
                                              std::string_view failed_piece, const FrameSink& sink);
    void emit_literal(std::string_view chunk, const FrameSink& sink);
    void commit_header(const FrameSink& sink);
    void close_turn(const FrameSink& sink, bool is_truncated = false);
    void flush_inter_turn_whitespace(const FrameSink& sink);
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
    bool token_emitted_reasoning_ = false;
    bool token_committed_header_ = false;
    int candidate_reasoning_tokens_ = 0;
    std::size_t match_offset_bytes_ = 0;
    std::size_t recipient_offset_bytes_ = 0;
    std::size_t recipient_bytes_ = 0;
    std::size_t modifier_bytes_ = 0;
    std::string candidate_buf_;
    std::string inter_turn_whitespace_;
    ThinkBacktickState body_bt_{};
};

using Framer = std::variant<HeaderFramer, TagFramer, RecipientFramer>;

}  // namespace seppia::text::detail
