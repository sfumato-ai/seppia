#pragma once

#include "text/chat_internal.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::text {

enum class ChannelKind : uint8_t { none = 0, thinking, content, tool };

struct BacktickState {
    uint8_t inline_ticks = 0;
    bool in_fence = false;
    bool at_line_start = true;
    bool prev_backslash = false;
    uint8_t pending_run = 0;

    void reset() noexcept { *this = BacktickState{}; }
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
                return inline_ticks == 0u || inline_ticks != pending_run;
            }
        }
        return in_fence || inline_ticks > 0u;
    }
};

static_assert(std::is_trivially_copyable_v<BacktickState>);

[[nodiscard]] std::string_view extract_recipient(std::string_view header,
                                                 std::string_view recipient_prefix) noexcept;
[[nodiscard]] bool is_thinking_recipient(std::string_view header,
                                         std::string_view recipient_prefix,
                                         std::string_view thinking_channel) noexcept;
[[nodiscard]] ChannelKind classify_recipient(std::string_view recipient,
                                             const ChatDialect& dialect,
                                             bool parse_tool_calls) noexcept;

enum class ThinkMode : uint8_t { tag = 0, recipient };

struct ThinkConfig {
    ThinkMode mode = ThinkMode::tag;
    int budget_tokens = 0;
    int loop_ngram_tokens = 0;
    int max_new_tokens = 0;
    int32_t open_token = -1;
    int32_t close_token = -1;
    int32_t message_sep_token = -1;
    int32_t nl_token = -1;
    int vocab_size = 0;
    std::string_view recipient_prefix;
    std::string_view thinking_channel;
    std::vector<int32_t> budget_force_seq;
    std::size_t budget_short_pos = 0;
    std::vector<int32_t> loop_force_seq;
    std::size_t loop_short_pos = 0;
    std::vector<int32_t> nl_close_seq;
    bool start_in_thinking = false;
};

class ThinkState {
  public:
    explicit ThinkState(ThinkConfig cfg);

    [[nodiscard]] bool is_forcing_close() const noexcept { return phase_ == Phase::forcing_close; }
    [[nodiscard]] bool is_post_close_ban() const noexcept { return phase_ == Phase::post_close_ban; }
    [[nodiscard]] bool is_loop_cut() const noexcept { return is_loop_cut_; }
    [[nodiscard]] int32_t banned_token() const noexcept { return cfg_.open_token; }
    [[nodiscard]] int vocab_size() const noexcept { return cfg_.vocab_size; }

    [[nodiscard]] bool may_activate_within(int margin) const noexcept;
    [[nodiscard]] int remaining_before_forced_close() const noexcept;
    [[nodiscard]] std::span<const int32_t> pending_forced_tokens() const noexcept;
    [[nodiscard]] int32_t next_forced_token() const noexcept;

    [[nodiscard]] bool can_accept(int32_t token) const noexcept;
    void advance(int32_t token, const Tokenizer& tokenizer, int inner_mark = 0);

    [[nodiscard]] int checkpoint() const noexcept { return static_cast<int>(history_.size()); }
    [[nodiscard]] int rollback_to(int mark);

  private:
    enum class Phase : uint8_t { waiting = 0, thinking, forcing_close, post_close_ban, done };

    struct Step {
        Phase prev_phase = Phase::waiting;
        int prev_think_tokens = 0;
        std::size_t prev_force_pos = 0;
        int inner_mark = 0;
        bool prev_is_loop_cut = false;
        bool prev_use_nl_close = false;
        std::size_t prev_header_len = 0;
        bool has_prev_header_snapshot = false;
        std::string prev_header_snapshot;
        std::size_t prev_think_buf_len = 0;
    };

    bool record_and_detect_loop(int32_t token);
    const std::vector<int32_t>& active_force_seq() const noexcept;

    ThinkConfig cfg_;
    Phase phase_ = Phase::waiting;
    int think_tokens_ = 0;
    std::size_t force_pos_ = 0;
    bool is_loop_cut_ = false;
    bool use_nl_close_ = false;
    std::string header_buf_;
    std::vector<int32_t> think_tokens_buf_;
    std::vector<uint64_t> ngram_hashes_;
    std::vector<Step> history_;
};

namespace detail {
struct StreamDriver;
}

struct ChannelSink {
    detail::StreamDriver* driver = nullptr;
    std::vector<Delta>* out = nullptr;

    void on_reasoning(std::string_view chunk) const;
    void on_content(std::string_view chunk) const;
    void on_enter_inline_think() const;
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
    bool is_in_xml_param_value() const noexcept;
};

static_assert(!std::is_polymorphic_v<ChannelSink>);

class Channels {
  public:
    Channels(const detail::FormatData& fmt, bool parse_think_tags) noexcept;

    bool has_active_probe() const noexcept { return probe_.has_value(); }
    bool probe_token(int32_t token, const ChannelSink& sink);
    void flush_probe(const ChannelSink& sink);

    void feed_token(int32_t token, const ChannelSink& sink);
    void feed(std::string_view chunk, const ChannelSink& sink);
    void flush(const ChannelSink& sink, bool is_truncated = false);
    void on_tool_closed();

    void emit_content(std::string_view chunk, const ChannelSink& sink);
    void flush_inline_think(const ChannelSink& sink);
    void reset_inline_think() noexcept;
    std::size_t pending_bytes() const noexcept;

  private:
    enum class HeaderState : uint8_t { outside, header, body };
    enum class ProbeOrigin : uint8_t { thinking, tool_open, tool_close, think_close };
    enum class RecipState : uint8_t { turn_start, body_reasoning, body_content, body_tool, after_tool };
    enum class RecipPhase : uint8_t { idle, role, prefix, recipient, modifier_key, modifier_value, message_sep };
    enum class CandidateStep : uint8_t { accepted, committed, rejected };

    struct TagProbe {
        ProbeOrigin origin = ProbeOrigin::thinking;
        std::string held;
        std::size_t trigger_tag_bytes = 0;
        int probed_tokens = 0;
        uint8_t expected_ticks = 0;
        uint8_t seen_ticks = 0;
    };

    bool drain_utf8(const ChannelSink& sink);
    void finish_body(const ChannelSink& sink);
    void open_channel_token(detail::ContentTokenKind kind, std::string_view fallback_name,
                            const ChannelSink& sink);
    void emit_decoded_token(int32_t token, bool count_reasoning, const ChannelSink& sink);

    void feed_header_token(int32_t token, const ChannelSink& sink);
    void close_header_body(const ChannelSink& sink, bool is_truncated = false);

    void feed_tag_token(int32_t token, const ChannelSink& sink);
    bool probe_think_close(int32_t token, const ChannelSink& sink);
    void commit_think_close(TagProbe& probe, bool is_hit, int extra_tokens, const ChannelSink& sink);
    void release_probe(const ChannelSink& sink);
    void commit_probe_as_tool(const ChannelSink& sink);
    void close_tag_body(const ChannelSink& sink, bool is_truncated = false, bool flush_utf8 = true);
    void route_tag_content(std::string_view chunk, const ChannelSink& sink);

    void feed_recip_token(int32_t token, const ChannelSink& sink);
    void scan_recip_bytes(std::string_view chunk, const ChannelSink& sink);
    bool try_start_candidate(std::string_view piece, const ChannelSink& sink);
    CandidateStep advance_candidate(std::string_view piece);
    void enter_recip_content(const ChannelSink& sink);
    void emit_candidate_head_and_queue_replay(std::string& replay_buf, std::size_t& replay_pos,
                                              std::string_view failed_piece, const ChannelSink& sink);
    void emit_recip_literal(std::string_view chunk, const ChannelSink& sink);
    void commit_recip_header(const ChannelSink& sink);
    void close_recip_turn(const ChannelSink& sink, bool is_truncated = false);
    void clear_candidate() noexcept;

    const detail::FormatData* fmt_ = nullptr;
    ChatFraming framing_ = ChatFraming::structured_header;

    bool inline_think_enabled_ = false;
    bool inline_think_active_ = false;
    std::string_view inline_think_open_;
    std::string_view inline_think_close_;
    BacktickState inline_think_bt_{};
    std::string inline_think_buf_;

    HeaderState header_state_ = HeaderState::outside;
    ChannelKind channel_ = ChannelKind::none;
    std::vector<int32_t> header_ids_;
    std::string header_;

    BacktickState think_bt_{};
    BacktickState content_bt_{};
    std::string tool_tag_buf_;
    std::optional<TagProbe> probe_;

    std::string_view prefix_full_;
    std::string_view prefix_bare_;
    std::string_view message_sep_;
    std::string_view modifier_prefix_;
    bool allow_bare_switch_ = false;
    RecipState recip_state_ = RecipState::turn_start;
    RecipPhase recip_phase_ = RecipPhase::idle;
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
};

}  // namespace seppia::text
