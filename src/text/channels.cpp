#include "text/channels.h"

#include "core/check.h"
#include "text/limits.h"
#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace seppia::text {
namespace {

namespace uni = unicode;

bool is_header_ident_byte(char ch) noexcept {
    const unsigned char u = static_cast<unsigned char>(ch);
    return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || (u >= '0' && u <= '9') ||
           u == '_' || u == '.' || u == ':' || u == '/' || u == '-';
}

bool is_unicode_word_codepoint(std::int32_t cp) noexcept {
    if (cp == '_') return true;
    const utf8proc_category_t cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LL ||
           cat == UTF8PROC_CATEGORY_LT || cat == UTF8PROC_CATEGORY_LM ||
           cat == UTF8PROC_CATEGORY_LO || cat == UTF8PROC_CATEGORY_ND ||
           cat == UTF8PROC_CATEGORY_NL || cat == UTF8PROC_CATEGORY_NO;
}

std::int32_t decode_utf8_at(std::string_view input, std::size_t pos, std::size_t& out_len) noexcept {
    if (pos >= input.size()) {
        out_len = 0;
        return 0;
    }
    utf8proc_int32_t cp = -1;
    const utf8proc_ssize_t n = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(input.data() + pos),
        static_cast<utf8proc_ssize_t>(input.size() - pos), &cp);
    if (n <= 0 || cp < 0) {
        out_len = 1;
        return 0xFFFD;
    }
    out_len = static_cast<std::size_t>(n);
    return static_cast<std::int32_t>(cp);
}

bool is_ascii_whitespace(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

std::size_t count_leading_ticks(std::string_view sv) noexcept {
    std::size_t n = 0;
    while (n < sv.size() && sv[n] == '`') ++n;
    return n;
}

uint64_t hash_ngram(const int32_t* tokens, int count) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ull;
        h *= 0x100000001b3ull;
    }
    return h;
}

enum class InvokeHeaderMatch : uint8_t { incomplete, matched, rejected };

InvokeHeaderMatch match_invoke_header(std::string_view after_open, const TagToolSpec& tag_spec) {
    if (after_open.size() < tag_spec.invoke_open.size()) {
        return tag_spec.invoke_open.starts_with(after_open) ? InvokeHeaderMatch::incomplete
                                                            : InvokeHeaderMatch::rejected;
    }
    if (!after_open.starts_with(tag_spec.invoke_open)) return InvokeHeaderMatch::rejected;
    const std::string_view name_tail = after_open.substr(tag_spec.invoke_open.size());
    const std::size_t close_pos = name_tail.find(tag_spec.invoke_name_close);
    const std::string_view scan_span =
        close_pos == std::string_view::npos ? name_tail : name_tail.substr(0, close_pos);
    for (const char ch : scan_span) {
        if (ch == '\r' || ch == '\n' || ch == '<') return InvokeHeaderMatch::rejected;
    }
    if (close_pos == std::string_view::npos) return InvokeHeaderMatch::incomplete;
    return uni::py_strip(scan_span).empty() ? InvokeHeaderMatch::rejected : InvokeHeaderMatch::matched;
}

std::string_view strip_leading_spaces(std::string_view s) noexcept {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    return s;
}

}  // namespace

void BacktickState::advance(std::string_view text) noexcept {
    for (const char ch : text) {
        if (ch == '`') {
            if (prev_backslash && pending_run == 0u && inline_ticks == 0u && !in_fence) {
                prev_backslash = false;
                at_line_start = false;
            } else {
                prev_backslash = false;
                if (pending_run < 3u) ++pending_run;
            }
            continue;
        }
        if (pending_run > 0u) {
            if (pending_run >= 3u && at_line_start) {
                in_fence = !in_fence;
                inline_ticks = 0u;
            } else if (!in_fence && (pending_run == 1u || pending_run == 2u)) {
                if (inline_ticks == 0u) inline_ticks = pending_run;
                else if (inline_ticks == pending_run) inline_ticks = 0u;
            }
            pending_run = 0u;
            at_line_start = false;
        }
        if (ch == '\\') {
            prev_backslash = !prev_backslash;
            at_line_start = false;
        } else {
            prev_backslash = false;
            if (ch == '\n') {
                inline_ticks = 0u;
                at_line_start = true;
            } else if (ch != ' ' && ch != '\t' && ch != '\r') {
                at_line_start = false;
            }
        }
    }
}

std::string_view extract_recipient(std::string_view header,
                                   std::string_view recipient_prefix) noexcept {
    std::string_view s = strip_leading_spaces(header);
    if (s.starts_with("assistant") &&
        (s.size() == 9u || s[9] == ' ' ||
         (!recipient_prefix.empty() && s.substr(9).starts_with(recipient_prefix)))) {
        s.remove_prefix(9);
    }
    s = strip_leading_spaces(s);
    const std::string_view bare = strip_leading_spaces(recipient_prefix);
    if (!bare.empty() && s.starts_with(bare)) s.remove_prefix(bare.size());
    return s;
}

bool is_thinking_recipient(std::string_view header, std::string_view recipient_prefix,
                           std::string_view thinking_channel) noexcept {
    if (thinking_channel.empty()) return false;
    const std::string_view bare_pfx = strip_leading_spaces(recipient_prefix);
    if (bare_pfx.empty()) return false;
    const std::size_t pos = header.rfind(bare_pfx);
    if (pos == std::string_view::npos) return false;
    std::string_view target = header.substr(pos + bare_pfx.size());
    const std::size_t sp = target.find_first_of(" \t\r\n");
    if (sp != std::string_view::npos) target = target.substr(0, sp);
    return target == thinking_channel;
}

ChannelKind classify_recipient(std::string_view recipient, const ChatDialect& dialect,
                               bool parse_tool_calls) noexcept {
    if ((!dialect.text_channel.empty() && recipient == dialect.text_channel) ||
        (!dialect.tool_text_channel.empty() && recipient == dialect.tool_text_channel)) {
        return ChannelKind::content;
    }
    if (!dialect.thinking_channel.empty() && recipient == dialect.thinking_channel) {
        return ChannelKind::thinking;
    }
    return parse_tool_calls ? ChannelKind::tool : ChannelKind::content;
}

ThinkState::ThinkState(ThinkConfig cfg)
    : cfg_(std::move(cfg)), phase_(cfg_.start_in_thinking ? Phase::thinking : Phase::waiting) {
    SEPPIA_CHECK(!cfg_.budget_force_seq.empty() && !cfg_.loop_force_seq.empty(),
                 "thinking_guard: invalid force sequence");
    if (cfg_.mode == ThinkMode::tag) {
        SEPPIA_CHECK(cfg_.budget_force_seq.back() == cfg_.close_token &&
                         cfg_.loop_force_seq.back() == cfg_.close_token,
                     "thinking_guard: invalid tag force sequence");
    }
}

bool ThinkState::may_activate_within(int margin) const noexcept {
    if (cfg_.budget_tokens <= 0) return false;
    if (phase_ == Phase::thinking) return (cfg_.budget_tokens - think_tokens_) <= margin;
    return phase_ == Phase::waiting && cfg_.budget_tokens <= margin;
}

int ThinkState::remaining_before_forced_close() const noexcept {
    if (cfg_.budget_tokens <= 0) return -1;
    if (phase_ == Phase::thinking) return std::max(0, cfg_.budget_tokens - think_tokens_);
    return (cfg_.mode == ThinkMode::tag && phase_ == Phase::waiting) ? (cfg_.budget_tokens + 1) : -1;
}

const std::vector<int32_t>& ThinkState::active_force_seq() const noexcept {
    if (use_nl_close_) return cfg_.nl_close_seq;
    return is_loop_cut_ ? cfg_.loop_force_seq : cfg_.budget_force_seq;
}

std::span<const int32_t> ThinkState::pending_forced_tokens() const noexcept {
    if (phase_ != Phase::forcing_close) return {};
    const std::vector<int32_t>& seq = active_force_seq();
    return force_pos_ < seq.size()
               ? std::span<const int32_t>(seq.data() + force_pos_, seq.size() - force_pos_)
               : std::span<const int32_t>{};
}

int32_t ThinkState::next_forced_token() const noexcept { return active_force_seq()[force_pos_]; }

bool ThinkState::can_accept(int32_t token) const noexcept {
    if (phase_ == Phase::forcing_close) return token == active_force_seq()[force_pos_];
    if (phase_ == Phase::post_close_ban) return token != cfg_.open_token;
    return true;
}

bool ThinkState::record_and_detect_loop(int32_t token) {
    think_tokens_buf_.push_back(token);
    const int n = cfg_.loop_ngram_tokens;
    const int total = static_cast<int>(think_tokens_buf_.size());
    if (total < n) {
        ngram_hashes_.push_back(uint64_t{0});
        return false;
    }
    const int cur_start = total - n;
    const uint64_t cur_hash = hash_ngram(think_tokens_buf_.data() + cur_start, n);
    ngram_hashes_.push_back(cur_hash);
    const int min_start = std::max(0, cur_start - limits::k_thinking_loop_window_tokens);
    int prior_matches = 0;
    for (int p = min_start; p < cur_start; ++p) {
        if (ngram_hashes_[static_cast<std::size_t>(p + n - 1)] != cur_hash) continue;
        if (std::equal(think_tokens_buf_.begin() + cur_start, think_tokens_buf_.begin() + total,
                       think_tokens_buf_.begin() + p)) {
            if (cur_start - p <= n || ++prior_matches >= 2) return true;
        }
    }
    return false;
}

void ThinkState::advance(int32_t token, const Tokenizer& tokenizer, int inner_mark) {
    history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_,
                            use_nl_close_, header_buf_.size(), false, {}, think_tokens_buf_.size()});
    Step& cur_step = history_.back();

    if (phase_ == Phase::forcing_close) {
        if (++force_pos_ >= active_force_seq().size()) {
            phase_ = (cfg_.mode == ThinkMode::tag && cfg_.open_token >= 0 && cfg_.vocab_size > 0)
                         ? Phase::post_close_ban
                         : Phase::done;
        }
        return;
    }
    if (phase_ == Phase::post_close_ban || phase_ == Phase::done) return;

    if (phase_ == Phase::waiting) {
        if (cfg_.mode == ThinkMode::tag) {
            if (token == cfg_.open_token) {
                phase_ = Phase::thinking;
                think_tokens_ = 0;
            }
            return;
        }
        const auto reset_header = [&] {
            if (!header_buf_.empty()) {
                cur_step.has_prev_header_snapshot = true;
                cur_step.prev_header_snapshot = std::move(header_buf_);
                header_buf_.clear();
            }
        };
        if (token == cfg_.message_sep_token) {
            if (is_thinking_recipient(header_buf_, cfg_.recipient_prefix, cfg_.thinking_channel)) {
                phase_ = Phase::thinking;
                think_tokens_ = 0;
            }
            reset_header();
        } else if ((cfg_.open_token >= 0 && token == cfg_.open_token) || token == cfg_.close_token) {
            reset_header();
        } else if (!tokenizer.is_special(token)) {
            const std::string_view tok_bytes = tokenizer.token_bytes_view(token);
            if (header_buf_.size() + tok_bytes.size() > limits::k_max_recipient_header_bytes) {
                cur_step.has_prev_header_snapshot = true;
                cur_step.prev_header_snapshot = header_buf_;
            }
            header_buf_.append(tok_bytes);
            if (header_buf_.size() > limits::k_max_recipient_header_bytes) {
                header_buf_.erase(0, header_buf_.size() - limits::k_max_recipient_header_bytes);
            }
        }
        return;
    }

    if (token == cfg_.close_token) {
        phase_ = Phase::done;
        return;
    }
    ++think_tokens_;
    const bool hit_budget = cfg_.budget_tokens > 0 && think_tokens_ >= cfg_.budget_tokens;
    const bool hit_loop = cfg_.loop_ngram_tokens > 0 && record_and_detect_loop(token);
    if (hit_loop) is_loop_cut_ = true;
    if (!hit_budget && !hit_loop) return;

    phase_ = Phase::forcing_close;
    const std::vector<int32_t>& base_seq = is_loop_cut_ ? cfg_.loop_force_seq : cfg_.budget_force_seq;
    const std::size_t short_pos = is_loop_cut_ ? cfg_.loop_short_pos : cfg_.budget_short_pos;
    const int remaining_tokens = cfg_.max_new_tokens - static_cast<int>(history_.size());
    const bool fits_note =
        cfg_.max_new_tokens <= 0 || remaining_tokens >= static_cast<int>(base_seq.size());
    const std::size_t base_pos = fits_note ? 0u : short_pos;
    use_nl_close_ = cfg_.mode == ThinkMode::tag && (base_seq.size() - base_pos) == 1u &&
                    (cfg_.max_new_tokens <= 0 || remaining_tokens >= 2) && cfg_.nl_token >= 0 &&
                    tokenizer.token_bytes_view(token).ends_with('`');
    force_pos_ = use_nl_close_ ? 0u : base_pos;
}

int ThinkState::rollback_to(int mark) {
    const int cur = static_cast<int>(history_.size());
    SEPPIA_CHECK(mark >= 0 && mark <= cur, "thinking_guard: rollback mark out of range");
    if (cfg_.loop_ngram_tokens > 0) {
        SEPPIA_CHECK(ngram_hashes_.size() == think_tokens_buf_.size(),
                     "thinking_guard: hash buffer size mismatch");
    }
    if (mark == cur) return -1;
    if (cfg_.mode == ThinkMode::recipient) {
        for (int i = mark; i < cur; ++i) {
            if (history_[static_cast<std::size_t>(i)].has_prev_header_snapshot) {
                header_buf_ = std::move(history_[static_cast<std::size_t>(i)].prev_header_snapshot);
                break;
            }
        }
    }
    const Step& s = history_[static_cast<std::size_t>(mark)];
    phase_ = s.prev_phase;
    think_tokens_ = s.prev_think_tokens;
    force_pos_ = s.prev_force_pos;
    is_loop_cut_ = s.prev_is_loop_cut;
    use_nl_close_ = s.prev_use_nl_close;
    const int prev_inner_mark = s.inner_mark;
    if (cfg_.mode == ThinkMode::recipient) {
        SEPPIA_CHECK(s.prev_header_len <= header_buf_.size(),
                     "thinking_guard: rollback header snapshot underflow");
        header_buf_.resize(s.prev_header_len);
    }
    if (s.prev_think_buf_len <= think_tokens_buf_.size()) {
        think_tokens_buf_.resize(s.prev_think_buf_len);
        ngram_hashes_.resize(s.prev_think_buf_len);
    }
    history_.resize(static_cast<std::size_t>(mark));
    return prev_inner_mark;
}

Channels::Channels(const detail::FormatData& fmt, bool parse_think_tags) noexcept
    : fmt_(&fmt),
      framing_(fmt.framing()),
      inline_think_enabled_(parse_think_tags),
      inline_think_open_(fmt.think_open_tag()),
      inline_think_close_(fmt.think_close_tag()),
      channel_(fmt.framing() == ChatFraming::inline_tags ? ChannelKind::content : ChannelKind::none),
      prefix_full_(fmt.dialect.recipient_prefix),
      prefix_bare_(detail::lstrip_ascii_spaces(fmt.dialect.recipient_prefix)),
      message_sep_(fmt.dialect.message_sep),
      modifier_prefix_(fmt.dialect.header_modifier_prefix),
      allow_bare_switch_(fmt.dialect.allow_bare_recipient_switch) {}

bool Channels::drain_utf8(const ChannelSink& sink) {
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) {
        feed(tail, sink);
        sink.drain_pending_text();
    }
    return !sink.is_stopped();
}

void Channels::finish_body(const ChannelSink& sink) {
    flush_inline_think(sink);
    reset_inline_think();
    if (!sink.is_stopped()) sink.on_body_end();
}

void Channels::open_channel_token(detail::ContentTokenKind kind, std::string_view fallback_name,
                                  const ChannelSink& sink) {
    const auto begin_tool = [&](ToolFraming tf) {
        if (!sink.parse_tool_calls()) {
            channel_ = ChannelKind::content;
            return;
        }
        channel_ = ChannelKind::tool;
        sink.on_tool_begin(tf, fallback_name);
    };
    switch (kind) {
        case detail::ContentTokenKind::thinking:
            channel_ = ChannelKind::thinking;
            think_bt_.reset();
            break;
        case detail::ContentTokenKind::content:
            channel_ = ChannelKind::content;
            break;
        case detail::ContentTokenKind::tool_json:
            begin_tool(ToolFraming::structured_channel);
            break;
        case detail::ContentTokenKind::tool_tag:
            begin_tool(ToolFraming::inline_xml);
            break;
        case detail::ContentTokenKind::tool_token:
            begin_tool(ToolFraming::control_token_json);
            break;
    }
}

void Channels::emit_decoded_token(int32_t token, bool count_reasoning, const ChannelSink& sink) {
    if (count_reasoning) sink.adjust_reasoning_tokens(1);
    const std::string decoded = sink.detok_push(token);
    if (!decoded.empty()) feed(decoded, sink);
}

void Channels::reset_inline_think() noexcept {
    inline_think_active_ = false;
    inline_think_bt_.reset();
    inline_think_buf_.clear();
}

void Channels::emit_content(std::string_view chunk, const ChannelSink& sink) {
    if (chunk.empty()) return;
    if (!inline_think_enabled_) {
        sink.on_content(chunk);
        return;
    }
    inline_think_buf_.append(chunk);
    std::size_t pos = 0;
    const auto emit_part = [&](std::string_view part) {
        if (inline_think_active_) {
            inline_think_bt_.advance(part);
            sink.on_reasoning(part);
        } else {
            sink.on_content(part);
        }
    };
    while (pos < inline_think_buf_.size() && !sink.is_stopped()) {
        const std::string_view rem(inline_think_buf_.data() + pos, inline_think_buf_.size() - pos);
        const std::string_view target =
            inline_think_active_ ? inline_think_close_ : inline_think_open_;
        const std::size_t hit = rem.find(target);
        if (hit == std::string_view::npos) {
            const std::size_t safe = rem.size() - detail::partial_tag_suffix(rem, target);
            if (safe > 0) {
                emit_part(rem.substr(0, safe));
                pos += safe;
            }
            break;
        }
        if (hit > 0) {
            emit_part(rem.substr(0, hit));
            pos += hit;
        }
        if (sink.is_stopped()) break;
        if (!inline_think_active_) {
            sink.on_enter_inline_think();
            inline_think_active_ = true;
            inline_think_bt_.reset();
            pos += target.size();
            continue;
        }
        const uint8_t open_ticks = inline_think_bt_.open_inline_ticks_at_end();
        if (open_ticks > 0u) {
            const std::string_view after(inline_think_buf_.data() + pos + target.size(),
                                         inline_think_buf_.size() - pos - target.size());
            const std::size_t lead = count_leading_ticks(after);
            if (lead <= static_cast<std::size_t>(open_ticks) && lead == after.size()) break;
            if (lead == static_cast<std::size_t>(open_ticks)) {
                const std::string_view lit(inline_think_buf_.data() + pos,
                                           target.size() + static_cast<std::size_t>(open_ticks));
                emit_part(lit);
                pos += lit.size();
                continue;
            }
        }
        inline_think_active_ = false;
        inline_think_bt_.reset();
        sink.on_post_think_close();
        pos += target.size();
    }
    inline_think_buf_.erase(0, pos);
}

void Channels::flush_inline_think(const ChannelSink& sink) {
    if (inline_think_buf_.empty()) return;
    const std::string leftover = std::move(inline_think_buf_);
    inline_think_buf_.clear();
    if (!inline_think_active_) {
        sink.on_content(leftover);
        return;
    }
    const uint8_t open_ticks = inline_think_bt_.open_inline_ticks_at_end();
    if (open_ticks > 0u && std::string_view(leftover).starts_with(inline_think_close_)) {
        const std::string_view after = std::string_view(leftover).substr(inline_think_close_.size());
        const std::size_t lead = count_leading_ticks(after);
        if (lead != static_cast<std::size_t>(open_ticks) || lead != after.size()) {
            inline_think_active_ = false;
            inline_think_bt_.reset();
            sink.on_post_think_close();
            if (!after.empty()) sink.on_content(after);
            return;
        }
    }
    inline_think_bt_.advance(leftover);
    sink.on_reasoning(leftover);
}

std::size_t Channels::pending_bytes() const noexcept {
    std::size_t total = inline_think_buf_.size();
    if (framing_ == ChatFraming::inline_tags) {
        total += tool_tag_buf_.size();
        if (probe_.has_value()) {
            total += probe_->held.size() + static_cast<std::size_t>(probe_->seen_ticks);
        }
    } else if (framing_ == ChatFraming::recipient_header) {
        total += candidate_buf_.size() + inter_turn_whitespace_.size();
    }
    return total;
}

void Channels::on_tool_closed() {
    if (framing_ == ChatFraming::structured_header) {
        if (header_state_ == HeaderState::body && channel_ == ChannelKind::tool) {
            channel_ = ChannelKind::content;
        }
    } else if (framing_ == ChatFraming::inline_tags) {
        channel_ = ChannelKind::content;
        think_bt_.reset();
        content_bt_.reset();
        tool_tag_buf_.clear();
        probe_.reset();
    } else {
        recip_state_ = RecipState::after_tool;
        is_after_word_char_ = false;
        clear_candidate();
        inter_turn_whitespace_.clear();
        think_bt_.reset();
    }
}

bool Channels::probe_token(int32_t token, const ChannelSink& sink) {
    if (framing_ != ChatFraming::inline_tags || !probe_.has_value()) return false;
    if (probe_->origin == ProbeOrigin::think_close) return probe_think_close(token, sink);
    const detail::FormatData& fmt = *fmt_;
    const TagToolSpec& tag_spec = fmt.dialect.tag_tools;
    if (!tag_spec.active() || fmt.tokenizer.is_special(token) || fmt.stop_ids.contains(token) ||
        fmt.content_kind.contains(token)) {
        const bool closes_tool_body =
            !tag_spec.active() || fmt.stop_ids.contains(token) ||
            (fmt.turn_close_id >= 0 && token == fmt.turn_close_id);
        if (probe_->origin == ProbeOrigin::tool_close && closes_tool_body) {
            probe_.reset();
            close_tag_body(sink);
            return sink.is_stopped();
        }
        release_probe(sink);
        return sink.is_stopped();
    }
    if (probe_->origin == ProbeOrigin::thinking) sink.adjust_reasoning_tokens(1);
    ++probe_->probed_tokens;
    probe_->held += sink.detok_push(token);
    const std::string_view after =
        detail::lstrip_unicode(std::string_view(probe_->held).substr(probe_->trigger_tag_bytes));
    const bool hit_cap = probe_->probed_tokens >= limits::k_max_tag_probe_tokens ||
                         probe_->held.size() > limits::k_max_tag_probe_bytes;
    if (probe_->origin == ProbeOrigin::tool_close) {
        if (!after.empty() || hit_cap) release_probe(sink);
        return true;
    }
    if (probe_->origin == ProbeOrigin::thinking) {
        if (after.size() < tag_spec.invoke_open.size()) {
            if (!tag_spec.invoke_open.starts_with(after) || hit_cap) release_probe(sink);
        } else if (after.starts_with(tag_spec.invoke_open)) {
            commit_probe_as_tool(sink);
        } else {
            release_probe(sink);
        }
        return true;
    }
    const InvokeHeaderMatch match = match_invoke_header(after, tag_spec);
    if (match == InvokeHeaderMatch::matched) commit_probe_as_tool(sink);
    else if (match == InvokeHeaderMatch::rejected || hit_cap) release_probe(sink);
    return true;
}

void Channels::flush_probe(const ChannelSink& sink) {
    if (!probe_.has_value()) return;
    if (probe_->origin == ProbeOrigin::think_close) {
        TagProbe probe = std::move(*probe_);
        probe_.reset();
        commit_think_close(probe, probe.seen_ticks == probe.expected_ticks, 0, sink);
        return;
    }
    if (probe_->origin == ProbeOrigin::tool_close) {
        probe_.reset();
        close_tag_body(sink, false);
        return;
    }
    release_probe(sink);
}

void Channels::feed_token(int32_t token, const ChannelSink& sink) {
    switch (framing_) {
        case ChatFraming::structured_header:
            feed_header_token(token, sink);
            return;
        case ChatFraming::inline_tags:
            feed_tag_token(token, sink);
            return;
        case ChatFraming::recipient_header:
            feed_recip_token(token, sink);
            return;
    }
}

void Channels::feed(std::string_view chunk, const ChannelSink& sink) {
    if (chunk.empty()) return;
    if (framing_ == ChatFraming::structured_header) {
        if (header_state_ != HeaderState::body) return;
        if (channel_ == ChannelKind::thinking) sink.on_reasoning(chunk);
        else if (channel_ == ChannelKind::content) emit_content(chunk, sink);
        else if (channel_ == ChannelKind::tool) sink.on_tool_chunk(chunk);
        return;
    }
    if (framing_ == ChatFraming::inline_tags) {
        if (channel_ == ChannelKind::thinking) {
            think_bt_.advance(chunk);
            sink.on_reasoning(chunk);
        } else if (channel_ == ChannelKind::content) {
            route_tag_content(chunk, sink);
        } else if (channel_ == ChannelKind::tool) {
            sink.on_tool_chunk(chunk);
        }
        return;
    }
    if (recip_state_ == RecipState::body_tool) sink.on_tool_chunk(chunk);
    else scan_recip_bytes(chunk, sink);
}

void Channels::flush(const ChannelSink& sink, bool is_truncated) {
    if (framing_ == ChatFraming::structured_header) {
        close_header_body(sink, is_truncated);
    } else if (framing_ == ChatFraming::inline_tags) {
        if (probe_.has_value()) flush_probe(sink);
        close_tag_body(sink, is_truncated);
    } else {
        close_recip_turn(sink, is_truncated);
    }
}

void Channels::close_header_body(const ChannelSink& sink, bool is_truncated) {
    if (header_state_ != HeaderState::body) {
        if (header_state_ == HeaderState::header) {
            header_state_ = HeaderState::outside;
            header_ids_.clear();
        }
        return;
    }
    if (!drain_utf8(sink)) return;
    if (channel_ == ChannelKind::tool) sink.on_tool_end(is_truncated);
    finish_body(sink);
    header_state_ = HeaderState::outside;
    channel_ = ChannelKind::none;
}

void Channels::feed_header_token(int32_t token, const ChannelSink& sink) {
    const detail::FormatData& fmt = *fmt_;
    if (const auto it = fmt.content_kind.find(token); it != fmt.content_kind.end()) {
        if (header_state_ == HeaderState::body) {
            close_header_body(sink);
            if (sink.is_stopped()) return;
        } else if (header_state_ == HeaderState::header) {
            header_ = fmt.tokenizer.decode_lossy(header_ids_);
        } else {
            header_.clear();
        }
        header_ids_.clear();
        header_state_ = HeaderState::body;
        open_channel_token(it->second, uni::py_strip(header_), sink);
        return;
    }
    if (fmt.tokenizer.is_special(token)) {
        if (fmt.turn_open_id >= 0 && token == fmt.turn_open_id) {
            close_header_body(sink);
            header_state_ = HeaderState::header;
            header_ids_.clear();
        } else if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) {
            close_header_body(sink);
            header_state_ = HeaderState::outside;
        }
        return;
    }
    if (header_state_ == HeaderState::header) {
        if (header_ids_.size() < limits::k_max_header_tokens) header_ids_.push_back(token);
    } else if (header_state_ == HeaderState::body) {
        emit_decoded_token(token, channel_ == ChannelKind::thinking || inline_think_active_, sink);
    }
}

void Channels::commit_think_close(TagProbe& probe, bool is_hit, int extra_tokens,
                                  const ChannelSink& sink) {
    if (is_hit) {
        sink.adjust_reasoning_tokens(1 + probe.probed_tokens + extra_tokens);
        std::string committed = std::move(probe.held);
        committed.append(static_cast<std::size_t>(probe.seen_ticks), '`');
        feed(committed, sink);
        sink.drain_pending_text();
        return;
    }
    close_tag_body(sink);
    if (sink.is_stopped()) return;
    channel_ = ChannelKind::content;
    sink.on_post_think_close();
    if (probe.seen_ticks > 0u) {
        const std::string ticks(static_cast<std::size_t>(probe.seen_ticks), '`');
        feed(ticks, sink);
        sink.drain_pending_text();
    }
}

bool Channels::probe_think_close(int32_t token, const ChannelSink& sink) {
    const detail::FormatData& fmt = *fmt_;
    const bool is_ctrl = fmt.tokenizer.is_special(token) || fmt.stop_ids.contains(token) ||
                         fmt.content_kind.contains(token);
    const std::string_view raw =
        is_ctrl ? std::string_view{} : fmt.tokenizer.token_bytes_view(token);
    const std::size_t lead_ticks = count_leading_ticks(raw);

    if (!is_ctrl && lead_ticks > 0u) {
        const std::size_t total_ticks = static_cast<std::size_t>(probe_->seen_ticks) + lead_ticks;
        if (total_ticks > static_cast<std::size_t>(probe_->expected_ticks)) {
            TagProbe probe = std::move(*probe_);
            probe_.reset();
            commit_think_close(probe, false, 0, sink);
            return sink.is_stopped();
        }
        if (total_ticks == static_cast<std::size_t>(probe_->expected_ticks) &&
            lead_ticks < raw.size()) {
            TagProbe probe = std::move(*probe_);
            probe_.reset();
            commit_think_close(probe, true, 1, sink);
            if (sink.is_stopped()) return true;
            emit_decoded_token(token, false, sink);
            sink.drain_pending_text();
            return true;
        }
        probe_->seen_ticks = static_cast<uint8_t>(total_ticks);
        ++probe_->probed_tokens;
        return true;
    }

    TagProbe probe = std::move(*probe_);
    probe_.reset();
    commit_think_close(probe, probe.seen_ticks == probe.expected_ticks, 0, sink);
    return sink.is_stopped();
}

void Channels::release_probe(const ChannelSink& sink) {
    if (!probe_.has_value()) return;
    const std::string held = std::move(probe_->held);
    probe_.reset();
    if (!held.empty()) {
        feed(held, sink);
        sink.drain_pending_text();
    }
}

void Channels::commit_probe_as_tool(const ChannelSink& sink) {
    const std::string body = probe_->held.substr(probe_->trigger_tag_bytes);
    const int rollback_tokens =
        probe_->origin == ProbeOrigin::thinking ? (probe_->probed_tokens + 1) : 0;
    probe_.reset();
    if (rollback_tokens > 0) sink.adjust_reasoning_tokens(-rollback_tokens);
    close_tag_body(sink, false, false);
    if (sink.is_stopped()) return;
    channel_ = ChannelKind::tool;
    sink.on_tool_begin(ToolFraming::inline_xml);
    if (!body.empty()) sink.on_tool_chunk(body);
}

void Channels::close_tag_body(const ChannelSink& sink, bool is_truncated, bool flush_utf8) {
    if (flush_utf8 && !drain_utf8(sink)) return;
    if (channel_ == ChannelKind::content && !tool_tag_buf_.empty()) {
        const std::string held = std::move(tool_tag_buf_);
        tool_tag_buf_.clear();
        content_bt_.advance(held);
        emit_content(held, sink);
        if (sink.is_stopped()) return;
    } else if (channel_ == ChannelKind::tool) {
        sink.on_tool_end(is_truncated);
    }
    finish_body(sink);
    channel_ = ChannelKind::content;
    think_bt_.reset();
    content_bt_.reset();
}

void Channels::route_tag_content(std::string_view chunk, const ChannelSink& sink) {
    const detail::FormatData& fmt = *fmt_;
    const ToolFraming tool_framing = fmt.effective_tool_framing();
    if (!sink.parse_tool_calls() || tool_framing == ToolFraming::control_token_json ||
        fmt.dialect.tool_open.empty()) {
        content_bt_.advance(chunk);
        emit_content(chunk, sink);
        return;
    }
    const std::string_view tool_open = fmt.tool_open_tag();
    tool_tag_buf_.append(chunk);
    while (!tool_tag_buf_.empty() && !sink.is_stopped()) {
        const std::size_t hit = tool_tag_buf_.find(tool_open);
        if (hit == std::string::npos) {
            const std::size_t safe =
                tool_tag_buf_.size() - detail::partial_tag_suffix(tool_tag_buf_, tool_open);
            if (safe == 0) return;
            const std::string head = tool_tag_buf_.substr(0, safe);
            tool_tag_buf_.erase(0, safe);
            content_bt_.advance(head);
            emit_content(head, sink);
            return;
        }
        if (hit > 0) {
            const std::string head = tool_tag_buf_.substr(0, hit);
            content_bt_.advance(head);
            emit_content(head, sink);
            if (sink.is_stopped()) {
                tool_tag_buf_.clear();
                return;
            }
        }
        if (content_bt_.in_code_span_before_non_tick()) {
            content_bt_.advance(tool_open);
            emit_content(tool_open, sink);
            tool_tag_buf_.erase(0, hit + tool_open.size());
            continue;
        }
        const std::string rest = tool_tag_buf_.substr(hit + tool_open.size());
        tool_tag_buf_.clear();
        finish_body(sink);
        if (sink.is_stopped()) return;
        channel_ = ChannelKind::tool;
        content_bt_.reset();
        sink.on_tool_begin(tool_framing);
        if (!rest.empty()) sink.on_tool_chunk(rest);
        return;
    }
}

void Channels::feed_tag_token(int32_t token, const ChannelSink& sink) {
    const detail::FormatData& fmt = *fmt_;
    const bool in_think_now = channel_ == ChannelKind::thinking || inline_think_active_;
    if (const auto it = fmt.content_kind.find(token); it != fmt.content_kind.end()) {
        const bool is_tool_marker =
            (fmt.tool_open_id >= 0 && token == fmt.tool_open_id) ||
            (fmt.tool_close_id >= 0 && token == fmt.tool_close_id) ||
            it->second == detail::ContentTokenKind::tool_json ||
            it->second == detail::ContentTokenKind::tool_tag ||
            it->second == detail::ContentTokenKind::tool_token;
        if (is_tool_marker && !sink.parse_tool_calls()) {
            emit_decoded_token(token, in_think_now, sink);
            return;
        }
        if (is_tool_marker && channel_ == ChannelKind::content) {
            if (!drain_utf8(sink)) return;
            if (!tool_tag_buf_.empty()) {
                const std::string held = std::move(tool_tag_buf_);
                tool_tag_buf_.clear();
                content_bt_.advance(held);
                emit_content(held, sink);
                if (sink.is_stopped()) return;
            }
            if (content_bt_.in_code_span_before_non_tick()) {
                const std::string decoded = sink.detok_push(token);
                if (!decoded.empty()) {
                    content_bt_.advance(decoded);
                    emit_content(decoded, sink);
                }
                return;
            }
        }
        const bool is_inline_xml = fmt.effective_tool_framing() == ToolFraming::inline_xml;
        const bool has_tag_tools = is_inline_xml && fmt.dialect.tag_tools.active();
        const bool probe_from_thinking = channel_ == ChannelKind::thinking &&
                                         token == fmt.tool_open_id && sink.parse_tool_calls() &&
                                         sink.has_tools() && has_tag_tools &&
                                         !think_bt_.in_code_span_before_non_tick();
        const bool probe_from_tool_open =
            channel_ == ChannelKind::tool && token == fmt.tool_open_id && has_tag_tools;
        const bool probe_from_tool_close = channel_ == ChannelKind::tool &&
                                           token == fmt.tool_close_id && has_tag_tools &&
                                           sink.is_in_xml_param_value();
        if (probe_from_thinking || probe_from_tool_open || probe_from_tool_close) {
            if (!drain_utf8(sink)) return;
            if (probe_from_thinking) sink.adjust_reasoning_tokens(1);
            std::string decoded = sink.detok_push(token);
            if (decoded.size() <= limits::k_max_tag_probe_bytes) {
                const ProbeOrigin origin = probe_from_thinking   ? ProbeOrigin::thinking
                                           : probe_from_tool_open ? ProbeOrigin::tool_open
                                                                  : ProbeOrigin::tool_close;
                const std::size_t tag_bytes = decoded.size();
                probe_.emplace(TagProbe{origin, std::move(decoded), tag_bytes, 0, 0, 0});
                return;
            }
            if (probe_from_tool_close) close_tag_body(sink);
            else if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        if (channel_ == ChannelKind::thinking && fmt.think_close_id >= 0 &&
            token == fmt.think_close_id) {
            if (!drain_utf8(sink)) return;
            const uint8_t open_ticks = think_bt_.open_inline_ticks_at_end();
            if (open_ticks > 0u) {
                std::string decoded = sink.detok_push(token);
                decoded += sink.detok_flush();
                if (decoded.size() <= limits::k_max_tag_probe_bytes) {
                    const std::size_t tag_bytes = decoded.size();
                    probe_.emplace(
                        TagProbe{ProbeOrigin::think_close, std::move(decoded), tag_bytes, 0, open_ticks, 0});
                    return;
                }
            }
        }
        const bool stay_literal =
            (channel_ == ChannelKind::thinking && token != fmt.think_close_id) ||
            (channel_ == ChannelKind::tool && is_inline_xml && token != fmt.tool_close_id &&
             token != fmt.tool_open_id);
        if (stay_literal) {
            emit_decoded_token(token, channel_ == ChannelKind::thinking, sink);
            return;
        }
        if (channel_ == ChannelKind::content &&
            (token == fmt.tool_close_id ||
             (fmt.think_close_id >= 0 && token == fmt.think_close_id && !inline_think_active_))) {
            return;
        }
        close_tag_body(sink);
        if (sink.is_stopped()) return;
        open_channel_token(it->second, {}, sink);
        if (fmt.think_close_id >= 0 && token == fmt.think_close_id) sink.on_post_think_close();
        return;
    }
    const bool is_tool_sep = (fmt.tool_args_id >= 0 && token == fmt.tool_args_id) ||
                             (fmt.tool_call_id_id >= 0 && token == fmt.tool_call_id_id);
    if (is_tool_sep &&
        (!sink.parse_tool_calls() ||
         (channel_ == ChannelKind::content && content_bt_.in_code_span_before_non_tick()))) {
        emit_decoded_token(token, in_think_now, sink);
        return;
    }
    if (fmt.tokenizer.is_special(token)) {
        if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) close_tag_body(sink);
        return;
    }
    emit_decoded_token(token, in_think_now, sink);
}

void Channels::clear_candidate() noexcept {
    recip_phase_ = RecipPhase::idle;
    is_matching_full_prefix_ = false;
    candidate_reasoning_tokens_ = 0;
    match_offset_bytes_ = 0;
    recipient_offset_bytes_ = 0;
    recipient_bytes_ = 0;
    modifier_bytes_ = 0;
    candidate_buf_.clear();
}

void Channels::enter_recip_content(const ChannelSink& sink) {
    if (recip_state_ == RecipState::after_tool) {
        if (!inter_turn_whitespace_.empty()) {
            const std::string ws = std::move(inter_turn_whitespace_);
            inter_turn_whitespace_.clear();
            emit_recip_literal(ws, sink);
        }
        recip_state_ = RecipState::body_content;
    } else if (recip_state_ == RecipState::turn_start) {
        recip_state_ = RecipState::body_content;
    }
}

void Channels::emit_recip_literal(std::string_view chunk, const ChannelSink& sink) {
    if (chunk.empty()) return;
    for (std::size_t pos = 0; pos < chunk.size();) {
        std::size_t len = 0;
        is_after_word_char_ = is_unicode_word_codepoint(decode_utf8_at(chunk, pos, len));
        pos += len;
    }
    think_bt_.advance(chunk);
    if (recip_state_ == RecipState::body_reasoning) {
        token_emitted_reasoning_ = true;
        sink.on_reasoning(chunk);
    } else {
        emit_content(chunk, sink);
    }
}

void Channels::commit_recip_header(const ChannelSink& sink) {
    const std::string recipient = candidate_buf_.substr(recipient_offset_bytes_, recipient_bytes_);
    const int rollback_tokens =
        recip_state_ == RecipState::body_reasoning ? candidate_reasoning_tokens_ : 0;
    clear_candidate();
    token_committed_header_ = true;
    if (rollback_tokens > 0) sink.adjust_reasoning_tokens(-rollback_tokens);
    inter_turn_whitespace_.clear();
    if (recip_state_ == RecipState::body_reasoning || recip_state_ == RecipState::body_content) {
        finish_body(sink);
        if (sink.is_stopped()) return;
    }
    is_after_word_char_ = false;
    think_bt_.reset();
    const ChannelKind next = classify_recipient(recipient, fmt_->dialect, sink.parse_tool_calls());
    if (next == ChannelKind::content) {
        recip_state_ = RecipState::body_content;
    } else if (next == ChannelKind::thinking) {
        recip_state_ = RecipState::body_reasoning;
    } else {
        recip_state_ = RecipState::body_tool;
        sink.on_tool_begin(fmt_->effective_tool_framing(), recipient);
    }
}

bool Channels::try_start_candidate(std::string_view piece, const ChannelSink& sink) {
    if (recip_state_ == RecipState::after_tool && piece.size() == 1u &&
        is_ascii_whitespace(piece[0])) {
        if (inter_turn_whitespace_.size() < limits::k_max_recipient_header_bytes) {
            inter_turn_whitespace_.push_back(piece[0]);
            is_after_word_char_ = false;
            return true;
        }
        enter_recip_content(sink);
        if (sink.is_stopped()) return true;
    }
    const bool can_full = !prefix_full_.empty() && prefix_full_.starts_with(piece);
    const bool can_bare =
        !prefix_bare_.empty() && prefix_bare_.starts_with(piece) &&
        (recip_state_ == RecipState::turn_start || recip_state_ == RecipState::after_tool ||
         (allow_bare_switch_ && !is_after_word_char_));
    if (!can_full && !can_bare) return false;
    recip_phase_ = RecipPhase::prefix;
    is_matching_full_prefix_ = can_full;
    candidate_buf_.assign(piece);
    match_offset_bytes_ = piece.size();
    const std::string_view target = can_full ? prefix_full_ : prefix_bare_;
    if (match_offset_bytes_ == target.size()) {
        recip_phase_ = RecipPhase::recipient;
        recipient_offset_bytes_ = candidate_buf_.size();
        recipient_bytes_ = 0;
    }
    return true;
}

Channels::CandidateStep Channels::advance_candidate(std::string_view piece) {
    if (candidate_buf_.size() + piece.size() > limits::k_max_recipient_header_bytes) {
        return CandidateStep::rejected;
    }
    const auto enter_prefix = [&](bool full, std::size_t off) -> CandidateStep {
        is_matching_full_prefix_ = full;
        match_offset_bytes_ = off;
        const std::string_view target = full ? prefix_full_ : prefix_bare_;
        if (off == target.size()) {
            recip_phase_ = RecipPhase::recipient;
            recipient_offset_bytes_ = candidate_buf_.size();
            recipient_bytes_ = 0;
        } else {
            recip_phase_ = RecipPhase::prefix;
        }
        return CandidateStep::accepted;
    };
    const auto advance_literal = [&](std::string_view target, RecipPhase next_phase,
                                     bool commit_at_end) -> CandidateStep {
        if (match_offset_bytes_ + piece.size() > target.size() ||
            target.compare(match_offset_bytes_, piece.size(), piece) != 0) {
            return CandidateStep::rejected;
        }
        candidate_buf_.append(piece);
        match_offset_bytes_ += piece.size();
        if (match_offset_bytes_ == target.size()) {
            if (commit_at_end) return CandidateStep::committed;
            recip_phase_ = next_phase;
            if (next_phase == RecipPhase::recipient) {
                recipient_offset_bytes_ = candidate_buf_.size();
                recipient_bytes_ = 0;
            } else if (next_phase == RecipPhase::modifier_value) {
                modifier_bytes_ = 0;
            }
        }
        return CandidateStep::accepted;
    };
    const auto start_sep = [&]() -> CandidateStep {
        candidate_buf_.append(piece);
        match_offset_bytes_ = piece.size();
        if (match_offset_bytes_ == message_sep_.size()) return CandidateStep::committed;
        recip_phase_ = RecipPhase::message_sep;
        return CandidateStep::accepted;
    };

    if (recip_phase_ == RecipPhase::role) {
        if (piece.size() == 1u && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            return CandidateStep::accepted;
        }
        if (!prefix_full_.empty() && prefix_full_.starts_with(piece)) {
            candidate_buf_.append(piece);
            return enter_prefix(true, piece.size());
        }
        if (!prefix_bare_.empty() &&
            candidate_buf_.size() + piece.size() <= prefix_bare_.size() &&
            prefix_bare_.compare(0, candidate_buf_.size(), candidate_buf_) == 0 &&
            prefix_bare_.compare(candidate_buf_.size(), piece.size(), piece) == 0) {
            candidate_buf_.append(piece);
            return enter_prefix(false, candidate_buf_.size());
        }
        return CandidateStep::rejected;
    }
    if (recip_phase_ == RecipPhase::prefix) {
        return advance_literal(is_matching_full_prefix_ ? prefix_full_ : prefix_bare_,
                               RecipPhase::recipient, false);
    }
    if (recip_phase_ == RecipPhase::recipient) {
        if (piece.size() == 1u && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            ++recipient_bytes_;
            return CandidateStep::accepted;
        }
        if (recipient_bytes_ > 0u && !modifier_prefix_.empty() &&
            modifier_prefix_.starts_with(piece)) {
            candidate_buf_.append(piece);
            match_offset_bytes_ = piece.size();
            recip_phase_ = match_offset_bytes_ == modifier_prefix_.size()
                               ? RecipPhase::modifier_value
                               : RecipPhase::modifier_key;
            modifier_bytes_ = 0;
            return CandidateStep::accepted;
        }
        if (recipient_bytes_ > 0u && !message_sep_.empty() && message_sep_.starts_with(piece)) {
            return start_sep();
        }
        return CandidateStep::rejected;
    }
    if (recip_phase_ == RecipPhase::modifier_key) {
        return advance_literal(modifier_prefix_, RecipPhase::modifier_value, false);
    }
    if (recip_phase_ == RecipPhase::modifier_value) {
        if (piece.size() == 1u && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            ++modifier_bytes_;
            return CandidateStep::accepted;
        }
        if (modifier_bytes_ > 0u && !message_sep_.empty() && message_sep_.starts_with(piece)) {
            return start_sep();
        }
        return CandidateStep::rejected;
    }
    return advance_literal(message_sep_, RecipPhase::idle, true);
}

void Channels::emit_candidate_head_and_queue_replay(std::string& replay_buf,
                                                    std::size_t& replay_pos,
                                                    std::string_view failed_piece,
                                                    const ChannelSink& sink) {
    const std::string failed = std::move(candidate_buf_);
    clear_candidate();
    enter_recip_content(sink);
    if (sink.is_stopped()) return;
    if (failed.empty()) {
        if (!failed_piece.empty()) emit_recip_literal(failed_piece, sink);
        return;
    }
    std::size_t first_len = 0;
    (void)decode_utf8_at(failed, 0, first_len);
    emit_recip_literal(std::string_view(failed).substr(0, first_len), sink);
    if (sink.is_stopped()) return;

    std::string next_replay;
    const std::size_t existing_rem = replay_buf.size() - replay_pos;
    next_replay.reserve((failed.size() - first_len) + failed_piece.size() + existing_rem);
    next_replay.append(failed, first_len, std::string::npos);
    next_replay.append(failed_piece);
    next_replay.append(replay_buf, replay_pos, existing_rem);
    replay_buf = std::move(next_replay);
    replay_pos = 0;
}

void Channels::scan_recip_bytes(std::string_view input, const ChannelSink& sink) {
    std::string replay_buf;
    std::size_t replay_pos = 0;
    std::size_t input_pos = 0;

    while ((replay_pos < replay_buf.size() || input_pos < input.size()) && !sink.is_stopped()) {
        if (recip_state_ == RecipState::body_tool) {
            if (replay_pos < replay_buf.size()) {
                const std::string_view rem(replay_buf.data() + replay_pos,
                                           replay_buf.size() - replay_pos);
                replay_pos = replay_buf.size();
                sink.on_tool_chunk(rem);
                if (sink.is_stopped()) return;
            }
            if (input_pos < input.size()) {
                sink.on_tool_chunk(input.substr(input_pos));
                input_pos = input.size();
            }
            return;
        }

        char piece_buf[4];
        std::size_t cp_len = 0;
        if (replay_pos < replay_buf.size()) {
            (void)decode_utf8_at(replay_buf, replay_pos, cp_len);
            std::memcpy(piece_buf, replay_buf.data() + replay_pos, cp_len);
            replay_pos += cp_len;
            if (replay_pos == replay_buf.size()) {
                replay_buf.clear();
                replay_pos = 0;
            }
        } else {
            (void)decode_utf8_at(input, input_pos, cp_len);
            std::memcpy(piece_buf, input.data() + input_pos, cp_len);
            input_pos += cp_len;
        }
        const std::string_view piece(piece_buf, cp_len);

        if (recip_phase_ == RecipPhase::idle) {
            const bool in_code_span = (recip_state_ == RecipState::body_content ||
                                       recip_state_ == RecipState::body_reasoning) &&
                                      think_bt_.in_code_span_before_non_tick();
            if (!in_code_span && try_start_candidate(piece, sink)) continue;
            enter_recip_content(sink);
            if (sink.is_stopped()) return;
            emit_recip_literal(piece, sink);
            continue;
        }

        const CandidateStep step = advance_candidate(piece);
        if (step == CandidateStep::committed) commit_recip_header(sink);
        else if (step == CandidateStep::rejected) {
            emit_candidate_head_and_queue_replay(replay_buf, replay_pos, piece, sink);
        }
    }
}

void Channels::close_recip_turn(const ChannelSink& sink, bool is_truncated) {
    if (!drain_utf8(sink)) return;
    if (recip_state_ == RecipState::body_tool) {
        sink.on_tool_end(is_truncated);
        if (sink.is_stopped()) return;
    } else if (!candidate_buf_.empty()) {
        const std::string leftover = std::move(candidate_buf_);
        clear_candidate();
        enter_recip_content(sink);
        if (!sink.is_stopped()) emit_recip_literal(leftover, sink);
    }
    clear_candidate();
    inter_turn_whitespace_.clear();
    think_bt_.reset();
    recip_state_ = RecipState::turn_start;
    is_after_word_char_ = false;
    finish_body(sink);
}

void Channels::feed_recip_token(int32_t token, const ChannelSink& sink) {
    const detail::FormatData& fmt = *fmt_;
    if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) {
        close_recip_turn(sink);
        return;
    }
    if (fmt.turn_open_id >= 0 && token == fmt.turn_open_id) {
        close_recip_turn(sink);
        if (!sink.is_stopped() && (!prefix_full_.empty() || !prefix_bare_.empty())) {
            recip_phase_ = RecipPhase::role;
        }
        return;
    }
    if (fmt.message_sep_id >= 0 && token == fmt.message_sep_id) {
        if (recip_state_ == RecipState::body_tool) {
            emit_decoded_token(token, false, sink);
            return;
        }
        if (!drain_utf8(sink)) return;
        if ((recip_phase_ == RecipPhase::recipient && recipient_bytes_ > 0u) ||
            (recip_phase_ == RecipPhase::modifier_value && modifier_bytes_ > 0u)) {
            commit_recip_header(sink);
            return;
        }
        if (recip_phase_ != RecipPhase::idle) {
            std::string replay_buf;
            std::size_t replay_pos = 0;
            emit_candidate_head_and_queue_replay(replay_buf, replay_pos, {}, sink);
            if (!replay_buf.empty() && !sink.is_stopped()) scan_recip_bytes(replay_buf, sink);
            return;
        }
        if ((recip_state_ == RecipState::body_reasoning ||
             recip_state_ == RecipState::body_content) &&
            think_bt_.in_code_span_before_non_tick()) {
            if (recip_state_ == RecipState::body_reasoning) sink.adjust_reasoning_tokens(1);
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) emit_recip_literal(decoded, sink);
        }
        return;
    }
    if (fmt.tokenizer.is_special(token)) {
        if (recip_state_ == RecipState::body_tool) {
            if (fmt.tool_open_id >= 0 && token == fmt.tool_open_id &&
                fmt.effective_tool_framing() == ToolFraming::control_token_json) {
                if (!drain_utf8(sink)) return;
                sink.on_tool_end();
                if (!sink.is_stopped()) sink.on_tool_begin(ToolFraming::control_token_json);
                return;
            }
            if ((fmt.tool_open_id >= 0 && token == fmt.tool_open_id) ||
                (fmt.tool_close_id >= 0 && token == fmt.tool_close_id)) {
                emit_decoded_token(token, false, sink);
            }
        }
        return;
    }

    const bool was_body_reasoning = (recip_state_ == RecipState::body_reasoning);
    if (was_body_reasoning || inline_think_active_) sink.adjust_reasoning_tokens(1);
    token_emitted_reasoning_ = false;
    token_committed_header_ = false;
    const std::string decoded = sink.detok_push(token);
    if (!decoded.empty()) feed(decoded, sink);
    if (was_body_reasoning && !token_emitted_reasoning_) {
        if (token_committed_header_) sink.adjust_reasoning_tokens(-1);
        else if (recip_phase_ != RecipPhase::idle && !decoded.empty()) ++candidate_reasoning_tokens_;
    }
}

}  // namespace seppia::text
