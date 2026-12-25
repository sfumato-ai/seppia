#include "text/chat_frame.h"
#include "text/chat_internal.h"
#include "text/chat_tool.h"
#include "text/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::text {
namespace {

namespace uni = unicode;

constexpr std::size_t k_max_pending_utf8_bytes = 64;

bool ends_with_valid_utf8_codepoint(std::string_view bytes) noexcept {
    const std::size_t n = bytes.size();
    if (n == 0u) return false;
    const auto b0 = static_cast<unsigned char>(bytes[n - 1u]);
    if (b0 <= 0x7Fu) return true;
    if (b0 > 0xBFu) return false;
    if (n >= 2u) {
        const auto p1 = static_cast<unsigned char>(bytes[n - 2u]);
        if (p1 >= 0xC2u && p1 <= 0xDFu) return true;
    }
    if (n >= 3u) {
        const auto p2 = static_cast<unsigned char>(bytes[n - 3u]);
        const auto p1 = static_cast<unsigned char>(bytes[n - 2u]);
        if (p2 >= 0xE0u && p2 <= 0xEFu) {
            const unsigned char lo = p2 == 0xE0u ? 0xA0u : 0x80u;
            const unsigned char hi = p2 == 0xEDu ? 0x9Fu : 0xBFu;
            if (p1 >= lo && p1 <= hi) return true;
        }
    }
    if (n >= 4u) {
        const auto p3 = static_cast<unsigned char>(bytes[n - 4u]);
        const auto p2 = static_cast<unsigned char>(bytes[n - 3u]);
        const auto p1 = static_cast<unsigned char>(bytes[n - 2u]);
        if (p3 >= 0xF0u && p3 <= 0xF4u) {
            const unsigned char lo = p3 == 0xF0u ? 0x90u : 0x80u;
            const unsigned char hi = p3 == 0xF4u ? 0x8Fu : 0xBFu;
            if (p2 >= lo && p2 <= hi && p1 >= 0x80u && p1 <= 0xBFu) return true;
        }
    }
    return false;
}

std::size_t incomplete_utf8_tail(std::string_view bytes) noexcept {
    const std::size_t n = bytes.size();
    const std::size_t max_check = std::min<std::size_t>(n, 3u);
    for (std::size_t len = max_check; len >= 1u; --len) {
        const auto lead = static_cast<unsigned char>(bytes[n - len]);
        if (lead >= 0xC2u && lead <= 0xDFu) {
            if (len == 1u) return 1u;
            continue;
        }
        if (lead >= 0xE0u && lead <= 0xEFu) {
            if (len > 2u) continue;
            if (len == 2u) {
                const auto c1 = static_cast<unsigned char>(bytes[n - 1u]);
                const unsigned char lo = lead == 0xE0u ? 0xA0u : 0x80u;
                const unsigned char hi = lead == 0xEDu ? 0x9Fu : 0xBFu;
                if (c1 < lo || c1 > hi) continue;
            }
            return len;
        }
        if (lead >= 0xF0u && lead <= 0xF4u) {
            if (len >= 2u) {
                const auto c1 = static_cast<unsigned char>(bytes[n - len + 1u]);
                const unsigned char lo = lead == 0xF0u ? 0x90u : 0x80u;
                const unsigned char hi = lead == 0xF4u ? 0x8Fu : 0xBFu;
                if (c1 < lo || c1 > hi) continue;
            }
            if (len == 3u) {
                const auto c2 = static_cast<unsigned char>(bytes[n - 1u]);
                if (c2 < 0x80u || c2 > 0xBFu) continue;
            }
            return len;
        }
    }
    return 0u;
}

std::string random_call_id(CallIdStyle style) {
    thread_local std::mt19937_64 rng{std::random_device{}() ^
                                     (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
    if (style == CallIdStyle::alnum9) {
        static constexpr char k_alnum[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        std::string id;
        id.reserve(9);
        for (int i = 0; i < 9; ++i) id.push_back(k_alnum[rng() % 62u]);
        return id;
    }
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string id = (style == CallIdStyle::toolu_hex24) ? "toolu_" : "call_";
    id.reserve(id.size() + 24u);
    for (int i = 0; i < 24; ++i) id.push_back(k_hex[rng() & 15u]);
    return id;
}

class Utf8Decoder {
  public:
    std::string push(std::string_view bytes) {
        if (bytes.empty()) return {};
        if (pending_.empty() && uni::is_valid_utf8(bytes)) {
            return std::string(bytes);
        }
        pending_.append(bytes);
        if (incomplete_utf8_tail(pending_) == 0u && ends_with_valid_utf8_codepoint(pending_)) {
            std::string decoded = uni::utf8_lossy(pending_);
            pending_.clear();
            return decoded;
        }
        if (pending_.size() > k_max_pending_utf8_bytes) {
            const std::size_t hold = incomplete_utf8_tail(pending_);
            const std::size_t cut = pending_.size() - hold;
            std::string flushed = uni::utf8_lossy(std::string_view(pending_.data(), cut));
            pending_.erase(0, cut);
            return flushed;
        }
        return {};
    }

    std::string flush() {
        if (pending_.empty()) return {};
        std::string out = uni::utf8_lossy(pending_);
        pending_.clear();
        return out;
    }

    void clear() noexcept { pending_.clear(); }

    std::size_t pending_bytes() const noexcept { return pending_.size(); }

  private:
    std::string pending_;
};

class TextTrimFilter {
  public:
    std::string push(std::string_view chunk) {
        if (!has_started_) {
            chunk = detail::lstrip_unicode(chunk);
            if (chunk.empty()) return {};
            has_started_ = true;
        }
        const std::size_t body = uni::py_rstrip(chunk).size();
        if (body == 0) {
            hold_.append(chunk);
            return {};
        }
        std::string out = std::move(hold_);
        out.append(chunk.substr(0, body));
        hold_.assign(chunk.substr(body));
        return out;
    }

    void reset() noexcept {
        has_started_ = false;
        hold_.clear();
    }

  private:
    bool has_started_ = false;
    std::string hold_;
};

class StopMatcher {
  public:
    explicit StopMatcher(std::vector<std::string> stops) {
        std::size_t longest = 1;
        bool has_any = false;
        for (auto& s : stops) {
            if (s.empty()) continue;
            const std::size_t n = uni::utf8_length(s);
            longest = has_any ? std::max(longest, n) : n;
            has_any = true;
            stops_.push_back(std::move(s));
        }
        hold_codepoints_ = longest - 1;
    }

    template <class EmitFn>
    bool push(std::string_view chunk, EmitFn&& emit) {
        if (stops_.empty()) {
            emit(chunk);
            return false;
        }
        hold_.append(chunk);
        std::size_t first = std::string::npos;
        const std::string* matched = nullptr;
        for (const std::string& s : stops_) {
            const std::size_t pos = hold_.find(s);
            if (pos < first) {
                first = pos;
                matched = &s;
            }
        }
        if (first != std::string::npos) {
            emit(std::string_view(hold_).substr(0, first));
            hold_.clear();
            is_stopped_ = true;
            matched_stop_ = *matched;
            return true;
        }
        const std::size_t len = uni::utf8_length(hold_);
        const std::size_t keep = std::min(hold_codepoints_, len);
        const std::size_t cut = uni::utf8_offset(hold_, len - keep);
        emit(std::string_view(hold_).substr(0, cut));
        hold_.erase(0, cut);
        return false;
    }

    template <class EmitFn>
    void flush(EmitFn&& emit) {
        if (!is_stopped_ && !hold_.empty()) {
            const std::string leftover = std::move(hold_);
            hold_.clear();
            emit(leftover);
        }
    }

    bool is_stopped() const noexcept { return is_stopped_; }
    const std::optional<std::string>& matched_stop() const noexcept { return matched_stop_; }
    std::size_t held_bytes() const noexcept { return hold_.size(); }

  private:
    std::vector<std::string> stops_;
    std::size_t hold_codepoints_ = 0;
    std::string hold_;
    bool is_stopped_ = false;
    std::optional<std::string> matched_stop_;
};

class ThinkTagFilter {
  public:
    ThinkTagFilter(bool enabled, std::string_view open_tag, std::string_view close_tag) noexcept
        : is_enabled_(enabled), open_tag_(open_tag), close_tag_(close_tag) {}

    bool in_think() const noexcept { return is_in_think_; }
    std::size_t pending_bytes() const noexcept { return tag_buf_.size(); }

    void reset() noexcept {
        is_in_think_ = false;
        think_bt_.reset();
        tag_buf_.clear();
    }

    template <class OnReasoning, class OnContent, class OnEnterThink, class OnExitThink, class IsStopped>
    void push(std::string_view chunk, OnReasoning&& on_reasoning, OnContent&& on_content,
              OnEnterThink&& on_enter_think, OnExitThink&& on_exit_think, IsStopped&& is_stopped) {
        if (!is_enabled_) {
            on_content(chunk);
            return;
        }
        tag_buf_.append(chunk);
        std::size_t pos = 0;
        while (pos < tag_buf_.size() && !is_stopped()) {
            const std::string_view rem(tag_buf_.data() + pos, tag_buf_.size() - pos);
            const std::string_view target = is_in_think_ ? close_tag_ : open_tag_;
            const std::size_t hit = rem.find(target);
            if (hit != std::string_view::npos) {
                if (hit > 0) {
                    const std::string_view prefix = rem.substr(0, hit);
                    if (is_in_think_) {
                        think_bt_.advance(prefix);
                        on_reasoning(prefix);
                    } else {
                        on_content(prefix);
                    }
                    pos += hit;
                }
                if (is_stopped()) break;
                if (!is_in_think_) {
                    on_enter_think();
                    is_in_think_ = true;
                    think_bt_.reset();
                    pos += target.size();
                    continue;
                }
                const uint8_t open_ticks = think_bt_.open_inline_ticks_at_end();
                if (open_ticks > 0u) {
                    const std::string_view after(tag_buf_.data() + pos + target.size(),
                                                 tag_buf_.size() - pos - target.size());
                    std::size_t lead = 0;
                    while (lead < after.size() && after[lead] == '`') ++lead;
                    if (lead <= static_cast<std::size_t>(open_ticks) && lead == after.size()) {
                        break;
                    }
                    if (lead == static_cast<std::size_t>(open_ticks)) {
                        const std::string_view lit(tag_buf_.data() + pos,
                                                   target.size() +
                                                       static_cast<std::size_t>(open_ticks));
                        think_bt_.advance(lit);
                        on_reasoning(lit);
                        pos += lit.size();
                        continue;
                    }
                }
                is_in_think_ = false;
                think_bt_.reset();
                on_exit_think();
                pos += target.size();
                continue;
            }
            const std::size_t hold_tag = detail::partial_tag_suffix(rem, target);
            const std::size_t safe = rem.size() - hold_tag;
            if (safe > 0) {
                const std::string_view part = rem.substr(0, safe);
                if (is_in_think_) {
                    think_bt_.advance(part);
                    on_reasoning(part);
                } else {
                    on_content(part);
                }
                pos += safe;
            }
            break;
        }
        tag_buf_.erase(0, pos);
    }

    template <class OnReasoning, class OnContent, class OnExitThink>
    void flush(OnReasoning&& on_reasoning, OnContent&& on_content, OnExitThink&& on_exit_think) {
        if (tag_buf_.empty()) return;
        const std::string leftover = std::move(tag_buf_);
        tag_buf_.clear();
        if (is_in_think_) {
            const uint8_t open_ticks = think_bt_.open_inline_ticks_at_end();
            if (open_ticks > 0u && std::string_view(leftover).starts_with(close_tag_)) {
                const std::string_view after =
                    std::string_view(leftover).substr(close_tag_.size());
                std::size_t lead = 0;
                while (lead < after.size() && after[lead] == '`') ++lead;
                if (lead == static_cast<std::size_t>(open_ticks) && lead == after.size()) {
                    think_bt_.advance(leftover);
                    on_reasoning(leftover);
                } else {
                    is_in_think_ = false;
                    think_bt_.reset();
                    on_exit_think();
                    if (!after.empty()) on_content(after);
                }
                return;
            }
            think_bt_.advance(leftover);
            on_reasoning(leftover);
        } else {
            on_content(leftover);
        }
    }

  private:
    bool is_enabled_ = false;
    bool is_in_think_ = false;
    detail::ThinkBacktickState think_bt_{};
    std::string_view open_tag_;
    std::string_view close_tag_;
    std::string tag_buf_;
};

detail::Framer make_framer(const detail::FormatData& fmt) {
    switch (fmt.framing()) {
        case ChatFraming::structured_header:
            return detail::HeaderFramer(fmt);
        case ChatFraming::inline_tags:
            return detail::TagFramer(fmt);
        case ChatFraming::recipient_header:
            return detail::RecipientFramer(fmt);
    }
    return detail::HeaderFramer(fmt);
}

}  // namespace

namespace detail {

struct StreamDriver {
    enum class OutputChannel : uint8_t { none, reasoning, content, tool };

    std::shared_ptr<const FormatData> fmt;
    std::function<std::string()> new_id;
    nlohmann::ordered_json tools;
    bool should_accumulate = true;
    bool allow_parallel_tool_calls = true;
    bool parse_tool_calls = true;
    bool is_raw_passthrough = false;

    Utf8Decoder utf8;
    StopMatcher stop_matcher;
    ThinkTagFilter think_filter;
    std::optional<TextTrimFilter> trim_reasoning;
    std::optional<TextTrimFilter> trim_content;
    OutputChannel active_channel = OutputChannel::none;
    bool strip_next_leading_newline = false;

    std::optional<Framer> framer;
    ToolParser tool_parser{std::monostate{}};
    std::deque<std::string> pending_text;

    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
    int tool_call_count = 0;
    int num_tokens = 0;
    int reasoning_tokens = 0;
    bool has_stop_token = false;
    bool is_stopped_by_tool_limit = false;
    std::optional<std::string> finish_reason;

    StreamDriver(std::shared_ptr<const FormatData> format_data, StreamOptions options)
        : fmt(std::move(format_data)),
          new_id(options.id_factory
                     ? std::move(options.id_factory)
                     : std::function<std::string()>([style = options.call_id_style.value_or(
                                                         fmt->dialect.call_id_style)] {
                           return random_call_id(style);
                       })),
          tools(std::move(options.tools)),
          should_accumulate(options.accumulate),
          allow_parallel_tool_calls(options.parallel_tool_calls),
          parse_tool_calls(options.parse_tool_calls),
          is_raw_passthrough(options.raw_passthrough),
          stop_matcher(std::move(options.stop)),
          think_filter(!options.raw_passthrough && options.parse_think_tags, fmt->think_open_tag(),
                       fmt->think_close_tag()) {
        if (!is_raw_passthrough) {
            framer.emplace(make_framer(*fmt));
            if (fmt->dialect.trim_stream_text) {
                trim_reasoning.emplace();
                trim_content.emplace();
            }
        }
    }

    bool is_stopped() const noexcept {
        return has_stop_token || stop_matcher.is_stopped() || is_stopped_by_tool_limit ||
               finish_reason.has_value();
    }

    bool tool_in_json_string() const noexcept {
        return std::visit(
            [](const auto& p) noexcept -> bool {
                using T = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<T, std::monostate>) return false;
                else return p.in_json_string();
            },
            tool_parser);
    }

    bool should_bypass_framing_for_json_string(int32_t token) const noexcept {
        if (!tool_in_json_string()) return false;
        if ((!fmt->dialect.turn_open.empty() && fmt->turn_open_id >= 0 &&
             token == fmt->turn_open_id) ||
            (!fmt->dialect.turn_close.empty() && fmt->turn_close_id >= 0 &&
             token == fmt->turn_close_id)) {
            return false;
        }
        return true;
    }

    std::size_t framer_pending_bytes() const noexcept {
        if (!framer.has_value()) return 0;
        return std::visit([](const auto& f) noexcept { return f.pending_bytes(); }, *framer);
    }

    void emit_passthrough_content(std::string_view chunk, std::vector<Delta>& out) {
        if (chunk.empty()) return;
        if (should_accumulate) content += chunk;
        out.push_back(Delta{.content = std::string(chunk)});
    }

    void emit_raw_reasoning(std::string_view chunk, std::vector<Delta>& out) {
        if (chunk.empty()) return;
        std::string trimmed;
        if (trim_reasoning.has_value()) {
            trimmed = trim_reasoning->push(chunk);
            chunk = trimmed;
            if (chunk.empty()) return;
        }
        if (should_accumulate) reasoning += chunk;
        out.push_back(Delta{.reasoning_content = std::string(chunk)});
    }

    void emit_raw_content(std::string_view chunk, std::vector<Delta>& out) {
        if (chunk.empty()) return;
        if (strip_next_leading_newline) {
            while (!chunk.empty() && chunk.front() == '\n') chunk.remove_prefix(1);
            if (chunk.empty()) return;
            strip_next_leading_newline = false;
        }
        std::string trimmed;
        if (trim_content.has_value()) {
            trimmed = trim_content->push(chunk);
            chunk = trimmed;
            if (chunk.empty()) return;
        }
        if (should_accumulate) content += chunk;
        out.push_back(Delta{.content = std::string(chunk)});
    }

    void emit_stop_checked_content(std::string_view chunk, std::vector<Delta>& out) {
        (void)stop_matcher.push(
            chunk, [this, &out](std::string_view safe) { emit_raw_content(safe, out); });
    }

    void set_channel(OutputChannel next, std::vector<Delta>& out) {
        if (active_channel == next) return;
        if (active_channel == OutputChannel::content) {
            think_filter.flush(
                [this, &out](std::string_view r) { emit_raw_reasoning(r, out); },
                [this, &out](std::string_view c) { emit_stop_checked_content(c, out); },
                [this] {
                    if (fmt->dialect.strip_leading_newline_after_think) {
                        strip_next_leading_newline = true;
                    }
                });
            stop_matcher.flush([this, &out](std::string_view safe) { emit_raw_content(safe, out); });
        }
        if (trim_reasoning.has_value()) trim_reasoning->reset();
        if (trim_content.has_value()) trim_content->reset();
        if (next != OutputChannel::content) {
            think_filter.reset();
            strip_next_leading_newline = false;
        }
        active_channel = next;
    }

    void on_reasoning(std::string_view chunk, std::vector<Delta>& out) {
        set_channel(OutputChannel::reasoning, out);
        emit_raw_reasoning(chunk, out);
    }

    void on_content(std::string_view chunk, std::vector<Delta>& out) {
        set_channel(OutputChannel::content, out);
        think_filter.push(
            chunk, [this, &out](std::string_view r) { emit_raw_reasoning(r, out); },
            [this, &out](std::string_view c) { emit_stop_checked_content(c, out); },
            [this, &out] {
                stop_matcher.flush(
                    [this, &out](std::string_view safe) { emit_raw_content(safe, out); });
            },
            [this] {
                if (fmt->dialect.strip_leading_newline_after_think) {
                    strip_next_leading_newline = true;
                }
            },
            [this] { return stop_matcher.is_stopped(); });
    }

    void on_body_end(std::vector<Delta>& out) {
        think_filter.flush(
            [this, &out](std::string_view r) { emit_raw_reasoning(r, out); },
            [this, &out](std::string_view c) { emit_stop_checked_content(c, out); },
            [this] {
                if (fmt->dialect.strip_leading_newline_after_think) {
                    strip_next_leading_newline = true;
                }
            });
        stop_matcher.flush([this, &out](std::string_view safe) { emit_raw_content(safe, out); });
        if (trim_reasoning.has_value()) trim_reasoning->reset();
        if (trim_content.has_value()) trim_content->reset();
        think_filter.reset();
        strip_next_leading_newline = false;
        active_channel = OutputChannel::none;
    }

    void on_tool_begin(ToolFraming framing, std::string_view fallback_name,
                       std::vector<Delta>& out) {
        set_channel(OutputChannel::tool, out);
        const bool is_recipient = fmt->framing() == ChatFraming::recipient_header;
        const std::string_view close_tag = fmt->dialect.tool_close;
        const std::string_view open_tag = fmt->dialect.tool_open;
        switch (framing) {
            case ToolFraming::structured_channel: {
                const bool close_on_obj = is_recipient && close_tag.empty();
                tool_parser.emplace<JsonToolParser>(std::string(fallback_name), close_tag,
                                                    close_on_obj);
                break;
            }
            case ToolFraming::inline_xml: {
                const bool close_on_non_tag = is_recipient && close_tag.empty();
                const std::string_view eff_open =
                    fmt->framing() == ChatFraming::inline_tags ? fmt->tool_open_tag() : open_tag;
                const std::string_view eff_close =
                    fmt->framing() == ChatFraming::inline_tags ? fmt->tool_close_tag() : close_tag;
                tool_parser.emplace<TagToolParser>(fmt->dialect.tag_tools, eff_open, eff_close,
                                                   close_on_non_tag);
                break;
            }
            case ToolFraming::control_token_json:
                tool_parser.emplace<TokenToolParser>();
                break;
        }
    }

    void notify_framer_tool_closed() {
        if (framer.has_value()) std::visit([](auto& f) { f.on_tool_closed(); }, *framer);
    }

    void close_tool_parser(std::vector<Delta>& out, bool is_truncated = false) {
        const ToolSink sink{this, &out};
        const bool hit_limit = std::visit(
            [&sink, is_truncated](auto& p) -> bool {
                using T = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<T, std::monostate>) return false;
                else return p.flush(sink, is_truncated);
            },
            tool_parser);
        tool_parser.emplace<std::monostate>();
        if (hit_limit && !is_truncated) {
            is_stopped_by_tool_limit = true;
            pending_text.clear();
            return;
        }
        if (!pending_text.empty()) {
            on_body_end(out);
            notify_framer_tool_closed();
            drain_pending_text(out);
        }
    }

    void feed_tool_chunk(std::string_view chunk, std::vector<Delta>& out) {
        const ToolSink sink{this, &out};
        ToolParseResult res = std::visit(
            [chunk, &sink](auto& p) -> ToolParseResult {
                using T = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<T, std::monostate>) return {};
                else return p.feed(chunk, sink);
            },
            tool_parser);
        if (res.status == ToolParseStatus::need_more) return;
        tool_parser.emplace<std::monostate>();
        if (res.status == ToolParseStatus::limit_reached) {
            is_stopped_by_tool_limit = true;
            return;
        }
        on_body_end(out);
        notify_framer_tool_closed();
        if (!res.remainder.empty()) pending_text.push_back(std::move(res.remainder));
    }

    void drain_pending_text(std::vector<Delta>& out) {
        if (!framer.has_value()) return;
        const FrameSink sink{this, &out};
        while (!pending_text.empty() && !is_stopped()) {
            const std::string chunk = std::move(pending_text.front());
            pending_text.pop_front();
            std::visit([&chunk, &sink](auto& f) { f.feed(chunk, sink); }, *framer);
        }
        if (is_stopped()) pending_text.clear();
    }

    void feed_token(int32_t token, std::vector<Delta>& out) {
        if (is_stopped()) return;
        ++num_tokens;
        if (is_raw_passthrough) {
            if (fmt->stop_ids.contains(token)) {
                flush_pipeline(out, false);
                has_stop_token = true;
                return;
            }
            const std::string decoded = utf8.push(fmt->tokenizer.token_bytes_view(token));
            if (!decoded.empty()) {
                (void)stop_matcher.push(decoded, [this, &out](std::string_view safe) {
                    emit_passthrough_content(safe, out);
                });
            }
            return;
        }

        const FrameSink frame_sink{this, &out};

        if (auto* tag_framer = std::get_if<TagFramer>(&*framer);
            tag_framer != nullptr && tag_framer->has_active_probe()) {
            if (tag_framer->probe_token(token, frame_sink)) {
                drain_pending_text(out);
                return;
            }
        }

        if (fmt->stop_ids.contains(token)) {
            flush_pipeline(out, false);
            has_stop_token = true;
            return;
        }

        if (should_bypass_framing_for_json_string(token)) {
            const std::string decoded = utf8.push(fmt->tokenizer.token_bytes_view(token));
            if (!decoded.empty()) {
                feed_tool_chunk(decoded, out);
                drain_pending_text(out);
            }
            return;
        }

        if (std::holds_alternative<TokenToolParser>(tool_parser)) {
            const bool is_call_id = fmt->tool_call_id_id >= 0 && token == fmt->tool_call_id_id;
            const bool is_args = fmt->tool_args_id >= 0 && token == fmt->tool_args_id;
            if (is_call_id || is_args) {
                const std::string tail = utf8.flush();
                if (!tail.empty()) {
                    feed_tool_chunk(tail, out);
                    drain_pending_text(out);
                }
                if (is_stopped()) return;
                if (auto* token_parser = std::get_if<TokenToolParser>(&tool_parser);
                    token_parser != nullptr) {
                    token_parser->feed_control(
                        is_call_id ? ToolControlToken::call_id_sep : ToolControlToken::args_sep);
                }
                return;
            }
        }

        std::visit([token, &frame_sink](auto& f) { f.feed_token(token, frame_sink); }, *framer);
        drain_pending_text(out);
    }

    void flush_pipeline(std::vector<Delta>& out, bool is_eof_truncation) {
        if (is_raw_passthrough) {
            const std::string tail = utf8.flush();
            if (!tail.empty() && !is_stopped()) {
                (void)stop_matcher.push(tail, [this, &out](std::string_view safe) {
                    emit_passthrough_content(safe, out);
                });
            }
            stop_matcher.flush([this, &out](std::string_view safe) {
                emit_passthrough_content(safe, out);
            });
            return;
        }
        const FrameSink frame_sink{this, &out};
        if (auto* tag_framer = std::get_if<TagFramer>(&*framer);
            tag_framer != nullptr && tag_framer->has_active_probe()) {
            tag_framer->flush_probe(frame_sink);
            drain_pending_text(out);
        }
        const std::string tail = utf8.flush();
        if (!tail.empty() && !is_stopped()) {
            if (!std::holds_alternative<std::monostate>(tool_parser)) {
                feed_tool_chunk(tail, out);
            } else {
                std::visit([&tail, &frame_sink](auto& f) { f.feed(tail, frame_sink); }, *framer);
            }
            drain_pending_text(out);
        }
        while (!is_stopped()) {
            const bool had_tool = !std::holds_alternative<std::monostate>(tool_parser);
            const bool had_pending = framer_pending_bytes() > 0 || !pending_text.empty();
            std::visit(
                [&frame_sink, is_eof_truncation](auto& f) { f.flush(frame_sink, is_eof_truncation); },
                *framer);
            drain_pending_text(out);
            if (!std::holds_alternative<std::monostate>(tool_parser)) {
                close_tool_parser(out, is_eof_truncation);
            }
            if (!had_tool && !had_pending && framer_pending_bytes() == 0 && pending_text.empty()) {
                break;
            }
            if (framer_pending_bytes() == 0 && pending_text.empty() &&
                std::holds_alternative<std::monostate>(tool_parser)) {
                break;
            }
        }
        on_body_end(out);
    }

    void finish(std::vector<Delta>& out) {
        if (finish_reason.has_value()) return;
        const bool was_stopped =
            has_stop_token || stop_matcher.is_stopped() || is_stopped_by_tool_limit;
        if (!was_stopped) {
            flush_pipeline(out, true);
        } else {
            utf8.clear();
        }
        if (stop_matcher.is_stopped()) {
            finish_reason = "stop";
        } else if (is_stopped_by_tool_limit) {
            finish_reason = "tool_calls";
        } else if (has_stop_token) {
            finish_reason = tool_call_count == 0 ? "stop" : "tool_calls";
        } else {
            finish_reason = "length";
        }
    }
};

int ToolSink::open_call(std::string_view name, std::string_view explicit_id) const {
    const int idx = driver->tool_call_count++;
    std::string id = explicit_id.empty() ? driver->new_id() : std::string(explicit_id);
    std::string fn_name(name);
    if (driver->should_accumulate) driver->tool_calls.push_back(ToolCall{id, fn_name, ""});
    out->push_back(Delta{.tool_call = ToolCallDelta{idx, std::move(id), std::move(fn_name), ""}});
    return idx;
}

void ToolSink::append_args(int call_index, std::string_view args) const {
    if (args.empty()) return;
    if (driver->should_accumulate) {
        driver->tool_calls[static_cast<std::size_t>(call_index)].arguments += args;
    }
    out->push_back(
        Delta{.tool_call = ToolCallDelta{call_index, std::nullopt, std::nullopt, std::string(args)}});
}

bool ToolSink::finish_call() const {
    return !driver->allow_parallel_tool_calls && driver->tool_call_count >= 1;
}

void ToolSink::emit_fallback_content(std::string_view fallback) const {
    driver->on_content(fallback, *out);
}

void ToolSink::emit_remainder(std::string remainder) const {
    if (!remainder.empty()) driver->pending_text.push_back(std::move(remainder));
}

const nlohmann::ordered_json& ToolSink::tools() const noexcept { return driver->tools; }

void FrameSink::on_reasoning(std::string_view chunk) const { driver->on_reasoning(chunk, *out); }
void FrameSink::on_content(std::string_view chunk) const { driver->on_content(chunk, *out); }
void FrameSink::on_tool_begin(ToolFraming framing, std::string_view fallback_name) const {
    driver->on_tool_begin(framing, fallback_name, *out);
}
void FrameSink::on_tool_chunk(std::string_view chunk) const {
    driver->feed_tool_chunk(chunk, *out);
}
void FrameSink::on_tool_end(bool is_truncated) const {
    driver->close_tool_parser(*out, is_truncated);
}
void FrameSink::on_body_end() const { driver->on_body_end(*out); }
void FrameSink::on_post_think_close() const {
    if (driver->fmt->dialect.strip_leading_newline_after_think) {
        driver->strip_next_leading_newline = true;
    }
}
void FrameSink::adjust_reasoning_tokens(int delta) const { driver->reasoning_tokens += delta; }
void FrameSink::drain_pending_text() const { driver->drain_pending_text(*out); }
std::string FrameSink::detok_push(int32_t token) const {
    return driver->utf8.push(driver->fmt->tokenizer.token_bytes_view(token));
}
std::string FrameSink::detok_flush() const { return driver->utf8.flush(); }
bool FrameSink::has_tools() const noexcept { return !driver->tools.empty(); }
bool FrameSink::parse_tool_calls() const noexcept { return driver->parse_tool_calls; }
bool FrameSink::is_stopped() const noexcept { return driver->is_stopped(); }
bool FrameSink::is_in_think_tag() const noexcept { return driver->think_filter.in_think(); }
bool FrameSink::is_in_xml_param_value() const noexcept {
    const auto* tag_parser = std::get_if<TagToolParser>(&driver->tool_parser);
    return tag_parser != nullptr && tag_parser->is_in_param_value();
}

}  // namespace detail

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas) {
    std::vector<Delta> out;
    for (const Delta& d : deltas) {
        if (!out.empty()) {
            Delta& last = out.back();
            if (!d.reasoning_content.empty() && !last.reasoning_content.empty()) {
                last.reasoning_content += d.reasoning_content;
                continue;
            }
            if (!d.content.empty() && !last.content.empty()) {
                last.content += d.content;
                continue;
            }
            if (d.tool_call && last.tool_call && !d.tool_call->id &&
                d.tool_call->index == last.tool_call->index) {
                last.tool_call->arguments += d.tool_call->arguments;
                continue;
            }
        }
        out.push_back(d);
    }
    return out;
}

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options)
    : driver_(std::make_unique<detail::StreamDriver>(std::move(fmt), std::move(options))) {}

StreamParser::~StreamParser() noexcept = default;
StreamParser::StreamParser(StreamParser&&) noexcept = default;
StreamParser& StreamParser::operator=(StreamParser&&) noexcept = default;

void StreamParser::reset_counters_after_prefill() noexcept {
    if (!driver_) return;
    driver_->num_tokens = 0;
    driver_->reasoning_tokens = 0;
}

void StreamParser::feed(int32_t token, std::vector<Delta>& out) {
    if (!driver_) return;
    driver_->feed_token(token, out);
}

std::vector<Delta> StreamParser::feed(int32_t token) {
    std::vector<Delta> out;
    feed(token, out);
    return out;
}

void StreamParser::finish(std::vector<Delta>& out) {
    if (!driver_) return;
    driver_->finish(out);
}

std::vector<Delta> StreamParser::finish() {
    std::vector<Delta> out;
    finish(out);
    return out;
}

bool StreamParser::finished() const noexcept { return !driver_ || driver_->is_stopped(); }

Completion StreamParser::result() const {
    if (!driver_) return {};
    return Completion{driver_->reasoning,       driver_->content,
                      driver_->tool_calls,      driver_->finish_reason,
                      driver_->stop_matcher.matched_stop(), driver_->reasoning_tokens};
}

int StreamParser::num_tokens() const noexcept { return driver_ ? driver_->num_tokens : 0; }
int StreamParser::reasoning_tokens() const noexcept {
    return driver_ ? driver_->reasoning_tokens : 0;
}

const std::optional<std::string>& StreamParser::finish_reason() const noexcept {
    static const std::optional<std::string> k_empty;
    return driver_ ? driver_->finish_reason : k_empty;
}

const std::optional<std::string>& StreamParser::stop_sequence() const noexcept {
    static const std::optional<std::string> k_empty;
    return driver_ ? driver_->stop_matcher.matched_stop() : k_empty;
}

std::size_t StreamParser::pending_utf8_bytes() const noexcept {
    return driver_ ? driver_->utf8.pending_bytes() : 0;
}

std::size_t StreamParser::held_stop_bytes() const noexcept {
    return driver_ ? driver_->stop_matcher.held_bytes() : 0;
}

std::size_t StreamParser::pending_tag_bytes() const noexcept {
    if (!driver_) return 0;
    return driver_->think_filter.pending_bytes() + driver_->framer_pending_bytes();
}

}  // namespace seppia::text
