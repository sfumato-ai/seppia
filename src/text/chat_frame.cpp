#include "text/chat_frame.h"

#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace seppia::text::detail {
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
    return uni::py_strip(scan_span).empty() ? InvokeHeaderMatch::rejected
                                            : InvokeHeaderMatch::matched;
}

}  // namespace

void ThinkBacktickState::advance(std::string_view text) noexcept {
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
                if (inline_ticks == 0u) {
                    inline_ticks = pending_run;
                } else if (inline_ticks == pending_run) {
                    inline_ticks = 0u;
                }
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

void HeaderFramer::on_tool_closed() {
    if (state_ == State::body && body_kind_ == BodyKind::tool) {
        body_kind_ = BodyKind::content;
    }
}

void HeaderFramer::close_body(const FrameSink& sink, bool is_truncated) {
    if (state_ != State::body) {
        if (state_ == State::header) {
            state_ = State::outside;
            header_ids_.clear();
        }
        return;
    }
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) {
        feed(tail, sink);
        sink.drain_pending_text();
    }
    if (sink.is_stopped()) return;
    if (body_kind_ == BodyKind::tool) sink.on_tool_end(is_truncated);
    sink.on_body_end();
    state_ = State::outside;
    body_kind_ = BodyKind::none;
}

void HeaderFramer::feed_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    if (const auto it = fmt.content_kind.find(token); it != fmt.content_kind.end()) {
        if (state_ == State::body) {
            close_body(sink);
            if (sink.is_stopped()) return;
        } else if (state_ == State::header) {
            header_ = fmt.tokenizer.decode_lossy(header_ids_);
        } else {
            header_.clear();
        }
        header_ids_.clear();
        state_ = State::body;
        const auto begin_tool = [&](ToolFraming framing) {
            if (!sink.parse_tool_calls()) {
                body_kind_ = BodyKind::content;
                return;
            }
            body_kind_ = BodyKind::tool;
            sink.on_tool_begin(framing, uni::py_strip(header_));
        };
        switch (it->second) {
            case ContentTokenKind::thinking:
                body_kind_ = BodyKind::thinking;
                break;
            case ContentTokenKind::content:
                body_kind_ = BodyKind::content;
                break;
            case ContentTokenKind::tool_json:
                begin_tool(ToolFraming::structured_channel);
                break;
            case ContentTokenKind::tool_tag:
                begin_tool(ToolFraming::inline_xml);
                break;
            case ContentTokenKind::tool_token:
                begin_tool(ToolFraming::control_token_json);
                break;
        }
        return;
    }
    if (fmt.tokenizer.is_special(token)) {
        if (fmt.turn_open_id >= 0 && token == fmt.turn_open_id) {
            close_body(sink);
            state_ = State::header;
            header_ids_.clear();
        } else if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) {
            close_body(sink);
            state_ = State::outside;
        }
        return;
    }
    if (state_ == State::header) {
        if (header_ids_.size() < k_max_header_tokens) header_ids_.push_back(token);
    } else if (state_ == State::body) {
        if (body_kind_ == BodyKind::thinking || sink.is_in_think_tag()) {
            sink.adjust_reasoning_tokens(1);
        }
        const std::string decoded = sink.detok_push(token);
        if (!decoded.empty()) feed(decoded, sink);
    }
}

void HeaderFramer::feed(std::string_view chunk, const FrameSink& sink) {
    if (chunk.empty() || state_ != State::body) return;
    if (body_kind_ == BodyKind::thinking) {
        sink.on_reasoning(chunk);
    } else if (body_kind_ == BodyKind::content) {
        sink.on_content(chunk);
    } else if (body_kind_ == BodyKind::tool) {
        sink.on_tool_chunk(chunk);
    }
}

void HeaderFramer::flush(const FrameSink& sink, bool is_truncated) {
    close_body(sink, is_truncated);
}

void TagFramer::on_tool_closed() {
    body_kind_ = BodyKind::content;
    think_bt_.reset();
    content_bt_.reset();
    tool_tag_buf_.clear();
    probe_.reset();
}

void TagFramer::commit_think_close_hit(TagProbe& probe, int extra_tokens, const FrameSink& sink) {
    sink.adjust_reasoning_tokens(1 + probe.probed_tokens + extra_tokens);
    std::string committed = std::move(probe.held);
    committed.append(static_cast<std::size_t>(probe.seen_ticks), '`');
    feed(committed, sink);
    sink.drain_pending_text();
}

void TagFramer::commit_think_close_miss(const TagProbe& probe, const FrameSink& sink) {
    close_body(sink);
    if (sink.is_stopped()) return;
    body_kind_ = BodyKind::content;
    sink.on_post_think_close();
    if (probe.seen_ticks > 0u) {
        const std::string ticks(static_cast<std::size_t>(probe.seen_ticks), '`');
        feed(ticks, sink);
        sink.drain_pending_text();
    }
}

bool TagFramer::probe_think_close(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    const bool is_ctrl = fmt.tokenizer.is_special(token) || fmt.stop_ids.contains(token) ||
                         fmt.content_kind.contains(token);
    const std::string_view raw =
        is_ctrl ? std::string_view{} : fmt.tokenizer.token_bytes_view(token);

    std::size_t lead_ticks = 0;
    while (lead_ticks < raw.size() && raw[lead_ticks] == '`') ++lead_ticks;

    if (!is_ctrl && lead_ticks > 0u) {
        const std::size_t total_ticks = static_cast<std::size_t>(probe_->seen_ticks) + lead_ticks;
        if (total_ticks > static_cast<std::size_t>(probe_->expected_ticks)) {
            const TagProbe probe = std::move(*probe_);
            probe_.reset();
            commit_think_close_miss(probe, sink);
            return sink.is_stopped();
        }
        if (total_ticks == static_cast<std::size_t>(probe_->expected_ticks) &&
            lead_ticks < raw.size()) {
            TagProbe probe = std::move(*probe_);
            probe_.reset();
            commit_think_close_hit(probe, 1, sink);
            if (sink.is_stopped()) return true;
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) {
                feed(decoded, sink);
                sink.drain_pending_text();
            }
            return true;
        }
        probe_->seen_ticks = static_cast<uint8_t>(total_ticks);
        ++probe_->probed_tokens;
        return true;
    }

    if (probe_->seen_ticks == probe_->expected_ticks) {
        TagProbe probe = std::move(*probe_);
        probe_.reset();
        commit_think_close_hit(probe, 0, sink);
        return sink.is_stopped();
    }

    const TagProbe probe = std::move(*probe_);
    probe_.reset();
    commit_think_close_miss(probe, sink);
    return sink.is_stopped();
}

void TagFramer::release_probe(const FrameSink& sink) {
    if (!probe_.has_value()) return;
    const std::string held = std::move(probe_->held);
    probe_.reset();
    if (!held.empty()) {
        feed(held, sink);
        sink.drain_pending_text();
    }
}

void TagFramer::flush_probe(const FrameSink& sink) {
    if (!probe_.has_value()) return;
    if (probe_->origin == ProbeOrigin::think_close) {
        TagProbe probe = std::move(*probe_);
        probe_.reset();
        if (probe.seen_ticks == probe.expected_ticks) {
            commit_think_close_hit(probe, 0, sink);
        } else {
            commit_think_close_miss(probe, sink);
        }
        return;
    }
    if (probe_->origin == ProbeOrigin::tool_close) {
        probe_.reset();
        close_body(sink, false);
        return;
    }
    release_probe(sink);
}

void TagFramer::commit_probe_as_tool(const FrameSink& sink) {
    const std::string body = probe_->held.substr(probe_->trigger_tag_bytes);
    const int rollback_tokens =
        probe_->origin == ProbeOrigin::thinking ? (probe_->probed_tokens + 1) : 0;
    probe_.reset();
    if (rollback_tokens > 0) sink.adjust_reasoning_tokens(-rollback_tokens);
    close_body(sink, false, false);
    if (sink.is_stopped()) return;
    body_kind_ = BodyKind::tool;
    sink.on_tool_begin(ToolFraming::inline_xml);
    if (!body.empty()) sink.on_tool_chunk(body);
}

bool TagFramer::probe_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    const TagToolSpec& tag_spec = fmt.dialect.tag_tools;
    if (!probe_.has_value()) return false;
    if (probe_->origin == ProbeOrigin::think_close) return probe_think_close(token, sink);
    if (!tag_spec.active() || fmt.tokenizer.is_special(token) || fmt.stop_ids.contains(token) ||
        fmt.content_kind.contains(token)) {
        const bool closes_tool_body =
            !tag_spec.active() || fmt.stop_ids.contains(token) ||
            (fmt.turn_close_id >= 0 && token == fmt.turn_close_id);
        if (probe_->origin == ProbeOrigin::tool_close && closes_tool_body) {
            probe_.reset();
            close_body(sink);
            return sink.is_stopped();
        }
        release_probe(sink);
        return sink.is_stopped();
    }
    if (probe_->origin == ProbeOrigin::thinking) sink.adjust_reasoning_tokens(1);
    ++probe_->probed_tokens;
    probe_->held += sink.detok_push(token);
    const std::string_view after =
        lstrip_unicode(std::string_view(probe_->held).substr(probe_->trigger_tag_bytes));
    const bool hit_cap = probe_->probed_tokens >= k_max_tag_probe_tokens ||
                         probe_->held.size() > k_max_tag_probe_bytes;
    if (probe_->origin == ProbeOrigin::tool_close) {
        if (!after.empty() || hit_cap) release_probe(sink);
        return true;
    }
    if (probe_->origin == ProbeOrigin::thinking) {
        if (after.size() < tag_spec.invoke_open.size()) {
            if (!tag_spec.invoke_open.starts_with(after) || hit_cap) release_probe(sink);
            return true;
        }
        if (!after.starts_with(tag_spec.invoke_open)) {
            release_probe(sink);
            return true;
        }
        commit_probe_as_tool(sink);
        return true;
    }

    const InvokeHeaderMatch match = match_invoke_header(after, tag_spec);
    if (match == InvokeHeaderMatch::matched) {
        commit_probe_as_tool(sink);
        return true;
    }
    if (match == InvokeHeaderMatch::rejected || hit_cap) release_probe(sink);
    return true;
}

void TagFramer::flush_tool_tag_buf(const FrameSink& sink) {
    if (tool_tag_buf_.empty()) return;
    const std::string held = std::move(tool_tag_buf_);
    tool_tag_buf_.clear();
    content_bt_.advance(held);
    sink.on_content(held);
}

void TagFramer::close_body(const FrameSink& sink, bool is_truncated, bool flush_utf8) {
    if (flush_utf8) {
        const std::string tail = sink.detok_flush();
        if (!tail.empty()) {
            feed(tail, sink);
            sink.drain_pending_text();
        }
        if (sink.is_stopped()) return;
    }
    if (body_kind_ == BodyKind::content) {
        flush_tool_tag_buf(sink);
        if (sink.is_stopped()) return;
    } else if (body_kind_ == BodyKind::tool) {
        sink.on_tool_end(is_truncated);
    }
    sink.on_body_end();
    body_kind_ = BodyKind::content;
    think_bt_.reset();
    content_bt_.reset();
}

void TagFramer::route_content(std::string_view chunk, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    const ToolFraming tool_framing = fmt.effective_tool_framing();
    if (!sink.parse_tool_calls() || tool_framing == ToolFraming::control_token_json ||
        fmt.dialect.tool_open.empty()) {
        content_bt_.advance(chunk);
        sink.on_content(chunk);
        return;
    }
    const std::string_view tool_open = fmt.tool_open_tag();
    tool_tag_buf_.append(chunk);
    while (!tool_tag_buf_.empty() && !sink.is_stopped()) {
        const std::size_t hit = tool_tag_buf_.find(tool_open);
        if (hit == std::string::npos) {
            const std::size_t safe =
                tool_tag_buf_.size() - partial_tag_suffix(tool_tag_buf_, tool_open);
            if (safe == 0) return;
            const std::string head = tool_tag_buf_.substr(0, safe);
            tool_tag_buf_.erase(0, safe);
            content_bt_.advance(head);
            sink.on_content(head);
            return;
        }
        const std::string head = tool_tag_buf_.substr(0, hit);
        if (!head.empty()) {
            content_bt_.advance(head);
            sink.on_content(head);
            if (sink.is_stopped()) {
                tool_tag_buf_.clear();
                return;
            }
        }
        if (content_bt_.in_code_span_before_non_tick()) {
            content_bt_.advance(tool_open);
            sink.on_content(tool_open);
            tool_tag_buf_.erase(0, hit + tool_open.size());
            continue;
        }
        const std::string rest = tool_tag_buf_.substr(hit + tool_open.size());
        tool_tag_buf_.clear();
        sink.on_body_end();
        if (sink.is_stopped()) return;
        body_kind_ = BodyKind::tool;
        content_bt_.reset();
        sink.on_tool_begin(tool_framing);
        if (!rest.empty()) sink.on_tool_chunk(rest);
        return;
    }
}

void TagFramer::feed_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    if (const auto it = fmt.content_kind.find(token); it != fmt.content_kind.end()) {
        const bool is_tool_marker =
            (fmt.tool_open_id >= 0 && token == fmt.tool_open_id) ||
            (fmt.tool_close_id >= 0 && token == fmt.tool_close_id) ||
            it->second == ContentTokenKind::tool_json || it->second == ContentTokenKind::tool_tag ||
            it->second == ContentTokenKind::tool_token;
        if (is_tool_marker && !sink.parse_tool_calls()) {
            if (body_kind_ == BodyKind::thinking || sink.is_in_think_tag()) {
                sink.adjust_reasoning_tokens(1);
            }
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        if (is_tool_marker && body_kind_ == BodyKind::content) {
            const std::string tail = sink.detok_flush();
            if (!tail.empty()) {
                feed(tail, sink);
                sink.drain_pending_text();
                if (sink.is_stopped()) return;
            }
            flush_tool_tag_buf(sink);
            if (sink.is_stopped()) return;
            if (content_bt_.in_code_span_before_non_tick()) {
                const std::string decoded = sink.detok_push(token);
                if (!decoded.empty()) {
                    content_bt_.advance(decoded);
                    sink.on_content(decoded);
                }
                return;
            }
        }
        const bool is_inline_xml = fmt.effective_tool_framing() == ToolFraming::inline_xml;
        const bool has_tag_tools = is_inline_xml && fmt.dialect.tag_tools.active();
        const bool probe_from_thinking = body_kind_ == BodyKind::thinking &&
                                         token == fmt.tool_open_id && sink.parse_tool_calls() &&
                                         sink.has_tools() && has_tag_tools &&
                                         !think_bt_.in_code_span_before_non_tick();
        const bool probe_from_tool_open =
            body_kind_ == BodyKind::tool && token == fmt.tool_open_id && has_tag_tools;
        const bool probe_from_tool_close = body_kind_ == BodyKind::tool &&
                                           token == fmt.tool_close_id && has_tag_tools &&
                                           sink.is_in_xml_param_value();
        if (probe_from_thinking || probe_from_tool_open || probe_from_tool_close) {
            const std::string tail = sink.detok_flush();
            if (!tail.empty()) {
                feed(tail, sink);
                sink.drain_pending_text();
                if (sink.is_stopped()) return;
            }
            if (probe_from_thinking) sink.adjust_reasoning_tokens(1);
            std::string decoded = sink.detok_push(token);
            if (decoded.size() <= k_max_tag_probe_bytes) {
                const ProbeOrigin origin = probe_from_thinking   ? ProbeOrigin::thinking
                                           : probe_from_tool_open ? ProbeOrigin::tool_open
                                                                  : ProbeOrigin::tool_close;
                const std::size_t tag_bytes = decoded.size();
                probe_.emplace(TagProbe{
                    .origin = origin,
                    .held = std::move(decoded),
                    .trigger_tag_bytes = tag_bytes,
                    .probed_tokens = 0,
                    .expected_ticks = 0,
                    .seen_ticks = 0,
                });
                return;
            }
            if (probe_from_tool_close) {
                close_body(sink);
            } else if (!decoded.empty()) {
                feed(decoded, sink);
            }
            return;
        }
        if (body_kind_ == BodyKind::thinking && fmt.think_close_id >= 0 &&
            token == fmt.think_close_id) {
            const std::string tail = sink.detok_flush();
            if (!tail.empty()) {
                feed(tail, sink);
                sink.drain_pending_text();
                if (sink.is_stopped()) return;
            }
            const uint8_t open_ticks = think_bt_.open_inline_ticks_at_end();
            if (open_ticks > 0u) {
                std::string decoded = sink.detok_push(token);
                decoded += sink.detok_flush();
                if (decoded.size() <= k_max_tag_probe_bytes) {
                    TagProbe p;
                    p.origin = ProbeOrigin::think_close;
                    p.trigger_tag_bytes = decoded.size();
                    p.held = std::move(decoded);
                    p.expected_ticks = open_ticks;
                    probe_.emplace(std::move(p));
                    return;
                }
            }
        }
        const bool stay_literal =
            (body_kind_ == BodyKind::thinking && token != fmt.think_close_id) ||
            (body_kind_ == BodyKind::tool && is_inline_xml && token != fmt.tool_close_id &&
             token != fmt.tool_open_id);
        if (stay_literal) {
            if (body_kind_ == BodyKind::thinking) sink.adjust_reasoning_tokens(1);
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        if (body_kind_ == BodyKind::content && token == fmt.tool_close_id) return;
        if (body_kind_ == BodyKind::content && fmt.think_close_id >= 0 &&
            token == fmt.think_close_id && !sink.is_in_think_tag()) {
            return;
        }
        close_body(sink);
        if (sink.is_stopped()) return;
        switch (it->second) {
            case ContentTokenKind::thinking:
                body_kind_ = BodyKind::thinking;
                think_bt_.reset();
                break;
            case ContentTokenKind::content:
                body_kind_ = BodyKind::content;
                break;
            case ContentTokenKind::tool_json:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::structured_channel);
                break;
            case ContentTokenKind::tool_tag:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::inline_xml);
                break;
            case ContentTokenKind::tool_token:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::control_token_json);
                break;
        }
        if (fmt.think_close_id >= 0 && token == fmt.think_close_id) {
            sink.on_post_think_close();
        }
        return;
    }
    const bool is_tool_sep = (fmt.tool_args_id >= 0 && token == fmt.tool_args_id) ||
                             (fmt.tool_call_id_id >= 0 && token == fmt.tool_call_id_id);
    if (is_tool_sep &&
        (!sink.parse_tool_calls() ||
         (body_kind_ == BodyKind::content && content_bt_.in_code_span_before_non_tick()))) {
        if (body_kind_ == BodyKind::thinking || sink.is_in_think_tag()) {
            sink.adjust_reasoning_tokens(1);
        }
        const std::string decoded = sink.detok_push(token);
        if (!decoded.empty()) feed(decoded, sink);
        return;
    }
    if (fmt.tokenizer.is_special(token)) {
        if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) close_body(sink);
        return;
    }
    if (body_kind_ == BodyKind::thinking || sink.is_in_think_tag()) {
        sink.adjust_reasoning_tokens(1);
    }
    const std::string decoded = sink.detok_push(token);
    if (!decoded.empty()) feed(decoded, sink);
}

void TagFramer::feed(std::string_view chunk, const FrameSink& sink) {
    if (chunk.empty()) return;
    if (body_kind_ == BodyKind::thinking) {
        think_bt_.advance(chunk);
        sink.on_reasoning(chunk);
    } else if (body_kind_ == BodyKind::content) {
        route_content(chunk, sink);
    } else if (body_kind_ == BodyKind::tool) {
        sink.on_tool_chunk(chunk);
    }
}

void TagFramer::flush(const FrameSink& sink, bool is_truncated) {
    if (probe_.has_value()) flush_probe(sink);
    close_body(sink, is_truncated);
}

RecipientFramer::RecipientFramer(const FormatData& fmt) noexcept
    : fmt_(&fmt),
      prefix_full_(fmt.dialect.recipient_prefix),
      prefix_bare_(lstrip_ascii_spaces(fmt.dialect.recipient_prefix)),
      message_sep_(fmt.dialect.message_sep),
      modifier_prefix_(fmt.dialect.header_modifier_prefix),
      allow_bare_switch_(fmt.dialect.allow_bare_recipient_switch) {}

void RecipientFramer::clear_candidate() noexcept {
    header_phase_ = HeaderPhase::idle;
    is_matching_full_prefix_ = false;
    candidate_reasoning_tokens_ = 0;
    match_offset_bytes_ = 0;
    recipient_offset_bytes_ = 0;
    recipient_bytes_ = 0;
    modifier_bytes_ = 0;
    candidate_buf_.clear();
}

void RecipientFramer::on_tool_closed() {
    state_ = State::after_tool;
    is_after_word_char_ = false;
    clear_candidate();
    inter_turn_whitespace_.clear();
    body_bt_.reset();
}

void RecipientFramer::update_word_boundary(std::string_view emitted) noexcept {
    std::size_t pos = 0;
    while (pos < emitted.size()) {
        std::size_t len = 0;
        const std::int32_t cp = decode_utf8_at(emitted, pos, len);
        is_after_word_char_ = is_unicode_word_codepoint(cp);
        pos += len;
    }
}

void RecipientFramer::emit_literal(std::string_view chunk, const FrameSink& sink) {
    if (chunk.empty()) return;
    update_word_boundary(chunk);
    body_bt_.advance(chunk);
    if (state_ == State::body_reasoning) {
        token_emitted_reasoning_ = true;
        sink.on_reasoning(chunk);
    } else {
        sink.on_content(chunk);
    }
}

void RecipientFramer::flush_inter_turn_whitespace(const FrameSink& sink) {
    if (inter_turn_whitespace_.empty()) return;
    const std::string ws = std::move(inter_turn_whitespace_);
    inter_turn_whitespace_.clear();
    emit_literal(ws, sink);
}

void RecipientFramer::commit_header(const FrameSink& sink) {
    const std::string recipient = candidate_buf_.substr(recipient_offset_bytes_, recipient_bytes_);
    const int rollback_tokens =
        state_ == State::body_reasoning ? candidate_reasoning_tokens_ : 0;
    clear_candidate();
    token_committed_header_ = true;
    if (rollback_tokens > 0) sink.adjust_reasoning_tokens(-rollback_tokens);
    inter_turn_whitespace_.clear();
    if (state_ == State::body_reasoning || state_ == State::body_content) {
        sink.on_body_end();
        if (sink.is_stopped()) return;
    }
    is_after_word_char_ = false;
    body_bt_.reset();
    const ChatDialect& d = fmt_->dialect;
    if ((!d.text_channel.empty() && recipient == d.text_channel) ||
        (!d.tool_text_channel.empty() && recipient == d.tool_text_channel)) {
        state_ = State::body_content;
    } else if ((!d.thinking_channel.empty() && recipient == d.thinking_channel) ||
               (!d.thinking_channel_alt.empty() && recipient == d.thinking_channel_alt)) {
        state_ = State::body_reasoning;
    } else if (!sink.parse_tool_calls()) {
        state_ = State::body_content;
    } else {
        state_ = State::body_tool;
        sink.on_tool_begin(fmt_->effective_tool_framing(), recipient);
    }
}

bool RecipientFramer::try_start_candidate(std::string_view piece, const FrameSink& sink) {
    if (state_ == State::after_tool && piece.size() == 1 && is_ascii_whitespace(piece[0])) {
        if (inter_turn_whitespace_.size() < k_max_recipient_header_bytes) {
            inter_turn_whitespace_.push_back(piece[0]);
            is_after_word_char_ = false;
            return true;
        }
        flush_inter_turn_whitespace(sink);
        state_ = State::body_content;
        if (sink.is_stopped()) return true;
    }
    const bool can_full = !prefix_full_.empty() && prefix_full_.starts_with(piece);
    const bool can_bare =
        !prefix_bare_.empty() && prefix_bare_.starts_with(piece) &&
        (state_ == State::turn_start || state_ == State::after_tool ||
         (allow_bare_switch_ && !is_after_word_char_));
    if (can_full || can_bare) {
        header_phase_ = HeaderPhase::prefix;
        is_matching_full_prefix_ = can_full;
        candidate_buf_.assign(piece);
        match_offset_bytes_ = piece.size();
        const std::string_view target = can_full ? prefix_full_ : prefix_bare_;
        if (match_offset_bytes_ == target.size()) {
            header_phase_ = HeaderPhase::recipient;
            recipient_offset_bytes_ = candidate_buf_.size();
            recipient_bytes_ = 0;
        }
        return true;
    }
    return false;
}

RecipientFramer::CandidateStep RecipientFramer::advance_candidate(std::string_view piece) {
    if (candidate_buf_.size() + piece.size() > k_max_recipient_header_bytes) {
        return CandidateStep::rejected;
    }
    if (header_phase_ == HeaderPhase::role) {
        if (piece.size() == 1 && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            return CandidateStep::accepted;
        }
        if (!prefix_full_.empty() && prefix_full_.starts_with(piece)) {
            candidate_buf_.append(piece);
            is_matching_full_prefix_ = true;
            match_offset_bytes_ = piece.size();
            if (match_offset_bytes_ == prefix_full_.size()) {
                header_phase_ = HeaderPhase::recipient;
                recipient_offset_bytes_ = candidate_buf_.size();
                recipient_bytes_ = 0;
            } else {
                header_phase_ = HeaderPhase::prefix;
            }
            return CandidateStep::accepted;
        }
        if (!prefix_bare_.empty() &&
            candidate_buf_.size() + piece.size() <= prefix_bare_.size() &&
            prefix_bare_.compare(0, candidate_buf_.size(), candidate_buf_) == 0 &&
            prefix_bare_.compare(candidate_buf_.size(), piece.size(), piece) == 0) {
            candidate_buf_.append(piece);
            is_matching_full_prefix_ = false;
            match_offset_bytes_ = candidate_buf_.size();
            if (match_offset_bytes_ == prefix_bare_.size()) {
                header_phase_ = HeaderPhase::recipient;
                recipient_offset_bytes_ = candidate_buf_.size();
                recipient_bytes_ = 0;
            } else {
                header_phase_ = HeaderPhase::prefix;
            }
            return CandidateStep::accepted;
        }
        return CandidateStep::rejected;
    }
    if (header_phase_ == HeaderPhase::prefix) {
        const std::string_view target = is_matching_full_prefix_ ? prefix_full_ : prefix_bare_;
        if (match_offset_bytes_ + piece.size() > target.size() ||
            target.compare(match_offset_bytes_, piece.size(), piece) != 0) {
            return CandidateStep::rejected;
        }
        candidate_buf_.append(piece);
        match_offset_bytes_ += piece.size();
        if (match_offset_bytes_ == target.size()) {
            header_phase_ = HeaderPhase::recipient;
            recipient_offset_bytes_ = candidate_buf_.size();
            recipient_bytes_ = 0;
        }
        return CandidateStep::accepted;
    }
    if (header_phase_ == HeaderPhase::recipient) {
        if (piece.size() == 1 && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            ++recipient_bytes_;
            return CandidateStep::accepted;
        }
        if (recipient_bytes_ > 0 && !modifier_prefix_.empty() &&
            modifier_prefix_.starts_with(piece)) {
            candidate_buf_.append(piece);
            match_offset_bytes_ = piece.size();
            header_phase_ = match_offset_bytes_ == modifier_prefix_.size()
                                ? HeaderPhase::modifier_value
                                : HeaderPhase::modifier_key;
            modifier_bytes_ = 0;
            return CandidateStep::accepted;
        }
        if (recipient_bytes_ > 0 && !message_sep_.empty() && message_sep_.starts_with(piece)) {
            candidate_buf_.append(piece);
            match_offset_bytes_ = piece.size();
            if (match_offset_bytes_ == message_sep_.size()) return CandidateStep::committed;
            header_phase_ = HeaderPhase::message_sep;
            return CandidateStep::accepted;
        }
        return CandidateStep::rejected;
    }
    if (header_phase_ == HeaderPhase::modifier_key) {
        if (match_offset_bytes_ + piece.size() > modifier_prefix_.size() ||
            modifier_prefix_.compare(match_offset_bytes_, piece.size(), piece) != 0) {
            return CandidateStep::rejected;
        }
        candidate_buf_.append(piece);
        match_offset_bytes_ += piece.size();
        if (match_offset_bytes_ == modifier_prefix_.size()) {
            header_phase_ = HeaderPhase::modifier_value;
            modifier_bytes_ = 0;
        }
        return CandidateStep::accepted;
    }
    if (header_phase_ == HeaderPhase::modifier_value) {
        if (piece.size() == 1 && is_header_ident_byte(piece[0])) {
            candidate_buf_.append(piece);
            ++modifier_bytes_;
            return CandidateStep::accepted;
        }
        if (modifier_bytes_ > 0 && !message_sep_.empty() && message_sep_.starts_with(piece)) {
            candidate_buf_.append(piece);
            match_offset_bytes_ = piece.size();
            if (match_offset_bytes_ == message_sep_.size()) return CandidateStep::committed;
            header_phase_ = HeaderPhase::message_sep;
            return CandidateStep::accepted;
        }
        return CandidateStep::rejected;
    }
    if (match_offset_bytes_ + piece.size() > message_sep_.size() ||
        message_sep_.compare(match_offset_bytes_, piece.size(), piece) != 0) {
        return CandidateStep::rejected;
    }
    candidate_buf_.append(piece);
    match_offset_bytes_ += piece.size();
    return match_offset_bytes_ == message_sep_.size() ? CandidateStep::committed
                                                      : CandidateStep::accepted;
}

void RecipientFramer::emit_candidate_head_and_queue_replay(std::string& replay_buf,
                                                           std::size_t& replay_pos,
                                                           std::string_view failed_piece,
                                                           const FrameSink& sink) {
    const std::string failed = std::move(candidate_buf_);
    clear_candidate();
    if (state_ == State::after_tool) {
        flush_inter_turn_whitespace(sink);
        state_ = State::body_content;
    } else if (state_ == State::turn_start) {
        state_ = State::body_content;
    }
    if (sink.is_stopped()) return;
    if (failed.empty()) {
        if (!failed_piece.empty()) emit_literal(failed_piece, sink);
        return;
    }
    std::size_t first_len = 0;
    (void)decode_utf8_at(failed, 0, first_len);
    emit_literal(std::string_view(failed).substr(0, first_len), sink);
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

void RecipientFramer::scan_bytes(std::string_view input, const FrameSink& sink) {
    std::string replay_buf;
    std::size_t replay_pos = 0;
    std::size_t input_pos = 0;

    while ((replay_pos < replay_buf.size() || input_pos < input.size()) && !sink.is_stopped()) {
        if (state_ == State::body_tool) {
            if (replay_pos < replay_buf.size()) {
                const std::string_view rem(replay_buf.data() + replay_pos,
                                           replay_buf.size() - replay_pos);
                replay_pos = replay_buf.size();
                sink.on_tool_chunk(rem);
                if (sink.is_stopped()) return;
            }
            if (input_pos < input.size()) {
                const std::string_view rem = input.substr(input_pos);
                input_pos = input.size();
                sink.on_tool_chunk(rem);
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

        if (header_phase_ == HeaderPhase::idle) {
            const bool in_code_span =
                (state_ == State::body_content || state_ == State::body_reasoning) &&
                body_bt_.in_code_span_before_non_tick();
            if (!in_code_span && try_start_candidate(piece, sink)) {
                continue;
            }
            if (state_ == State::after_tool) {
                flush_inter_turn_whitespace(sink);
                state_ = State::body_content;
                if (sink.is_stopped()) return;
            } else if (state_ == State::turn_start) {
                state_ = State::body_content;
            }
            emit_literal(piece, sink);
            continue;
        }

        const CandidateStep step = advance_candidate(piece);
        if (step == CandidateStep::committed) {
            commit_header(sink);
        } else if (step == CandidateStep::rejected) {
            emit_candidate_head_and_queue_replay(replay_buf, replay_pos, piece, sink);
        }
    }
}

void RecipientFramer::close_turn(const FrameSink& sink, bool is_truncated) {
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) {
        feed(tail, sink);
        sink.drain_pending_text();
    }
    if (sink.is_stopped()) return;
    if (state_ == State::body_tool) {
        sink.on_tool_end(is_truncated);
        if (sink.is_stopped()) return;
    }
    if (!candidate_buf_.empty()) {
        const std::string leftover = std::move(candidate_buf_);
        clear_candidate();
        if (state_ == State::after_tool) {
            flush_inter_turn_whitespace(sink);
            state_ = State::body_content;
        } else if (state_ == State::turn_start) {
            state_ = State::body_content;
        }
        if (!sink.is_stopped()) emit_literal(leftover, sink);
    }
    inter_turn_whitespace_.clear();
    if (sink.is_stopped()) return;
    sink.on_body_end();
    state_ = State::turn_start;
    is_after_word_char_ = false;
    clear_candidate();
    inter_turn_whitespace_.clear();
    body_bt_.reset();
}

void RecipientFramer::feed_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) {
        close_turn(sink);
        return;
    }
    if (fmt.turn_open_id >= 0 && token == fmt.turn_open_id) {
        close_turn(sink);
        if (!sink.is_stopped() && (!prefix_full_.empty() || !prefix_bare_.empty())) {
            header_phase_ = HeaderPhase::role;
        }
        return;
    }

    if (fmt.message_sep_id >= 0 && token == fmt.message_sep_id) {
        if (state_ == State::body_tool) {
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        const std::string tail = sink.detok_flush();
        if (!tail.empty()) {
            feed(tail, sink);
            sink.drain_pending_text();
        }
        if (sink.is_stopped()) return;
        if ((header_phase_ == HeaderPhase::recipient && recipient_bytes_ > 0) ||
            (header_phase_ == HeaderPhase::modifier_value && modifier_bytes_ > 0)) {
            commit_header(sink);
            return;
        }
        if (header_phase_ != HeaderPhase::idle) {
            std::string replay_buf;
            std::size_t replay_pos = 0;
            emit_candidate_head_and_queue_replay(replay_buf, replay_pos, {}, sink);
            if (!replay_buf.empty() && !sink.is_stopped()) scan_bytes(replay_buf, sink);
            return;
        }
        if ((state_ == State::body_reasoning || state_ == State::body_content) &&
            body_bt_.in_code_span_before_non_tick()) {
            if (state_ == State::body_reasoning) sink.adjust_reasoning_tokens(1);
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) emit_literal(decoded, sink);
        }
        return;
    }

    if (fmt.tokenizer.is_special(token)) {
        if (state_ == State::body_tool) {
            if (fmt.tool_open_id >= 0 && token == fmt.tool_open_id &&
                fmt.effective_tool_framing() == ToolFraming::control_token_json) {
                const std::string tail = sink.detok_flush();
                if (!tail.empty()) {
                    feed(tail, sink);
                    sink.drain_pending_text();
                }
                if (sink.is_stopped()) return;
                sink.on_tool_end();
                if (sink.is_stopped()) return;
                sink.on_tool_begin(ToolFraming::control_token_json);
                return;
            }
            if ((fmt.tool_open_id >= 0 && token == fmt.tool_open_id) ||
                (fmt.tool_close_id >= 0 && token == fmt.tool_close_id)) {
                const std::string decoded = sink.detok_push(token);
                if (!decoded.empty()) feed(decoded, sink);
                return;
            }
        }
        return;
    }

    const bool was_body_reasoning = (state_ == State::body_reasoning);
    if (was_body_reasoning || sink.is_in_think_tag()) {
        sink.adjust_reasoning_tokens(1);
    }
    token_emitted_reasoning_ = false;
    token_committed_header_ = false;
    const std::string decoded = sink.detok_push(token);
    if (!decoded.empty()) feed(decoded, sink);
    if (was_body_reasoning && !token_emitted_reasoning_) {
        if (token_committed_header_) {
            sink.adjust_reasoning_tokens(-1);
        } else if (header_phase_ != HeaderPhase::idle && !decoded.empty()) {
            ++candidate_reasoning_tokens_;
        }
    }
}

void RecipientFramer::feed(std::string_view chunk, const FrameSink& sink) {
    if (chunk.empty()) return;
    if (state_ == State::body_tool) {
        sink.on_tool_chunk(chunk);
        return;
    }
    scan_bytes(chunk, sink);
}

void RecipientFramer::flush(const FrameSink& sink, bool is_truncated) {
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) {
        feed(tail, sink);
        sink.drain_pending_text();
    }
    if (sink.is_stopped()) return;
    if (state_ == State::body_tool) {
        sink.on_tool_end(is_truncated);
    } else if (!candidate_buf_.empty()) {
        const std::string leftover = std::move(candidate_buf_);
        clear_candidate();
        if (state_ == State::after_tool) {
            flush_inter_turn_whitespace(sink);
            state_ = State::body_content;
        } else if (state_ == State::turn_start) {
            state_ = State::body_content;
        }
        if (!sink.is_stopped()) emit_literal(leftover, sink);
    }
    clear_candidate();
    inter_turn_whitespace_.clear();
    body_bt_.reset();
    if (!sink.is_stopped()) sink.on_body_end();
}

}  // namespace seppia::text::detail
