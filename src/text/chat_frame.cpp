#include "text/chat_frame.h"

#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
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

std::size_t next_utf8_len(std::string_view input, std::size_t pos) noexcept {
    if (pos >= input.size()) return 0;
    const unsigned char lead = static_cast<unsigned char>(input[pos]);
    std::size_t len = 1;
    if ((lead & 0xE0u) == 0xC0u) len = 2;
    else if ((lead & 0xF0u) == 0xE0u) len = 3;
    else if ((lead & 0xF8u) == 0xF0u) len = 4;
    return std::min(len, input.size() - pos);
}

std::int32_t decode_utf8_at(std::string_view input, std::size_t pos, std::size_t& out_len) noexcept {
    out_len = next_utf8_len(input, pos);
    if (out_len == 0) return 0;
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

bool is_ascii_ws(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

}  // namespace

void HeaderFramer::reset() {
    state_ = State::outside;
    body_kind_ = BodyKind::none;
    header_ids_.clear();
    header_.clear();
}

void HeaderFramer::on_tool_closed() {
    if (state_ == State::body && body_kind_ == BodyKind::tool) {
        body_kind_ = BodyKind::content;
    }
}

void HeaderFramer::close_body(const FrameSink& sink) {
    if (state_ != State::body) {
        if (state_ == State::header) {
            state_ = State::outside;
            header_ids_.clear();
        }
        return;
    }
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) feed(tail, sink);
    if (sink.is_stopped()) return;
    if (body_kind_ == BodyKind::tool) sink.on_tool_end();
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
        switch (it->second) {
            case ContentTokenKind::thinking:
                body_kind_ = BodyKind::thinking;
                break;
            case ContentTokenKind::content:
                body_kind_ = BodyKind::content;
                break;
            case ContentTokenKind::tool_json:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::structured_channel, uni::py_strip(header_));
                break;
            case ContentTokenKind::tool_tag:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::inline_xml, uni::py_strip(header_));
                break;
            case ContentTokenKind::tool_token:
                body_kind_ = BodyKind::tool;
                sink.on_tool_begin(ToolFraming::control_token_json, uni::py_strip(header_));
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
        (void)sink.on_tool_chunk(chunk);
    }
}

void HeaderFramer::flush(const FrameSink& sink) { close_body(sink); }

void TagFramer::reset() {
    body_kind_ = BodyKind::content;
    tool_tag_buf_.clear();
    probe_.reset();
}

void TagFramer::on_tool_closed() {
    body_kind_ = BodyKind::content;
    tool_tag_buf_.clear();
}

void TagFramer::release_probe(const FrameSink& sink) {
    if (!probe_.has_value()) return;
    const std::string held = std::move(probe_->held);
    probe_.reset();
    if (!held.empty()) feed(held, sink);
}

bool TagFramer::probe_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    const TagToolSpec& ts = fmt.dialect.tag_tools;
    if (!probe_.has_value()) return false;
    if (!ts.active() || fmt.tokenizer.is_special(token) || fmt.stop_ids.contains(token) ||
        fmt.content_kind.contains(token)) {
        release_probe(sink);
        return false;
    }
    sink.adjust_reasoning_tokens(1);
    ++probe_->token_count;
    probe_->held += sink.detok_push(token);
    const std::string_view after =
        lstrip_unicode(std::string_view(probe_->held).substr(probe_->open_tag_bytes));
    if (after.size() < ts.invoke_open.size()) {
        if (!ts.invoke_open.starts_with(after) ||
            probe_->token_count > k_max_think_tool_probe_tokens) {
            release_probe(sink);
        }
        return true;
    }
    if (!after.starts_with(ts.invoke_open)) {
        release_probe(sink);
        return true;
    }
    const std::string body = probe_->held.substr(probe_->open_tag_bytes);
    const int rollback_tokens = probe_->token_count;
    probe_.reset();
    sink.adjust_reasoning_tokens(-rollback_tokens);
    close_body(sink);
    if (sink.is_stopped()) return true;
    body_kind_ = BodyKind::tool;
    sink.on_tool_begin(ToolFraming::inline_xml);
    (void)sink.on_tool_chunk(body);
    return true;
}

void TagFramer::flush_tool_tag_buf(const FrameSink& sink) {
    if (tool_tag_buf_.empty()) return;
    const std::string held = std::move(tool_tag_buf_);
    tool_tag_buf_.clear();
    sink.on_content(held);
}

void TagFramer::close_body(const FrameSink& sink) {
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) feed(tail, sink);
    if (sink.is_stopped()) return;
    if (body_kind_ == BodyKind::content) {
        flush_tool_tag_buf(sink);
        if (sink.is_stopped()) return;
    } else if (body_kind_ == BodyKind::tool) {
        sink.on_tool_end();
    }
    sink.on_body_end();
    body_kind_ = BodyKind::content;
}

void TagFramer::route_content(std::string_view chunk, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    const ToolFraming tool_framing = fmt.effective_tool_framing();
    if (tool_framing == ToolFraming::control_token_json || fmt.dialect.tool_open.empty()) {
        sink.on_content(chunk);
        return;
    }
    const std::string_view tool_open = fmt.tool_open_tag();
    tool_tag_buf_.append(chunk);
    const std::size_t hit = tool_tag_buf_.find(tool_open);
    if (hit == std::string::npos) {
        const std::size_t safe =
            tool_tag_buf_.size() - partial_tag_suffix(tool_tag_buf_, tool_open);
        if (safe == 0) return;
        const std::string head = tool_tag_buf_.substr(0, safe);
        tool_tag_buf_.erase(0, safe);
        sink.on_content(head);
        return;
    }
    const std::string head = tool_tag_buf_.substr(0, hit);
    const std::string rest = tool_tag_buf_.substr(hit + tool_open.size());
    tool_tag_buf_.clear();
    if (!head.empty()) sink.on_content(head);
    if (sink.is_stopped()) return;
    sink.on_body_end();
    if (sink.is_stopped()) return;
    body_kind_ = BodyKind::tool;
    sink.on_tool_begin(tool_framing);
    if (!rest.empty()) (void)sink.on_tool_chunk(rest);
}

void TagFramer::feed_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    if (const auto it = fmt.content_kind.find(token); it != fmt.content_kind.end()) {
        const bool is_inline_xml = fmt.effective_tool_framing() == ToolFraming::inline_xml;
        const bool stay_literal =
            (body_kind_ == BodyKind::thinking && token != fmt.think_close_id) ||
            (body_kind_ == BodyKind::tool && is_inline_xml && token != fmt.tool_close_id &&
             token != fmt.tool_open_id);
        if (stay_literal) {
            if (body_kind_ == BodyKind::thinking) sink.adjust_reasoning_tokens(1);
            std::string decoded = sink.detok_push(token);
            if (body_kind_ == BodyKind::thinking && token == fmt.tool_open_id && sink.has_tools() &&
                is_inline_xml) {
                const std::size_t tag_bytes = decoded.size();
                probe_.emplace(ThinkToolProbe{std::move(decoded), tag_bytes, 1});
                return;
            }
            if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        if (body_kind_ == BodyKind::content && token == fmt.tool_close_id) return;
        close_body(sink);
        if (sink.is_stopped()) return;
        switch (it->second) {
            case ContentTokenKind::thinking:
                body_kind_ = BodyKind::thinking;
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
        sink.on_reasoning(chunk);
    } else if (body_kind_ == BodyKind::content) {
        route_content(chunk, sink);
    } else if (body_kind_ == BodyKind::tool) {
        (void)sink.on_tool_chunk(chunk);
    }
}

void TagFramer::flush(const FrameSink& sink) {
    if (probe_.has_value()) release_probe(sink);
    close_body(sink);
}

RecipientFramer::RecipientFramer(const FormatData& fmt) noexcept
    : fmt_(&fmt),
      prefix_full_(fmt.dialect.recipient_prefix),
      prefix_bare_(lstrip_ascii_spaces(fmt.dialect.recipient_prefix)),
      message_sep_(fmt.dialect.message_sep),
      modifier_prefix_(fmt.dialect.header_modifier_prefix),
      allow_bare_switch_(fmt.dialect.allow_bare_recipient_switch) {}

void RecipientFramer::reset() {
    state_ = State::turn_start;
    is_after_word_char_ = false;
    clear_candidate();
    inter_turn_ws_.clear();
}

void RecipientFramer::clear_candidate() noexcept {
    header_phase_ = HeaderPhase::idle;
    is_matching_full_prefix_ = false;
    sub_pos_ = 0;
    recipient_offset_ = 0;
    recipient_len_ = 0;
    modifier_len_ = 0;
    candidate_buf_.clear();
}

void RecipientFramer::on_tool_closed() {
    state_ = State::after_tool;
    is_after_word_char_ = false;
    clear_candidate();
    inter_turn_ws_.clear();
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
    if (state_ == State::body_reasoning) {
        sink.on_reasoning(chunk);
    } else {
        sink.on_content(chunk);
    }
}

void RecipientFramer::flush_inter_turn_ws(const FrameSink& sink) {
    if (inter_turn_ws_.empty()) return;
    const std::string ws = std::move(inter_turn_ws_);
    inter_turn_ws_.clear();
    emit_literal(ws, sink);
}

void RecipientFramer::commit_header(const FrameSink& sink) {
    const std::string recipient = candidate_buf_.substr(recipient_offset_, recipient_len_);
    clear_candidate();
    inter_turn_ws_.clear();
    if (state_ == State::body_reasoning || state_ == State::body_content) {
        sink.on_body_end();
        if (sink.is_stopped()) return;
    }
    is_after_word_char_ = false;
    const ChatDialect& d = fmt_->dialect;
    if (!d.text_channel.empty() && recipient == d.text_channel) {
        state_ = State::body_content;
    } else if ((!d.thinking_channel.empty() && recipient == d.thinking_channel) ||
               (!d.thinking_channel_alt.empty() && recipient == d.thinking_channel_alt)) {
        state_ = State::body_reasoning;
    } else {
        state_ = State::body_tool;
        sink.on_tool_begin(fmt_->effective_tool_framing(), recipient);
    }
}

void RecipientFramer::abort_candidate(const FrameSink& sink) {
    if (candidate_buf_.empty()) {
        clear_candidate();
        return;
    }
    const std::string replay = std::move(candidate_buf_);
    clear_candidate();
    if (state_ == State::after_tool) {
        flush_inter_turn_ws(sink);
        state_ = State::body_content;
    } else if (state_ == State::turn_start) {
        state_ = State::body_content;
    }
    if (sink.is_stopped()) return;
    std::size_t first_len = 0;
    (void)decode_utf8_at(replay, 0, first_len);
    emit_literal(std::string_view(replay).substr(0, first_len), sink);
    if (sink.is_stopped()) return;
    if (first_len < replay.size()) {
        scan_bytes(std::string_view(replay).substr(first_len), sink);
    }
}

void RecipientFramer::scan_bytes(std::string_view initial, const FrameSink& sink) {
    std::string work(initial);
    std::size_t pos = 0;
    while (pos < work.size() && !sink.is_stopped()) {
        if (state_ == State::body_tool) {
            const std::string_view rem(work.data() + pos, work.size() - pos);
            pos = work.size();
            (void)sink.on_tool_chunk(rem);
            return;
        }
        std::size_t cp_len = 0;
        (void)decode_utf8_at(work, pos, cp_len);
        const std::string_view piece(work.data() + pos, cp_len);
        pos += cp_len;

        if (header_phase_ == HeaderPhase::idle) {
            const bool can_full = !prefix_full_.empty() && prefix_full_.starts_with(piece);
            const bool can_bare =
                !prefix_bare_.empty() && prefix_bare_.starts_with(piece) &&
                (state_ == State::turn_start || state_ == State::after_tool ||
                 (allow_bare_switch_ && !is_after_word_char_));
            if (can_full) {
                header_phase_ = HeaderPhase::prefix;
                is_matching_full_prefix_ = true;
                candidate_buf_.assign(piece);
                sub_pos_ = piece.size();
                if (sub_pos_ == prefix_full_.size()) {
                    header_phase_ = HeaderPhase::recipient;
                    recipient_offset_ = candidate_buf_.size();
                    recipient_len_ = 0;
                }
                continue;
            }
            if (state_ == State::after_tool && piece.size() == 1 && is_ascii_ws(piece[0])) {
                if (inter_turn_ws_.size() < k_max_recipient_header_bytes) {
                    inter_turn_ws_.push_back(piece[0]);
                    is_after_word_char_ = false;
                    continue;
                }
                flush_inter_turn_ws(sink);
                state_ = State::body_content;
                if (sink.is_stopped()) return;
            }
            if (can_bare) {
                header_phase_ = HeaderPhase::prefix;
                is_matching_full_prefix_ = false;
                candidate_buf_.assign(piece);
                sub_pos_ = piece.size();
                if (sub_pos_ == prefix_bare_.size()) {
                    header_phase_ = HeaderPhase::recipient;
                    recipient_offset_ = candidate_buf_.size();
                    recipient_len_ = 0;
                }
                continue;
            }
            if (state_ == State::after_tool) {
                flush_inter_turn_ws(sink);
                state_ = State::body_content;
                if (sink.is_stopped()) return;
            } else if (state_ == State::turn_start) {
                state_ = State::body_content;
            }
            emit_literal(piece, sink);
            continue;
        }

        bool accepted = false;
        bool committed = false;
        if (candidate_buf_.size() + piece.size() <= k_max_recipient_header_bytes) {
            if (header_phase_ == HeaderPhase::prefix) {
                const std::string_view target =
                    is_matching_full_prefix_ ? prefix_full_ : prefix_bare_;
                if (sub_pos_ + piece.size() <= target.size() &&
                    target.compare(sub_pos_, piece.size(), piece) == 0) {
                    candidate_buf_.append(piece);
                    sub_pos_ += piece.size();
                    accepted = true;
                    if (sub_pos_ == target.size()) {
                        header_phase_ = HeaderPhase::recipient;
                        recipient_offset_ = candidate_buf_.size();
                        recipient_len_ = 0;
                    }
                }
            } else if (header_phase_ == HeaderPhase::recipient) {
                if (piece.size() == 1 && is_header_ident_byte(piece[0])) {
                    candidate_buf_.append(piece);
                    ++recipient_len_;
                    accepted = true;
                } else if (recipient_len_ > 0 && !modifier_prefix_.empty() &&
                           modifier_prefix_.starts_with(piece)) {
                    candidate_buf_.append(piece);
                    sub_pos_ = piece.size();
                    header_phase_ = sub_pos_ == modifier_prefix_.size()
                                        ? HeaderPhase::modifier_value
                                        : HeaderPhase::modifier_key;
                    modifier_len_ = 0;
                    accepted = true;
                } else if (recipient_len_ > 0 && !message_sep_.empty() &&
                           message_sep_.starts_with(piece)) {
                    candidate_buf_.append(piece);
                    sub_pos_ = piece.size();
                    accepted = true;
                    if (sub_pos_ == message_sep_.size()) {
                        committed = true;
                    } else {
                        header_phase_ = HeaderPhase::message_sep;
                    }
                }
            } else if (header_phase_ == HeaderPhase::modifier_key) {
                if (sub_pos_ + piece.size() <= modifier_prefix_.size() &&
                    modifier_prefix_.compare(sub_pos_, piece.size(), piece) == 0) {
                    candidate_buf_.append(piece);
                    sub_pos_ += piece.size();
                    accepted = true;
                    if (sub_pos_ == modifier_prefix_.size()) {
                        header_phase_ = HeaderPhase::modifier_value;
                        modifier_len_ = 0;
                    }
                }
            } else if (header_phase_ == HeaderPhase::modifier_value) {
                if (piece.size() == 1 && is_header_ident_byte(piece[0])) {
                    candidate_buf_.append(piece);
                    ++modifier_len_;
                    accepted = true;
                } else if (modifier_len_ > 0 && !message_sep_.empty() &&
                           message_sep_.starts_with(piece)) {
                    candidate_buf_.append(piece);
                    sub_pos_ = piece.size();
                    accepted = true;
                    if (sub_pos_ == message_sep_.size()) {
                        committed = true;
                    } else {
                        header_phase_ = HeaderPhase::message_sep;
                    }
                }
            } else if (header_phase_ == HeaderPhase::message_sep) {
                if (sub_pos_ + piece.size() <= message_sep_.size() &&
                    message_sep_.compare(sub_pos_, piece.size(), piece) == 0) {
                    candidate_buf_.append(piece);
                    sub_pos_ += piece.size();
                    accepted = true;
                    if (sub_pos_ == message_sep_.size()) committed = true;
                }
            }
        }

        if (committed) {
            commit_header(sink);
            continue;
        }
        if (accepted) continue;

        std::string replay = std::move(candidate_buf_);
        clear_candidate();
        if (state_ == State::after_tool) {
            flush_inter_turn_ws(sink);
            state_ = State::body_content;
        } else if (state_ == State::turn_start) {
            state_ = State::body_content;
        }
        if (sink.is_stopped()) return;
        std::size_t first_len = 0;
        (void)decode_utf8_at(replay, 0, first_len);
        emit_literal(std::string_view(replay).substr(0, first_len), sink);
        if (sink.is_stopped()) return;
        std::string next_work;
        next_work.reserve((replay.size() - first_len) + piece.size() + (work.size() - pos));
        next_work.append(replay, first_len, std::string::npos);
        next_work.append(piece);
        next_work.append(work, pos, std::string::npos);
        work = std::move(next_work);
        pos = 0;
    }
}

void RecipientFramer::feed_token(int32_t token, const FrameSink& sink) {
    const FormatData& fmt = *fmt_;
    if (fmt.turn_close_id >= 0 && token == fmt.turn_close_id) {
        const std::string tail = sink.detok_flush();
        if (!tail.empty()) feed(tail, sink);
        if (sink.is_stopped()) return;
        if (state_ == State::body_tool) {
            sink.on_tool_end();
        } else {
            if (!candidate_buf_.empty()) {
                const std::string leftover = std::move(candidate_buf_);
                clear_candidate();
                if (state_ == State::after_tool) {
                    flush_inter_turn_ws(sink);
                    state_ = State::body_content;
                } else if (state_ == State::turn_start) {
                    state_ = State::body_content;
                }
                if (!sink.is_stopped()) emit_literal(leftover, sink);
            }
            inter_turn_ws_.clear();
        }
        if (sink.is_stopped()) return;
        sink.on_body_end();
        state_ = State::turn_start;
        is_after_word_char_ = false;
        clear_candidate();
        inter_turn_ws_.clear();
        return;
    }

    if (fmt.message_sep_id >= 0 && token == fmt.message_sep_id) {
        if (state_ == State::body_tool) {
            const std::string decoded = sink.detok_push(token);
            if (!decoded.empty()) feed(decoded, sink);
            return;
        }
        const std::string tail = sink.detok_flush();
        if (!tail.empty()) feed(tail, sink);
        if (sink.is_stopped()) return;
        if ((header_phase_ == HeaderPhase::recipient && recipient_len_ > 0) ||
            (header_phase_ == HeaderPhase::modifier_value && modifier_len_ > 0)) {
            commit_header(sink);
            return;
        }
        if (header_phase_ != HeaderPhase::idle) abort_candidate(sink);
        return;
    }

    if (fmt.tokenizer.is_special(token)) {
        if (state_ == State::body_tool) {
            if (fmt.tool_open_id >= 0 && token == fmt.tool_open_id &&
                fmt.effective_tool_framing() == ToolFraming::control_token_json) {
                const std::string tail = sink.detok_flush();
                if (!tail.empty()) feed(tail, sink);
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

    if (state_ == State::body_reasoning || sink.is_in_think_tag()) {
        sink.adjust_reasoning_tokens(1);
    }
    const std::string decoded = sink.detok_push(token);
    if (!decoded.empty()) feed(decoded, sink);
}

void RecipientFramer::feed(std::string_view chunk, const FrameSink& sink) {
    if (chunk.empty()) return;
    if (state_ == State::body_tool) {
        (void)sink.on_tool_chunk(chunk);
        return;
    }
    scan_bytes(chunk, sink);
}

void RecipientFramer::flush(const FrameSink& sink) {
    const std::string tail = sink.detok_flush();
    if (!tail.empty()) feed(tail, sink);
    if (sink.is_stopped()) return;
    if (state_ == State::body_tool) {
        sink.on_tool_end();
    } else {
        if (state_ == State::after_tool) {
            flush_inter_turn_ws(sink);
            if (!candidate_buf_.empty()) state_ = State::body_content;
        }
        if (!candidate_buf_.empty() && !sink.is_stopped()) {
            const std::string leftover = std::move(candidate_buf_);
            clear_candidate();
            if (state_ == State::turn_start) state_ = State::body_content;
            emit_literal(leftover, sink);
        }
    }
    clear_candidate();
    inter_turn_ws_.clear();
    if (!sink.is_stopped()) sink.on_body_end();
}

}  // namespace seppia::text::detail
