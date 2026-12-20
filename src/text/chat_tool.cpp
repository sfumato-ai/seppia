#include "text/chat_tool.h"

#include "core/parse.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace seppia::text::detail {
namespace {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

struct PrefixMatch {
    std::string name_literal;
    std::size_t end = 0;
};

struct ParsedJsonToolCall {
    std::string name;
    std::string arguments;
};

std::optional<PrefixMatch> match_tool_prefix(std::string_view input) {
    std::size_t pos = 0;
    const auto skip_ws = [&] {
        while (pos < input.size()) {
            const auto cp = uni::utf8_codepoint_at(input, pos, "tool call");
            if (!uni::is_py_space(cp.value)) break;
            pos += cp.length;
        }
    };
    const auto literal = [&](std::string_view lit) {
        if (pos + lit.size() > input.size() || input.compare(pos, lit.size(), lit) != 0) return false;
        pos += lit.size();
        return true;
    };
    skip_ws();
    if (!literal("{")) return std::nullopt;
    skip_ws();
    if (!literal("\"name\"")) return std::nullopt;
    skip_ws();
    if (!literal(":")) return std::nullopt;
    skip_ws();
    const std::size_t start = pos;
    if (!literal("\"")) return std::nullopt;
    while (true) {
        if (pos >= input.size()) return std::nullopt;
        if (input[pos] == '"') break;
        if (input[pos] == '\\') {
            if (pos + 1 >= input.size()) return std::nullopt;
            pos += 1 + uni::utf8_codepoint_at(input, pos + 1, "tool call").length;
        } else {
            pos += uni::utf8_codepoint_at(input, pos, "tool call").length;
        }
    }
    ++pos;
    PrefixMatch match;
    match.name_literal = std::string(input.substr(start, pos - start));
    skip_ws();
    if (!literal(",")) return std::nullopt;
    skip_ws();
    if (!literal("\"args\"") && !literal("\"arguments\"") && !literal("\"parameters\"")) {
        return std::nullopt;
    }
    skip_ws();
    if (!literal(":")) return std::nullopt;
    skip_ws();
    match.end = pos;
    return match;
}

std::string decode_name_literal(std::string_view literal) {
    try {
        const Json loaded = py::json_loads(literal);
        if (loaded.is_string()) return loaded.get<std::string>();
    } catch (const py::JsonDecodeError&) {
    }
    return {};
}

std::size_t args_emit_len(std::string_view tail) {
    tail = uni::py_rstrip(tail);
    if (!tail.empty() && tail.back() == '}') tail.remove_suffix(1);
    return tail.size();
}

std::optional<ParsedJsonToolCall> parse_json_tool_call(std::string_view body,
                                                       std::string_view fallback_name,
                                                       bool allow_prefix_recovery) {
    const std::string_view stripped = uni::py_strip(body);
    if (stripped.empty() && fallback_name.empty()) return std::nullopt;

    std::optional<Json> obj;
    try {
        obj = py::json_loads(stripped);
    } catch (const py::JsonDecodeError&) {
        obj.reset();
    }

    if (obj && obj->is_object()) {
        std::string name(fallback_name);
        const Json* n = get_field(*obj, "name");
        if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) {
            name = n->get<std::string>();
        }
        if (name.empty()) return std::nullopt;

        std::string serialized_args = "{}";
        for (const char* key : {"arguments", "parameters", "args"}) {
            const Json* a = get_field(*obj, key);
            if (is_none(a)) continue;
            if (a->is_string()) {
                const std::string& raw = a->get_ref<const std::string&>();
                if (raw.empty()) {
                    serialized_args = "{}";
                } else {
                    try {
                        const Json parsed = py::json_loads(raw);
                        serialized_args = parsed.is_object() ? py::json_dumps(parsed) : raw;
                    } catch (const py::JsonDecodeError&) {
                        serialized_args = raw;
                    }
                }
            } else {
                serialized_args = py::json_dumps(*a);
            }
            break;
        }
        return ParsedJsonToolCall{std::move(name), std::move(serialized_args)};
    }

    if (allow_prefix_recovery) {
        if (const auto m = match_tool_prefix(stripped)) {
            std::string parsed_name = decode_name_literal(m->name_literal);
            if (parsed_name.empty()) parsed_name = std::string(fallback_name);
            if (!parsed_name.empty()) {
                return ParsedJsonToolCall{std::move(parsed_name),
                                          std::string(uni::py_strip(stripped.substr(m->end)))};
            }
        }
    }

    if (!fallback_name.empty()) {
        return ParsedJsonToolCall{std::string(fallback_name), std::string(stripped)};
    }
    return std::nullopt;
}

bool is_partial_prefix(std::string_view input, std::string_view tag) noexcept {
    return !tag.empty() && input.size() < tag.size() && tag.starts_with(input);
}

std::string_view unwrap_newlines(std::string_view value) noexcept {
    if (value.starts_with('\n')) value.remove_prefix(1);
    if (value.ends_with('\n')) value.remove_suffix(1);
    return value;
}

void erase_leading_ws(std::string& buf) {
    buf.erase(0, buf.size() - lstrip_unicode(buf).size());
}

void erase_to_next_tag(std::string& buf) {
    const std::size_t lt = buf.find('<', 1);
    buf.erase(0, lt == std::string::npos ? buf.size() : lt);
}

const Json* param_schema(const Json& tools, std::string_view function, std::string_view param) {
    if (!tools.is_array()) return nullptr;
    for (const Json& tool : tools) {
        const Json* func = get_field(tool, "function");
        if (func == nullptr || !func->is_object()) func = &tool;
        const Json* name = get_field(*func, "name");
        if (name == nullptr || !name->is_string() ||
            name->get_ref<const std::string&>() != function) {
            continue;
        }
        const Json* params = get_field(*func, "parameters");
        if (params == nullptr) params = get_field(*func, "input_schema");
        const Json* props = params != nullptr ? get_field(*params, "properties") : nullptr;
        if (props == nullptr) return nullptr;
        const auto it = props->find(std::string(param));
        return it == props->end() ? nullptr : &*it;
    }
    return nullptr;
}

bool is_string_schema(const Json& schema) {
    const Json* type = get_field(schema, "type");
    if (type != nullptr && type->is_string()) return *type == "string";
    if (type != nullptr && type->is_array()) {
        bool any = false;
        for (const Json& t : *type) {
            if (t == "null") continue;
            if (t != "string") return false;
            any = true;
        }
        return any;
    }
    const Json* values = get_field(schema, "enum");
    return type == nullptr && values != nullptr && values->is_array() && !values->empty() &&
           std::all_of(values->begin(), values->end(), [](const Json& v) { return v.is_string(); });
}

bool is_known_string_param(const Json& tools, std::string_view function, std::string_view param,
                           std::optional<bool> attr) {
    if (attr.has_value()) return *attr;
    const Json* schema = param_schema(tools, function, param);
    return schema != nullptr && is_string_schema(*schema);
}

std::size_t trim_trailing_utf8_split(std::string_view buf, std::size_t cut) noexcept {
    std::size_t steps = 0;
    while (cut > 0 && cut < buf.size() && steps < 3u &&
           (static_cast<unsigned char>(buf[cut]) & 0xC0u) == 0x80u) {
        --cut;
        ++steps;
    }
    return cut;
}

std::string coerce_param(const Json& tools, std::string_view function, std::string_view param,
                         std::string_view raw, bool force_non_string) {
    const Json* schema = force_non_string ? nullptr : param_schema(tools, function, param);
    if (schema == nullptr || !is_string_schema(*schema)) {
        const std::string_view lit = parse::trim_ascii(raw);
        if (lit == "True") return "true";
        if (lit == "False") return "false";
        if (lit == "None") return "null";
        try {
            const Json value = py::json_loads(raw);
            if (!value.is_number_float() || std::isfinite(value.get<double>())) {
                return py::json_dumps(value);
            }
        } catch (const py::JsonDecodeError&) {
        }
    }
    return py::json_dumps(Json(std::string(raw)));
}

}  // namespace

JsonToolParser::JsonToolParser(std::string fallback_name, std::string_view close_tag,
                               bool close_on_complete_object)
    : fallback_name_(std::move(fallback_name)),
      close_tag_(close_tag),
      close_on_complete_object_(close_on_complete_object) {}

void JsonToolParser::reset() {
    call_index_ = -1;
    prefix_buf_.clear();
    pending_args_.clear();
    close_hold_.clear();
    json_str_.reset();
    close_scan_str_.reset();
    is_prefix_matched_ = false;
    has_open_brace_ = false;
    brace_depth_ = 0;
}

void JsonToolParser::flush_pending_args(const ToolSink& sink) {
    if (call_index_ < 0) return;
    const std::size_t emit_len = args_emit_len(pending_args_);
    if (emit_len > 0) {
        sink.append_args(call_index_, std::string_view(pending_args_).substr(0, emit_len));
        pending_args_.erase(0, emit_len);
    }
}

void JsonToolParser::consume_payload(std::string_view payload, const ToolSink& sink) {
    if (payload.empty()) return;
    json_str_.feed(payload);
    if (!is_prefix_matched_) {
        prefix_buf_.append(payload);
        const auto match = match_tool_prefix(prefix_buf_);
        if (!match) return;
        std::string name = decode_name_literal(match->name_literal);
        if (name.empty()) name = fallback_name_;
        if (name.empty()) return;
        is_prefix_matched_ = true;
        pending_args_.assign(prefix_buf_, match->end, std::string::npos);
        prefix_buf_.clear();
        prefix_buf_.shrink_to_fit();
        call_index_ = sink.open_call(name);
        flush_pending_args(sink);
        return;
    }
    pending_args_.append(payload);
    flush_pending_args(sink);
}

ToolParseResult JsonToolParser::feed(std::string_view chunk, const ToolSink& sink) {
    if (chunk.empty()) return {};

    if (!close_tag_.empty()) {
        close_hold_.append(chunk);
        JsonStringTracker scan = close_scan_str_;
        std::size_t safe_end = close_hold_.size();
        for (std::size_t i = 0; i < close_hold_.size(); ++i) {
            if (!scan.is_in_string && close_hold_[i] == close_tag_[0]) {
                const std::size_t avail = close_hold_.size() - i;
                if (avail >= close_tag_.size()) {
                    if (std::string_view(close_hold_).compare(i, close_tag_.size(), close_tag_) ==
                        0) {
                        const std::string payload = close_hold_.substr(0, i);
                        std::string rem = close_hold_.substr(i + close_tag_.size());
                        close_hold_.clear();
                        consume_payload(payload, sink);
                        const bool hit_limit = flush(sink);
                        return ToolParseResult{
                            hit_limit ? ToolParseStatus::limit_reached : ToolParseStatus::closed,
                            hit_limit ? std::string{} : std::move(rem),
                        };
                    }
                } else if (close_tag_.starts_with(std::string_view(close_hold_).substr(i))) {
                    safe_end = i;
                    break;
                }
            }
            scan.feed(close_hold_[i]);
        }
        if (safe_end > 0) {
            const std::string_view safe_view(close_hold_.data(), safe_end);
            close_scan_str_.feed(safe_view);
            consume_payload(safe_view, sink);
            close_hold_.erase(0, safe_end);
        }
        return {};
    }

    if (close_on_complete_object_) {
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            const char ch = chunk[i];
            const bool was_in_str = close_scan_str_.is_in_string;
            close_scan_str_.feed(ch);
            if (!was_in_str) {
                if (ch == '{') {
                    has_open_brace_ = true;
                    ++brace_depth_;
                } else if (ch == '}' && has_open_brace_) {
                    --brace_depth_;
                    if (brace_depth_ == 0) {
                        consume_payload(chunk.substr(0, i + 1), sink);
                        std::string rem(chunk.substr(i + 1));
                        const bool hit_limit = flush(sink);
                        return ToolParseResult{
                            hit_limit ? ToolParseStatus::limit_reached : ToolParseStatus::closed,
                            hit_limit ? std::string{} : std::move(rem),
                        };
                    }
                }
            }
        }
        consume_payload(chunk, sink);
        return {};
    }

    consume_payload(chunk, sink);
    return {};
}

bool JsonToolParser::flush(const ToolSink& sink) {
    if (!close_hold_.empty()) {
        const std::string tail = std::move(close_hold_);
        close_hold_.clear();
        consume_payload(tail, sink);
    }
    if (is_prefix_matched_) {
        flush_pending_args(sink);
        const bool hit_limit = sink.finish_call();
        reset();
        return hit_limit;
    }
    const auto parsed = parse_json_tool_call(prefix_buf_, fallback_name_, false);
    if (!parsed) {
        const std::string_view raw = uni::py_strip(prefix_buf_);
        if (!raw.empty()) sink.emit_fallback_content(raw);
        reset();
        return false;
    }
    const int idx = sink.open_call(parsed->name);
    sink.append_args(idx, parsed->arguments);
    const bool hit_limit = sink.finish_call();
    reset();
    return hit_limit;
}

TagToolParser::TagToolParser(TagToolSpec tag_spec, std::string_view open_tag,
                             std::string_view close_tag, bool close_on_non_tag_after_invoke)
    : tag_spec_(tag_spec),
      open_tag_(open_tag),
      close_tag_(close_tag),
      close_on_non_tag_after_invoke_(close_on_non_tag_after_invoke) {}

void TagToolParser::reset() {
    phase_ = Phase::open;
    buf_.clear();
    param_key_.clear();
    scanned_bytes_ = 0;
    raw_json_str_.reset();
    is_raw_json_ = false;
    has_any_invoke_ = false;
    has_any_param_ = false;
    is_streaming_string_ = false;
    has_checked_leading_nl_ = false;
    param_is_string_.reset();
    active_call_index_.reset();
    active_fn_name_.clear();
    pending_remainder_.clear();
}

ToolParseResult TagToolParser::feed(std::string_view chunk, const ToolSink& sink) {
    buf_.append(chunk);
    while (true) {
        StepOutcome outcome = StepOutcome::need_more;
        switch (phase_) {
            case Phase::raw:
                outcome = step_raw(sink);
                break;
            case Phase::value:
                outcome = step_value(sink);
                break;
            case Phase::open:
                outcome = step_open(sink);
                break;
            case Phase::invoke:
                outcome = step_invoke(sink);
                break;
        }
        if (outcome == StepOutcome::continue_loop) continue;
        if (outcome == StepOutcome::need_more) return {};
        if (outcome == StepOutcome::limit_reached) {
            reset();
            return ToolParseResult{ToolParseStatus::limit_reached, {}};
        }
        std::string rem = std::move(pending_remainder_);
        reset();
        return ToolParseResult{ToolParseStatus::closed, std::move(rem)};
    }
}

TagToolParser::StepOutcome TagToolParser::step_raw(const ToolSink& sink) {
    if (close_tag_.empty()) return StepOutcome::need_more;
    if (is_raw_json_) {
        std::size_t pos = scanned_bytes_;
        while (pos < buf_.size()) {
            if (raw_json_str_.is_in_string) {
                raw_json_str_.feed(buf_[pos]);
                ++pos;
                continue;
            }
            if (buf_[pos] == close_tag_[0]) {
                const std::size_t avail = buf_.size() - pos;
                if (avail >= close_tag_.size()) {
                    if (std::string_view(buf_).compare(pos, close_tag_.size(), close_tag_) == 0) {
                        pending_remainder_ = buf_.substr(pos + close_tag_.size());
                        const bool hit_limit =
                            close_raw(std::string_view(buf_).substr(0, pos), sink);
                        return hit_limit ? StepOutcome::limit_reached : StepOutcome::closed;
                    }
                } else if (close_tag_.starts_with(std::string_view(buf_).substr(pos))) {
                    scanned_bytes_ = pos;
                    return StepOutcome::need_more;
                }
            }
            raw_json_str_.feed(buf_[pos]);
            ++pos;
        }
        scanned_bytes_ = pos;
        return StepOutcome::need_more;
    }
    const std::size_t end = buf_.find(close_tag_, scanned_bytes_);
    if (end == std::string::npos) {
        scanned_bytes_ = buf_.size() - std::min(buf_.size(), close_tag_.size());
        return StepOutcome::need_more;
    }
    pending_remainder_ = buf_.substr(end + close_tag_.size());
    const bool hit_limit = close_raw(std::string_view(buf_).substr(0, end), sink);
    return hit_limit ? StepOutcome::limit_reached : StepOutcome::closed;
}

TagToolParser::StepOutcome TagToolParser::step_value(const ToolSink& sink) {
    if (is_streaming_string_ && !has_checked_leading_nl_ && !buf_.empty()) {
        has_checked_leading_nl_ = true;
        if (buf_[0] == '\n') buf_.erase(0, 1);
    }
    std::size_t end = std::string::npos;
    std::string_view matched_tag;
    for (const std::string_view tag :
         {close_tag_, tag_spec_.param_close, tag_spec_.invoke_close, tag_spec_.param_open}) {
        if (tag.empty()) continue;
        const std::size_t at = buf_.find(tag, scanned_bytes_);
        if (at < end) {
            end = at;
            matched_tag = tag;
        }
    }
    if (end == std::string::npos) {
        const std::size_t max_tag = std::max(
            {close_tag_.size(), tag_spec_.param_close.size(), tag_spec_.invoke_close.size(),
             tag_spec_.param_open.size()});
        if (is_streaming_string_) {
            const std::size_t hold_back = max_tag + 1u;
            if (buf_.size() > hold_back) {
                const std::size_t safe_end =
                    trim_trailing_utf8_split(buf_, buf_.size() - hold_back);
                if (safe_end > 0) {
                    std::string escaped;
                    escaped.reserve(safe_end + 8u);
                    py::append_json_escaped(escaped, std::string_view(buf_.data(), safe_end));
                    sink.append_args(*active_call_index_, escaped);
                    buf_.erase(0, safe_end);
                }
            }
            scanned_bytes_ = 0;
        } else {
            scanned_bytes_ = buf_.size() - std::min(buf_.size(), max_tag);
        }
        return StepOutcome::need_more;
    }
    if (is_streaming_string_) {
        finish_streaming_string(std::string_view(buf_).substr(0, end), sink);
    } else {
        emit_param(unwrap_newlines(std::string_view(buf_).substr(0, end)), sink);
    }
    buf_.erase(0, end + (matched_tag == tag_spec_.param_close ? matched_tag.size() : 0));
    phase_ = Phase::invoke;
    scanned_bytes_ = 0;
    return StepOutcome::continue_loop;
}

TagToolParser::StepOutcome TagToolParser::step_open(const ToolSink& sink) {
    erase_leading_ws(buf_);
    if (buf_.empty()) return StepOutcome::need_more;
    if (!close_tag_.empty() && buf_.starts_with(close_tag_)) {
        pending_remainder_ = buf_.substr(close_tag_.size());
        return StepOutcome::closed;
    }
    if (!open_tag_.empty() && buf_.starts_with(open_tag_)) {
        buf_.erase(0, open_tag_.size());
        scanned_bytes_ = 0;
        return StepOutcome::continue_loop;
    }
    if (tag_spec_.active() && buf_.starts_with(tag_spec_.invoke_open)) {
        const std::size_t search_from = std::max(tag_spec_.invoke_open.size(), scanned_bytes_);
        const std::size_t close_pos = buf_.find(tag_spec_.invoke_name_close, search_from);
        if (close_pos == std::string::npos) {
            scanned_bytes_ =
                buf_.size() - std::min(buf_.size(), tag_spec_.invoke_name_close.size());
            return StepOutcome::need_more;
        }
        open_invoke(parse::trim_ascii(std::string_view(buf_).substr(
                        tag_spec_.invoke_open.size(), close_pos - tag_spec_.invoke_open.size())),
                    sink);
        buf_.erase(0, close_pos + tag_spec_.invoke_name_close.size());
        phase_ = Phase::invoke;
        scanned_bytes_ = 0;
        return StepOutcome::continue_loop;
    }
    if ((tag_spec_.active() && is_partial_prefix(buf_, tag_spec_.invoke_open)) ||
        is_partial_prefix(buf_, close_tag_) || is_partial_prefix(buf_, open_tag_)) {
        return StepOutcome::need_more;
    }
    if (!has_any_invoke_) {
        phase_ = Phase::raw;
        scanned_bytes_ = 0;
        raw_json_str_.reset();
        is_raw_json_ = !buf_.empty() && buf_[0] == '{';
        return StepOutcome::continue_loop;
    }
    if (close_on_non_tag_after_invoke_) {
        pending_remainder_ = std::move(buf_);
        buf_.clear();
        return StepOutcome::closed;
    }
    erase_to_next_tag(buf_);
    scanned_bytes_ = 0;
    return buf_.empty() ? StepOutcome::need_more : StepOutcome::continue_loop;
}

TagToolParser::StepOutcome TagToolParser::step_invoke(const ToolSink& sink) {
    erase_leading_ws(buf_);
    if (buf_.empty()) return StepOutcome::need_more;
    if (!close_tag_.empty() && buf_.starts_with(close_tag_)) {
        const bool hit_limit = close_invoke(sink);
        phase_ = Phase::open;
        if (hit_limit) return StepOutcome::limit_reached;
        pending_remainder_ = buf_.substr(close_tag_.size());
        return StepOutcome::closed;
    }
    if (tag_spec_.active() && buf_.starts_with(tag_spec_.param_open)) {
        const std::size_t search_from = std::max(tag_spec_.param_open.size(), scanned_bytes_);
        const std::size_t close_pos = buf_.find(tag_spec_.param_name_close, search_from);
        if (close_pos == std::string::npos) {
            scanned_bytes_ =
                buf_.size() - std::min(buf_.size(), tag_spec_.param_name_close.size());
            return StepOutcome::need_more;
        }
        std::string_view header = std::string_view(buf_).substr(
            tag_spec_.param_open.size(), close_pos - tag_spec_.param_open.size());
        param_is_string_.reset();
        if (!tag_spec_.param_string_true_attr.empty() &&
            header.ends_with(tag_spec_.param_string_true_attr)) {
            header.remove_suffix(tag_spec_.param_string_true_attr.size());
            param_is_string_ = true;
        } else if (!tag_spec_.param_string_false_attr.empty() &&
                   header.ends_with(tag_spec_.param_string_false_attr)) {
            header.remove_suffix(tag_spec_.param_string_false_attr.size());
            param_is_string_ = false;
        }
        param_key_ = std::string(parse::trim_ascii(header));
        buf_.erase(0, close_pos + tag_spec_.param_name_close.size());
        phase_ = Phase::value;
        scanned_bytes_ = 0;
        is_streaming_string_ = false;
        has_checked_leading_nl_ = false;
        if (active_call_index_.has_value() &&
            is_known_string_param(sink.tools(), active_fn_name_, param_key_, param_is_string_)) {
            begin_streaming_string(sink);
        }
        return StepOutcome::continue_loop;
    }
    if (tag_spec_.active() &&
        (buf_.starts_with(tag_spec_.invoke_close) || buf_.starts_with(tag_spec_.invoke_open))) {
        if (buf_.starts_with(tag_spec_.invoke_close)) buf_.erase(0, tag_spec_.invoke_close.size());
        const bool hit_limit = close_invoke(sink);
        phase_ = Phase::open;
        scanned_bytes_ = 0;
        return hit_limit ? StepOutcome::limit_reached : StepOutcome::continue_loop;
    }
    if ((tag_spec_.active() && (is_partial_prefix(buf_, tag_spec_.param_open) ||
                                is_partial_prefix(buf_, tag_spec_.invoke_close) ||
                                is_partial_prefix(buf_, tag_spec_.invoke_open))) ||
        is_partial_prefix(buf_, close_tag_)) {
        return StepOutcome::need_more;
    }
    erase_to_next_tag(buf_);
    scanned_bytes_ = 0;
    return buf_.empty() ? StepOutcome::need_more : StepOutcome::continue_loop;
}

bool TagToolParser::flush(const ToolSink& sink) {
    bool hit_limit = false;
    if (phase_ == Phase::value) {
        std::string_view value = buf_;
        if (!tag_spec_.param_close.empty()) {
            value.remove_suffix(partial_tag_suffix(value, tag_spec_.param_close));
        }
        if (is_streaming_string_) {
            if (!has_checked_leading_nl_ && value.starts_with('\n')) value.remove_prefix(1);
            finish_streaming_string(value, sink);
        } else {
            emit_param(unwrap_newlines(value), sink);
        }
        hit_limit = close_invoke(sink);
    } else if (phase_ == Phase::invoke) {
        hit_limit = close_invoke(sink);
    } else if (phase_ == Phase::raw) {
        hit_limit = close_raw(buf_, sink);
    } else if (phase_ == Phase::open) {
        const std::string_view leftover = uni::py_strip(buf_);
        if (!leftover.empty()) sink.emit_fallback_content(leftover);
    }
    reset();
    return hit_limit;
}

void TagToolParser::open_invoke(std::string_view name, const ToolSink& sink) {
    has_any_invoke_ = true;
    has_any_param_ = false;
    active_call_index_.reset();
    active_fn_name_.clear();
    if (name.empty()) return;
    active_fn_name_.assign(name);
    active_call_index_ = sink.open_call(active_fn_name_);
}

void TagToolParser::begin_streaming_string(const ToolSink& sink) {
    std::string prefix = has_any_param_ ? "," : "{";
    prefix += py::json_dumps(Json(param_key_));
    prefix += ":\"";
    sink.append_args(*active_call_index_, prefix);
    has_any_param_ = true;
    is_streaming_string_ = true;
    has_checked_leading_nl_ = false;
}

void TagToolParser::finish_streaming_string(std::string_view tail, const ToolSink& sink) {
    if (tail.ends_with('\n')) tail.remove_suffix(1);
    std::string out;
    out.reserve(tail.size() + 9u);
    py::append_json_escaped(out, tail);
    out.push_back('"');
    sink.append_args(*active_call_index_, out);
    is_streaming_string_ = false;
    has_checked_leading_nl_ = false;
    param_is_string_.reset();
}

void TagToolParser::emit_param(std::string_view value, const ToolSink& sink) {
    if (!active_call_index_.has_value()) return;
    std::string args = has_any_param_ ? "," : "{";
    args += py::json_dumps(Json(param_key_));
    args += ":";
    if (param_is_string_.has_value() && *param_is_string_) {
        args += py::json_dumps(Json(std::string(value)));
    } else {
        const bool force_non_string = param_is_string_.has_value() && !*param_is_string_;
        args += coerce_param(sink.tools(), active_fn_name_, param_key_, value, force_non_string);
    }
    sink.append_args(*active_call_index_, args);
    has_any_param_ = true;
    param_is_string_.reset();
}

bool TagToolParser::close_invoke(const ToolSink& sink) {
    bool hit_limit = false;
    if (active_call_index_.has_value()) {
        sink.append_args(*active_call_index_, has_any_param_ ? "}" : "{}");
        hit_limit = sink.finish_call();
    }
    active_call_index_.reset();
    active_fn_name_.clear();
    has_any_param_ = false;
    return hit_limit;
}

bool TagToolParser::close_raw(std::string_view body, const ToolSink& sink) {
    const std::string_view trimmed = uni::py_strip(body);
    if (trimmed.empty()) return false;
    const auto parsed = parse_json_tool_call(trimmed, {}, true);
    if (!parsed) {
        sink.emit_fallback_content(trimmed);
        return false;
    }
    const int idx = sink.open_call(parsed->name);
    sink.append_args(idx, parsed->arguments);
    return sink.finish_call();
}

void TokenToolParser::reset() {
    phase_ = Phase::name;
    call_id_.clear();
    fn_name_.clear();
    args_buf_.clear();
    brace_depth_ = 0;
    json_str_.reset();
    is_args_started_ = false;
    has_open_brace_ = false;
}

void TokenToolParser::feed_control(ToolControlToken token) {
    if (token == ToolControlToken::call_id_sep && phase_ == Phase::name) {
        fn_name_ = std::string(uni::py_strip(fn_name_));
        call_id_.clear();
        phase_ = Phase::call_id;
    } else if (token == ToolControlToken::args_sep &&
               (phase_ == Phase::name || phase_ == Phase::call_id)) {
        fn_name_ = std::string(uni::py_strip(fn_name_));
        call_id_ = std::string(uni::py_strip(call_id_));
        phase_ = Phase::args;
    }
}

bool TokenToolParser::commit_call(const ToolSink& sink, bool& hit_limit) {
    if (phase_ != Phase::args || fn_name_.empty()) return false;
    const std::string_view trimmed = uni::py_strip(args_buf_);
    const int idx = sink.open_call(fn_name_, call_id_);
    if (!trimmed.empty()) sink.append_args(idx, trimmed);
    hit_limit = sink.finish_call();
    reset();
    phase_ = Phase::between_calls;
    return true;
}

void TokenToolParser::emit_fallback(const ToolSink& sink) {
    std::string fallback;
    fallback.reserve(fn_name_.size() + args_buf_.size());
    fallback.append(fn_name_);
    fallback.append(args_buf_);
    reset();
    phase_ = Phase::between_calls;
    if (!fallback.empty()) sink.emit_fallback_content(fallback);
}

ToolParseResult TokenToolParser::feed(std::string_view chunk, const ToolSink& sink) {
    if (chunk.empty()) return {};
    if (phase_ == Phase::name) {
        fn_name_.append(chunk);
        return {};
    }
    if (phase_ == Phase::call_id) {
        call_id_.append(chunk);
        return {};
    }
    if (phase_ == Phase::between_calls) {
        const std::string_view rem = lstrip_unicode(chunk);
        if (rem.empty()) return {};
        reset();
        return ToolParseResult{ToolParseStatus::closed, std::string(rem)};
    }
    for (std::size_t i = 0; i < chunk.size(); ++i) {
        const char ch = chunk[i];
        args_buf_.push_back(ch);
        if (json_str_.is_in_string) {
            json_str_.feed(ch);
            continue;
        }
        if (!is_args_started_) {
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
            is_args_started_ = true;
            if (ch == '{') {
                has_open_brace_ = true;
                brace_depth_ = 1;
            } else if (ch == '"') {
                json_str_.feed(ch);
            }
            continue;
        }
        if (ch == '"') {
            json_str_.feed(ch);
        } else if (has_open_brace_ && ch == '{') {
            ++brace_depth_;
        } else if (has_open_brace_ && ch == '}') {
            --brace_depth_;
            if (brace_depth_ == 0) {
                const std::string_view rest = chunk.substr(i + 1);
                bool hit_limit = false;
                if (commit_call(sink, hit_limit)) {
                    if (hit_limit) return ToolParseResult{ToolParseStatus::limit_reached, {}};
                    const std::string_view rem = lstrip_unicode(rest);
                    if (rem.empty()) return {};
                    reset();
                    return ToolParseResult{ToolParseStatus::closed, std::string(rem)};
                }
                emit_fallback(sink);
                reset();
                return ToolParseResult{ToolParseStatus::closed, std::string(rest)};
            }
        }
    }
    return {};
}

bool TokenToolParser::flush(const ToolSink& sink) {
    bool hit_limit = false;
    if (phase_ != Phase::between_calls) {
        if (!commit_call(sink, hit_limit)) emit_fallback(sink);
    }
    reset();
    return hit_limit;
}

}  // namespace seppia::text::detail
