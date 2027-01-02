#include "text/chat_internal.h"

#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "core/log.h"
#include "core/os.h"
#include "core/json.h"
#include "core/parse.h"
#include "text/limits.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>

namespace seppia::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace detail {

struct RenderCache {
    struct Entry {
        uint64_t tenant_ns = 0;
        std::string text;
        std::vector<int32_t> ids;
        std::vector<TokenBoundary> boundaries;
        std::size_t approx_bytes() const noexcept {
            return text.size() + ids.size() * sizeof(int32_t) +
                   boundaries.size() * sizeof(TokenBoundary);
        }
    };
    static constexpr std::size_t k_entries = 4;
    static constexpr std::size_t k_max_bytes = limits::k_render_cache_max_bytes;
    std::mutex mu;
    std::deque<std::shared_ptr<const Entry>> entries;
    std::size_t total_bytes = 0;
};

struct AddedTokenIndex {
    std::array<bool, 256> first_byte{};
    std::array<std::vector<std::string_view>, 256> by_first{};
    std::size_t min_len = std::numeric_limits<std::size_t>::max();
    std::size_t max_len = 0;

    explicit AddedTokenIndex(const Tokenizer& tok) {
        for (const AddedToken& t : tok.added_tokens()) {
            if (t.content.empty()) continue;
            const auto b = static_cast<unsigned char>(t.content.front());
            first_byte[b] = true;
            by_first[b].push_back(t.content);
            min_len = std::min(min_len, t.content.size());
            max_len = std::max(max_len, t.content.size());
        }
    }

    bool contains_overlapping(std::string_view text, std::size_t span_begin,
                              std::size_t span_end) const noexcept {
        if (span_begin >= span_end || max_len == 0 || text.size() < min_len) return false;
        const std::size_t pad = max_len - 1u;
        const std::size_t lo = span_begin > pad ? span_begin - pad : 0u;
        const std::size_t hi = std::min(text.size(), span_end + pad);
        for (std::size_t i = lo; i < span_end; ++i) {
            const auto b = static_cast<unsigned char>(text[i]);
            if (!first_byte[b]) continue;
            const std::size_t rem = hi - i;
            for (const std::string_view tok : by_first[b]) {
                if (tok.size() <= rem && i + tok.size() > span_begin &&
                    text.compare(i, tok.size(), tok) == 0) {
                    return true;
                }
            }
        }
        return false;
    }
};

FormatData::FormatData(Tokenizer tok, JinjaTemplate tmpl, ChatDialect d)
    : tokenizer(std::move(tok)),
      chat_template(std::move(tmpl)),
      dialect(d),
      cache(std::make_unique<RenderCache>()),
      added_index(std::make_unique<AddedTokenIndex>(tokenizer)) {}

FormatData::~FormatData() noexcept = default;

}  // namespace detail

namespace {

constexpr std::string_view k_generation_tags[] = {"{%- generation -%}", "{%- endgeneration -%}",
                                                  "{% generation %}", "{% endgeneration %}"};
constexpr std::size_t k_prefix_block_bytes = 4096;

int32_t require_id(const Tokenizer& tok, std::string_view name) {
    const auto id = tok.token_id(name);
    if (!id) throw std::invalid_argument("tokenizer lacks " + std::string(name));
    return *id;
}

void resolve_optional_id(const Tokenizer& tok, std::string_view name, int32_t& out) noexcept {
    if (name.empty()) return;
    if (const auto id = tok.token_id(name)) out = *id;
}

constexpr int k_max_canonical_json_depth = 64;

Json canonicalize_json_value(const Json& value, int depth = 0) {
    if (depth >= k_max_canonical_json_depth) return value;
    if (value.is_object()) {
        std::vector<std::pair<std::string_view, const Json*>> entries;
        entries.reserve(value.size());
        for (const auto& [k, v] : value.items()) entries.emplace_back(k, &v);
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
        Json out = Json::object();
        for (const auto& [k, vp] : entries) {
            out[std::string(k)] = canonicalize_json_value(*vp, depth + 1);
        }
        return out;
    }
    if (value.is_array()) {
        Json out = Json::array();
        for (const Json& elem : value) out.push_back(canonicalize_json_value(elem, depth + 1));
        return out;
    }
    return value;
}

Json normalize_tool_call(const Json& tc) {
    const Json* function = detail::get_field(tc, "function");
    if (!tc.is_object() || function == nullptr || !function->is_object()) {
        throw ChatError("tool_calls entries must be objects with a 'function' object");
    }
    const Json* name = detail::get_field(*function, "name");
    if (name == nullptr || !name->is_string()) {
        throw ChatError("tool call function name must be a string");
    }
    const Json* arguments = detail::get_field(*function, "arguments");
    Json args;
    if (detail::is_none(arguments)) {
        args = Json::object();
    } else if (arguments->is_string()) {
        const std::string& raw = arguments->get_ref<const std::string&>();
        if (parse::trim_ascii(raw).empty()) {
            args = Json::object();
        } else {
            try {
                Json parsed = py::json_loads(raw);
                if (parsed.is_object()) {
                    args = canonicalize_json_value(parsed);
                } else if (parsed.is_null()) {
                    args = Json::object();
                } else {
                    args = Json(raw);
                }
            } catch (const py::JsonDecodeError&) {
                args = raw;
            }
        }
    } else if (arguments->is_object()) {
        args = canonicalize_json_value(*arguments);
    } else {
        args = py::json_dumps(canonicalize_json_value(*arguments));
    }

    Json fn = Json::object();
    bool wrote_args = false;
    for (const auto& [k, v] : function->items()) {
        if (k == "arguments") {
            fn[k] = std::move(args);
            wrote_args = true;
        } else {
            fn[k] = v;
        }
    }
    if (!wrote_args) fn["arguments"] = std::move(args);

    Json out = Json::object();
    for (const auto& [k, v] : tc.items()) {
        if (k == "function") {
            out[k] = std::move(fn);
        } else {
            out[k] = v;
        }
    }
    return out;
}

void validate_content(const Json* content, std::string_view role) {
    if (detail::is_none(content)) return;
    if (content->is_array()) {
        for (const Json& part : *content) {
            if (part.is_object()) {
                const Json* type = detail::get_field(part, "type");
                if (!detail::is_none(type)) {
                    const bool is_image_part =
                        *type == "image_url" || *type == "input_image" || *type == "image";
                    const bool is_thinking_part = role == "assistant" && *type == "thinking";
                    const bool is_refusal_part = role == "assistant" && *type == "refusal";
                    const bool is_output_text_part = role == "assistant" && *type == "output_text";
                    if (is_image_part && role != "user" && role != "tool") {
                        throw ChatError("image content parts are only supported in user and tool "
                                        "messages (got role '" +
                                        std::string(role) + "')");
                    }
                    if (!(*type == "text" || *type == "input_text" || is_image_part ||
                          is_thinking_part || is_refusal_part || is_output_text_part)) {
                        throw ChatError("unsupported content part type " + py::repr(*type) +
                                        " (text and images only)");
                    }
                    if (is_thinking_part) {
                        const Json* thinking = detail::get_field(part, "thinking");
                        if (thinking == nullptr || !thinking->is_string()) {
                            throw ChatError(
                                "thinking content part must have a string 'thinking' field");
                        }
                    } else if (is_refusal_part) {
                        const Json* refusal = detail::get_field(part, "refusal");
                        if (refusal == nullptr || !refusal->is_string()) {
                            throw ChatError(
                                "refusal content part must have a string 'refusal' field");
                        }
                    } else if (is_output_text_part) {
                        const Json* text = detail::get_field(part, "text");
                        if (text == nullptr || !text->is_string()) {
                            throw ChatError(
                                "output_text content part must have a string 'text' field");
                        }
                    } else if (*type == "text" || *type == "input_text") {
                        const Json* text = detail::get_field(part, "text");
                        if (text != nullptr && !text->is_null() && !text->is_string()) {
                            throw ChatError(
                                "text content part must have a string 'text' field");
                        }
                    }
                }
            } else if (!part.is_string()) {
                throw ChatError("content parts must be strings or objects");
            }
        }
    } else if (!content->is_string()) {
        throw ChatError("message content must be a string, a list of parts, or null");
    }
}

struct NormalizedAssistantContent {
    bool modified = false;
    Json content;
    std::string extracted_thinking;
};

NormalizedAssistantContent normalize_assistant_content(const Json& content) {
    NormalizedAssistantContent res;
    if (!content.is_array()) return res;
    bool all_text = true;
    std::string flat_text;
    Json kept = Json::array();
    for (const Json& part : content) {
        if (part.is_string()) {
            flat_text += part.get_ref<const std::string&>();
            kept.push_back(part);
            continue;
        }
        const Json* type = detail::get_field(part, "type");
        if (type != nullptr && type->is_string()) {
            const std::string& t = type->get_ref<const std::string&>();
            if (t == "thinking") {
                const Json* closed = detail::get_field(part, "closed");
                if (closed != nullptr && closed->is_boolean() && !closed->get<bool>()) {
                    all_text = false;
                    kept.push_back(part);
                } else {
                    res.extracted_thinking +=
                        detail::get_field(part, "thinking")->get_ref<const std::string&>();
                    res.modified = true;
                }
                continue;
            }
            if (t == "refusal") {
                const std::string& r =
                    detail::get_field(part, "refusal")->get_ref<const std::string&>();
                flat_text += r;
                kept.push_back(Json{{"type", "text"}, {"text", r}});
                res.modified = true;
                continue;
            }
            if (t == "output_text") {
                const std::string& tx =
                    detail::get_field(part, "text")->get_ref<const std::string&>();
                flat_text += tx;
                kept.push_back(Json{{"type", "text"}, {"text", tx}});
                res.modified = true;
                continue;
            }
            if (t == "text" || t == "input_text") {
                const Json* tx = detail::get_field(part, "text");
                if (tx != nullptr && tx->is_string()) {
                    flat_text += tx->get_ref<const std::string&>();
                    kept.push_back(Json{{"type", "text"}, {"text", *tx}});
                    if (t == "input_text") res.modified = true;
                    continue;
                }
            }
        }
        all_text = false;
        kept.push_back(part);
    }
    if (res.modified || all_text) {
        res.modified = true;
        res.content = all_text ? Json(std::move(flat_text)) : std::move(kept);
    }
    return res;
}

Json normalize_tools(const Json& tools) {
    Json out = Json::array();
    for (const Json& tool : tools) {
        if (!tool.is_object()) {
            throw ChatError(
                "chat template error: Tools should either be a JSON schema, or a callable "
                "function with type hints and a docstring suitable for auto-conversion to a "
                "schema.");
        }
        const Json* fn = detail::get_field(tool, "function");
        if (fn != nullptr && fn->is_object()) {
            out.push_back(tool);
            continue;
        }
        const Json* type = detail::get_field(tool, "type");
        const bool is_function_or_untyped =
            type == nullptr || type->is_null() ||
            (type->is_string() && type->get_ref<const std::string&>() == "function");
        const Json* name = detail::get_field(tool, "name");
        if (is_function_or_untyped && name != nullptr && name->is_string()) {
            Json fn_obj = Json::object();
            for (const auto& [k, v] : tool.items()) {
                if (k == "type") continue;
                fn_obj[k] = v;
            }
            out.push_back(Json{{"type", "function"}, {"function", std::move(fn_obj)}});
            continue;
        }
        out.push_back(tool);
    }
    return out;
}

std::string flatten_reasoning_field(const Json& field) {
    if (field.is_string()) return field.get<std::string>();
    if (field.is_array()) {
        std::string out;
        for (const Json& item : field) {
            if (item.is_string()) {
                out += item.get_ref<const std::string&>();
                continue;
            }
            if (!item.is_object()) continue;
            if (const Json* text = detail::get_field(item, "text");
                text != nullptr && text->is_string()) {
                out += text->get_ref<const std::string&>();
            } else if (const Json* thinking = detail::get_field(item, "thinking");
                       thinking != nullptr && thinking->is_string()) {
                out += thinking->get_ref<const std::string&>();
            } else if (const Json* summary = detail::get_field(item, "summary");
                       summary != nullptr && summary->is_string()) {
                out += summary->get_ref<const std::string&>();
            }
        }
        return out;
    }
    if (field.is_object()) {
        if (const Json* text = detail::get_field(field, "text");
            text != nullptr && text->is_string()) {
            return text->get<std::string>();
        }
        if (const Json* summary = detail::get_field(field, "summary");
            summary != nullptr && summary->is_string()) {
            return summary->get<std::string>();
        }
    }
    return {};
}

Json normalize_messages(const Json& messages) {
    if (!messages.is_array() || messages.empty()) {
        throw ChatError("'messages' must be a non-empty list");
    }
    std::unordered_map<std::string, std::string> call_id_to_name;
    Json out = Json::array();
    for (const Json& message : messages) {
        const Json* role_field = detail::get_field(message, "role");
        if (!message.is_object() || role_field == nullptr || !role_field->is_string()) {
            throw ChatError("each message must be an object with a string 'role'");
        }
        const std::string& raw_role = role_field->get_ref<const std::string&>();
        const std::string_view role =
            raw_role == "developer" ? std::string_view("system") : std::string_view(raw_role);
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw ChatError("unsupported message role " + py::str_repr(role));
        }
        validate_content(detail::get_field(message, "content"), role);

        const bool is_assistant = role == "assistant";
        const Json* raw_content = detail::get_field(message, "content");
        NormalizedAssistantContent norm_assistant;
        if (is_assistant && raw_content != nullptr && raw_content->is_array()) {
            norm_assistant = normalize_assistant_content(*raw_content);
        }

        const Json* rc = detail::get_field(message, "reasoning_content");
        const Json* reasoning = detail::get_field(message, "reasoning");
        const Json* reasoning_details = detail::get_field(message, "reasoning_details");
        const Json* thinking = detail::get_field(message, "thinking");
        Json promoted_reasoning_json;
        const bool has_rc = rc != nullptr && py::truthy(*rc);
        if (is_assistant && !has_rc) {
            if (reasoning != nullptr && !reasoning->is_null()) {
                if (reasoning->is_string()) {
                    promoted_reasoning_json = *reasoning;
                } else {
                    std::string flat = flatten_reasoning_field(*reasoning);
                    if (!flat.empty()) promoted_reasoning_json = Json(std::move(flat));
                }
            }
            if (promoted_reasoning_json.is_null() && reasoning_details != nullptr &&
                !reasoning_details->is_null()) {
                std::string flat = flatten_reasoning_field(*reasoning_details);
                if (!flat.empty()) promoted_reasoning_json = Json(std::move(flat));
            }
        }
        const bool promote_reasoning = !promoted_reasoning_json.is_null();

        const Json* effective_rc =
            promote_reasoning ? &promoted_reasoning_json
                              : (rc != nullptr && !rc->is_null() ? rc : nullptr);
        Json extracted_thinking_json;
        const Json* alias_reasoning = nullptr;
        const bool has_extracted_thinking = !norm_assistant.extracted_thinking.empty();
        if (effective_rc != nullptr && (!has_extracted_thinking || py::truthy(*effective_rc))) {
            alias_reasoning = effective_rc;
        } else if (thinking != nullptr && !thinking->is_null() &&
                   (!has_extracted_thinking || py::truthy(*thinking))) {
            alias_reasoning = thinking;
        } else if (!is_assistant && reasoning != nullptr && !reasoning->is_null()) {
            alias_reasoning = reasoning;
        } else if (has_extracted_thinking) {
            extracted_thinking_json = Json(norm_assistant.extracted_thinking);
            alias_reasoning = &extracted_thinking_json;
        }
        const bool prepend_thinking =
            alias_reasoning != nullptr && (thinking == nullptr || thinking->is_null());

        const Json* calls = is_assistant ? detail::get_field(message, "tool_calls") : nullptr;
        Json normalized_calls;
        const bool keep_calls = calls != nullptr && py::truthy(*calls);
        if (keep_calls) {
            if (!calls->is_array()) throw ChatError("'tool_calls' must be a list");
            normalized_calls = Json::array();
            for (const Json& tc : *calls) {
                Json norm = normalize_tool_call(tc);
                const Json* call_id = detail::get_field(norm, "id");
                const Json* func = detail::get_field(norm, "function");
                const Json* fn_name = func != nullptr ? detail::get_field(*func, "name") : nullptr;
                if (call_id != nullptr && call_id->is_string() &&
                    !call_id->get_ref<const std::string&>().empty() && fn_name != nullptr &&
                    fn_name->is_string() && !fn_name->get_ref<const std::string&>().empty()) {
                    call_id_to_name[call_id->get_ref<const std::string&>()] =
                        fn_name->get_ref<const std::string&>();
                }
                normalized_calls.push_back(std::move(norm));
            }
        }

        Json m = Json::object();
        if (prepend_thinking) m["thinking"] = *alias_reasoning;
        bool wrote_rc = false;
        bool has_tool_name = false;
        for (const auto& [k, v] : message.items()) {
            if (k == "role") {
                m[k] = std::string(role);
            } else if (k == "content") {
                if (norm_assistant.modified) {
                    m[k] = std::move(norm_assistant.content);
                } else if (!v.is_null()) {
                    m[k] = v;
                }
            } else if (is_assistant && k == "reasoning") {
                continue;
            } else if (is_assistant && k == "tool_calls") {
                if (keep_calls) m[k] = std::move(normalized_calls);
            } else if (k == "reasoning_content") {
                if (alias_reasoning != nullptr) {
                    m[k] = *alias_reasoning;
                    wrote_rc = true;
                }
            } else {
                if (v.is_null()) continue;
                if (role == "tool" && k == "name" && v.is_string() &&
                    !v.get_ref<const std::string&>().empty()) {
                    has_tool_name = true;
                }
                m[k] = v;
            }
        }
        if (role == "tool" && !has_tool_name) {
            const Json* call_id = detail::get_field(message, "tool_call_id");
            std::string resolved = "unknown";
            if (call_id != nullptr && call_id->is_string()) {
                if (const auto it = call_id_to_name.find(call_id->get_ref<const std::string&>());
                    it != call_id_to_name.end()) {
                    resolved = it->second;
                }
            }
            m["name"] = std::move(resolved);
        }
        if (!wrote_rc && alias_reasoning != nullptr) {
            m["reasoning_content"] = *alias_reasoning;
        }
        out.push_back(std::move(m));
    }
    return out;
}

std::size_t common_prefix(std::string_view a, std::string_view b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i + k_prefix_block_bytes <= n &&
           std::memcmp(a.data() + i, b.data() + i, k_prefix_block_bytes) == 0) {
        i += k_prefix_block_bytes;
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::string strip_generation(std::string source) {
    for (const std::string_view tag : k_generation_tags) {
        for (std::size_t at = source.find(tag); at != std::string::npos;
             at = source.find(tag, at)) {
            source.erase(at, tag.size());
        }
    }
    return source;
}

Json content_parts(const Json& content) {
    if (!content.is_array()) return content;
    Json parts = Json::array();
    for (const Json& part : content) {
        if (part.is_string()) {
            parts.push_back(Json{{"type", "text"}, {"text", part}});
            continue;
        }
        const Json* type = detail::get_field(part, "type");
        if (!part.is_object() ||
            (type != nullptr && type->is_string() && *type != "input_text" &&
             *type != "input_image")) {
            parts.push_back(part);
            continue;
        }
        Json p = part;
        const bool image =
            type != nullptr ? *type == "input_image"
                            : part.contains("image_url") || part.contains("image");
        p["type"] = image ? "image" : "text";
        parts.push_back(std::move(p));
    }
    return parts;
}

bool is_role_alternation_error(std::string_view msg) {
    std::string lower;
    lower.reserve(msg.size());
    for (unsigned char c : msg) {
        lower.push_back(
            (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c));
    }
    const auto has = [&](std::string_view needle) noexcept {
        return lower.find(needle) != std::string::npos;
    };
    if (has("alternate") || has("system message") || has("system role") ||
        has("user and assistant") || has("user/assistant")) {
        return true;
    }
    return (has("role") || has("user")) &&
           (has("must be") || has("must start") || has("first message") || has("last message") ||
            has("not supported"));
}

bool has_nonempty_content(const Json* content) noexcept {
    if (content == nullptr || content->is_null()) return false;
    if (content->is_string()) return !content->get_ref<const std::string&>().empty();
    if (content->is_array()) return !content->empty();
    return true;
}

void merge_message_content(Json& dst, const Json& src, bool parts_mode) {
    if (!has_nonempty_content(&src)) return;
    if (!has_nonempty_content(&dst)) {
        dst = src;
        return;
    }
    if (dst.is_string() && src.is_string()) {
        dst = dst.get_ref<const std::string&>() + "\n\n" + src.get_ref<const std::string&>();
        return;
    }
    auto to_parts = [](const Json& v) -> Json {
        if (v.is_array()) return v;
        if (v.is_string()) return Json::array({Json{{"type", "text"}, {"text", v}}});
        return Json::array({v});
    };
    Json merged = to_parts(dst);
    Json extra = to_parts(src);
    bool joined_text = false;
    if (!merged.empty() && !extra.empty() && merged.back().is_object() &&
        extra.front().is_object()) {
        const Json* lt = detail::get_field(merged.back(), "type");
        const Json* ltxt = detail::get_field(merged.back(), "text");
        const Json* ft = detail::get_field(extra.front(), "type");
        const Json* ftxt = detail::get_field(extra.front(), "text");
        if (lt != nullptr && lt->is_string() && *lt == "text" && ltxt != nullptr &&
            ltxt->is_string() && ft != nullptr && ft->is_string() && *ft == "text" &&
            ftxt != nullptr && ftxt->is_string()) {
            merged.back()["text"] =
                ltxt->get_ref<const std::string&>() + "\n\n" + ftxt->get_ref<const std::string&>();
            joined_text = true;
        }
    }
    for (std::size_t i = joined_text ? 1u : 0u; i < extra.size(); ++i) {
        merged.push_back(std::move(extra[i]));
    }
    dst = parts_mode ? content_parts(merged) : std::move(merged);
}

void merge_assistant_fields(Json& dst, const Json& src, bool parts_mode) {
    if (const Json* c = detail::get_field(src, "content")) {
        merge_message_content(dst["content"], *c, parts_mode);
    }
    auto merge_text_field = [&](const char* key) {
        const Json* s = detail::get_field(src, key);
        if (s == nullptr || !s->is_string() || s->get_ref<const std::string&>().empty()) return;
        const Json* d = detail::get_field(dst, key);
        if (d == nullptr || !d->is_string() || d->get_ref<const std::string&>().empty()) {
            dst[key] = *s;
        } else {
            dst[key] = d->get_ref<const std::string&>() + "\n\n" + s->get_ref<const std::string&>();
        }
    };
    merge_text_field("reasoning_content");
    merge_text_field("thinking");
    if (const Json* calls = detail::get_field(src, "tool_calls");
        calls != nullptr && calls->is_array() && !calls->empty()) {
        Json& dst_calls = dst["tool_calls"];
        if (!dst_calls.is_array()) dst_calls = Json::array();
        for (const Json& tc : *calls) dst_calls.push_back(tc);
    }
    if (const Json* pfx = detail::get_field(src, "prefix"); pfx != nullptr) {
        dst["prefix"] = *pfx;
    }
}

Json coalesce_alternating_messages(const Json& messages, bool fold_leading_system,
                                   bool parts_mode) {
    if (!messages.is_array() || messages.empty()) return messages;

    Json system_msg;
    bool has_system = false;
    Json conv = Json::array();

    auto role_of = [](const Json& m) noexcept -> std::string_view {
        const Json* r = detail::get_field(m, "role");
        return (r != nullptr && r->is_string()) ? std::string_view(r->get_ref<const std::string&>())
                                                : std::string_view{};
    };
    auto has_tool_calls = [](const Json& m) noexcept -> bool {
        const Json* tc = detail::get_field(m, "tool_calls");
        return tc != nullptr && tc->is_array() && !tc->empty();
    };

    for (const Json& raw : messages) {
        const std::string_view role = role_of(raw);
        if (role == "system" && conv.empty()) {
            if (!has_system) {
                system_msg = raw;
                has_system = true;
            } else if (const Json* c = detail::get_field(raw, "content")) {
                merge_message_content(system_msg["content"], *c, parts_mode);
            }
            continue;
        }
        Json m = raw;
        std::string_view eff_role = role;
        if (eff_role == "system") {
            m["role"] = "user";
            eff_role = "user";
        }
        if (eff_role == "user" && !conv.empty() && role_of(conv.back()) == "user") {
            if (const Json* c = detail::get_field(m, "content")) {
                merge_message_content(conv.back()["content"], *c, parts_mode);
            }
            continue;
        }
        if (eff_role == "assistant" && !conv.empty() && role_of(conv.back()) == "assistant" &&
            !has_tool_calls(conv.back())) {
            merge_assistant_fields(conv.back(), m, parts_mode);
            continue;
        }
        conv.push_back(std::move(m));
    }

    auto make_empty_msg = [](const char* role) -> Json {
        return Json{{"role", role}, {"content", ""}};
    };

    if (fold_leading_system && has_system) {
        if (!conv.empty() && role_of(conv.front()) == "user") {
            Json combined = system_msg.contains("content") ? system_msg["content"] : Json("");
            if (const Json* c = detail::get_field(conv.front(), "content")) {
                merge_message_content(combined, *c, parts_mode);
            }
            conv.front()["content"] = std::move(combined);
        } else {
            system_msg["role"] = "user";
            Json next = Json::array();
            next.push_back(std::move(system_msg));
            for (Json& item : conv) next.push_back(std::move(item));
            conv = std::move(next);
        }
        has_system = false;
    }

    Json out = Json::array();
    if (has_system) out.push_back(std::move(system_msg));

    if (conv.empty()) {
        out.push_back(make_empty_msg("user"));
        return out;
    }

    std::size_t expected_idx = 0;
    for (Json& m : conv) {
        const std::string_view role = role_of(m);
        if (role == "tool") {
            if (expected_idx == 0) {
                out.push_back(make_empty_msg("user"));
                ++expected_idx;
            }
            out.push_back(std::move(m));
            continue;
        }
        if (role == "assistant" && has_tool_calls(m)) {
            if ((expected_idx & 1u) == 0u) {
                out.push_back(make_empty_msg("user"));
                ++expected_idx;
            }
            out.push_back(std::move(m));
            continue;
        }
        const bool want_user = (expected_idx & 1u) == 0u;
        if (role == "user" && !want_user) {
            out.push_back(make_empty_msg("assistant"));
            ++expected_idx;
        } else if (role == "assistant" && want_user) {
            out.push_back(make_empty_msg("user"));
            ++expected_idx;
        }
        out.push_back(std::move(m));
        ++expected_idx;
    }
    return out;
}

std::string_view quantized_effort(const Json& effort, bool thinking) {
    if (!thinking) return "off";
    if (effort.is_number()) {
        const double v = effort.get<double>();
        return v <= 0.0 ? "off" : v < 0.4 ? "low" : v < 0.8 ? "high" : "xhigh";
    }
    if (!effort.is_string()) return "high";
    const std::string& level = effort.get_ref<const std::string&>();
    if (level == "none") return "off";
    if (level == "minimal" || level == "low") return "low";
    if (level == "xhigh" || level == "max") return "xhigh";
    return "high";
}

std::string_view three_tier_lhm_effort(const Json& effort, bool thinking) {
    if (!thinking) return "low";
    if (effort.is_number()) {
        const double v = effort.get<double>();
        return v < 0.4 ? "low" : v < 0.8 ? "high" : "max";
    }
    if (!effort.is_string()) return "high";
    const std::string& level = effort.get_ref<const std::string&>();
    if (level == "none" || level == "minimal" || level == "low") return "low";
    if (level == "xhigh" || level == "max") return "max";
    return "high";
}

std::string_view four_tier_lmhx_effort(const Json& effort, bool thinking) {
    if (!thinking) return "low";
    if (effort.is_number()) {
        const double v = effort.get<double>();
        return v < 0.25 ? "low" : v < 0.5 ? "medium" : v < 0.8 ? "high" : "xhigh";
    }
    if (!effort.is_string()) return "xhigh";
    const std::string& level = effort.get_ref<const std::string&>();
    if (level == "none" || level == "minimal" || level == "low") return "low";
    if (level == "medium") return "medium";
    if (level == "high") return "high";
    return "xhigh";
}

void append_structural(RenderedParts& out, std::string_view suffix) {
    if (suffix.empty()) return;
    out.text.append(suffix);
    if (!out.parts.empty() && !out.parts.back().is_literal) {
        out.parts.back().text.append(suffix);
    } else {
        out.parts.push_back(RenderedPart{std::string(suffix), false});
    }
}

bool needs_part_isolation(const RenderedParts& rendered, const detail::AddedTokenIndex& idx) {
    std::size_t off = 0;
    for (const RenderedPart& part : rendered.parts) {
        const std::size_t next = off + part.text.size();
        if (part.is_literal && idx.contains_overlapping(rendered.text, off, next)) return true;
        off = next;
    }
    return false;
}

std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text,
                                   uint64_t tenant_ns, bool cache_prompt) {
    detail::RenderCache& cache = *fmt.cache;
    if (log::is_zdr() || !cache_prompt) {
        if (log::is_zdr()) {
            std::lock_guard lock(cache.mu);
            cache.entries.clear();
            cache.total_bytes = 0;
        }
        std::vector<int32_t> ids;
        ids.reserve(text.size() / 3u + 1u);
        fmt.tokenizer.encode_special(text, ids, nullptr, 0);
        return ids;
    }

    std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
    {
        std::lock_guard lock(cache.mu);
        entries = cache.entries;
    }
    std::shared_ptr<const detail::RenderCache::Entry> base;
    std::size_t common = 0;
    for (const auto& e : entries) {
        if (e->tenant_ns != tenant_ns) continue;
        const std::size_t p = common_prefix(e->text, text);
        if (p > common || !base) {
            base = e;
            common = p;
        }
    }

    auto entry = std::make_shared<detail::RenderCache::Entry>();
    entry->tenant_ns = tenant_ns;
    entry->text = text;
    if (base && common == text.size() && base->text.size() == text.size()) {
        entry->ids = base->ids;
        entry->boundaries = base->boundaries;
    } else {
        std::size_t byte = 0;
        std::size_t tokens = 0;
        std::size_t kept = 0;
        if (base) {
            const std::size_t reach = fmt.tokenizer.max_added_token_bytes();
            for (const TokenBoundary& b : base->boundaries) {
                if (b.byte + reach > common + 1) break;
                byte = b.byte;
                tokens = b.tokens;
                ++kept;
            }
        }
        entry->ids.reserve(tokens + (text.size() - byte) / 3 + 1);
        if (base) {
            entry->ids.assign(base->ids.begin(),
                              base->ids.begin() + static_cast<std::ptrdiff_t>(tokens));
            entry->boundaries.assign(
                base->boundaries.begin(),
                base->boundaries.begin() + static_cast<std::ptrdiff_t>(kept));
        }
        fmt.tokenizer.encode_special(std::string_view(text).substr(byte), entry->ids,
                                     &entry->boundaries, byte);
    }
    std::vector<int32_t> ids = entry->ids;
    const std::size_t entry_bytes = entry->approx_bytes();
    if (entry_bytes <= detail::RenderCache::k_max_bytes) {
        std::lock_guard lock(cache.mu);
        if (!log::is_zdr()) {
            if (base && common >= base->text.size() - base->text.size() / 10) {
                const auto it = std::find(cache.entries.begin(), cache.entries.end(), base);
                if (it != cache.entries.end()) {
                    const std::size_t b = (*it)->approx_bytes();
                    cache.total_bytes = cache.total_bytes >= b ? (cache.total_bytes - b) : 0;
                    cache.entries.erase(it);
                }
            }
            cache.entries.push_front(std::move(entry));
            cache.total_bytes += entry_bytes;
            while (cache.entries.size() > detail::RenderCache::k_entries ||
                   (cache.total_bytes > detail::RenderCache::k_max_bytes &&
                    cache.entries.size() > 1)) {
                const std::size_t back_bytes = cache.entries.back()->approx_bytes();
                cache.total_bytes =
                    cache.total_bytes >= back_bytes ? (cache.total_bytes - back_bytes) : 0;
                cache.entries.pop_back();
            }
        }
    }
    return ids;
}

template <class DialectArg>
ChatFormat load_from_gguf(const weights::gguf::File& file, DialectArg&& dialect_arg) {
    Tokenizer tok = Tokenizer::from_gguf(file);
    const auto tmpl = file.kv_string("tokenizer.chat_template");
    const std::string tmpl_str = tmpl ? std::string(*tmpl) : std::string();
    if constexpr (std::is_same_v<std::decay_t<DialectArg>, ChatDialect>) {
        if (tmpl_str.empty() && dialect_arg.fallback_template.empty()) {
            throw std::invalid_argument("gguf: missing tokenizer.chat_template");
        }
        return ChatFormat::from_parts(std::move(tok), tmpl_str, dialect_arg);
    } else {
        const ChatDialect* matched = ChatFormat::match_dialect(tok, dialect_arg);
        if (matched == nullptr) {
            throw std::invalid_argument("tokenizer does not match any registered chat dialect");
        }
        if (tmpl_str.empty() && matched->fallback_template.empty()) {
            throw std::invalid_argument("gguf: missing tokenizer.chat_template");
        }
        return ChatFormat::from_parts(std::move(tok), tmpl_str, *matched);
    }
}

std::string read_sidecar_chat_template(const std::filesystem::path& resolved) {
    if (auto jinja = weights::checkpoint::read_optional_meta_text(resolved, "chat_template.jinja");
        jinja.has_value() && !jinja->empty()) {
        return std::move(*jinja);
    }
    if (const auto tok_cfg =
            weights::checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json")) {
        const auto j = parse::json_checked<nlohmann::json>(*tok_cfg);
        if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string()) {
            return j["chat_template"].get<std::string>();
        }
    }
    return {};
}

std::string read_chat_template_override_file(std::string_view path_utf8) {
    constexpr std::uintmax_t k_max_override_template_bytes = std::uintmax_t{1} << 20;
    const std::filesystem::path path = os::path_from_utf8(path_utf8);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        throw std::invalid_argument("chat template override not found: '" + std::string(path_utf8) +
                                    "'");
    }
    const std::uintmax_t sz = std::filesystem::file_size(path, ec);
    if (ec || sz > k_max_override_template_bytes) {
        throw std::invalid_argument("chat template override exceeds 1 MiB limit: '" +
                                    std::string(path_utf8) + "'");
    }
    const std::string raw = os::read_text(path);
    if (raw.empty()) {
        throw std::invalid_argument("chat template override file is empty: '" +
                                    std::string(path_utf8) + "'");
    }
    if (raw.size() > k_max_override_template_bytes) {
        throw std::invalid_argument("chat template override exceeds 1 MiB limit: '" +
                                    std::string(path_utf8) + "'");
    }
    return raw;
}

template <class DialectArg>
ChatFormat load_from_path(const std::filesystem::path& model_path, DialectArg&& dialect_arg,
                          std::string_view template_override) {
    const std::filesystem::path resolved = weights::checkpoint::resolve_model_path(model_path);
    const std::string_view trimmed = parse::trim_ascii(template_override);
    if (!trimmed.empty()) {
        Tokenizer tok = Tokenizer::load(resolved);
        if (parse::ascii_lower(trimmed) == "builtin") {
            const ChatDialect* matched = nullptr;
            if constexpr (std::is_same_v<std::decay_t<DialectArg>, ChatDialect>) {
                matched = &dialect_arg;
            } else {
                matched = ChatFormat::match_dialect(tok, dialect_arg);
                if (matched == nullptr) {
                    throw std::invalid_argument("tokenizer does not match any registered chat dialect");
                }
            }
            if (matched->fallback_template.empty()) {
                throw std::invalid_argument(
                    "chat template override 'builtin' unavailable: matched dialect has no built-in template");
            }
            return ChatFormat::from_parts(std::move(tok), std::string(matched->fallback_template),
                                          *matched, true);
        }
        const std::string tmpl = read_chat_template_override_file(trimmed);
        return ChatFormat::from_parts(std::move(tok), tmpl, std::forward<DialectArg>(dialect_arg),
                                      true);
    }
    if (auto pg = weights::checkpoint::open_gguf_meta(resolved)) {
        const auto gguf_tmpl = pg->gguf->kv_string("tokenizer.chat_template");
        if (gguf_tmpl.has_value() && !gguf_tmpl->empty()) {
            return ChatFormat::from_gguf(**pg, std::forward<DialectArg>(dialect_arg));
        }
        if (const std::string sidecar_tmpl = read_sidecar_chat_template(resolved);
            !sidecar_tmpl.empty()) {
            return ChatFormat::from_parts(Tokenizer::load(resolved), sidecar_tmpl,
                                          std::forward<DialectArg>(dialect_arg));
        }
        return ChatFormat::from_gguf(**pg, std::forward<DialectArg>(dialect_arg));
    }
    const std::string tmpl = read_sidecar_chat_template(resolved);
    return ChatFormat::from_parts(Tokenizer::load(resolved), tmpl,
                                  std::forward<DialectArg>(dialect_arg));
}

}  // namespace

Json normalize_effort(const Json& effort) {
    if (effort.is_null()) return effort;
    if (effort.is_boolean()) {
        throw ChatError("invalid reasoning_effort: " + py::repr(effort), "reasoning_effort");
    }
    Json value = effort;
    if (effort.is_string()) {
        const std::string key = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
        if (key == "off") return Json("none");
        for (const std::string_view level : k_effort_levels) {
            if (key == level) return Json(key);
        }
        const auto parsed = py::parse_float(key);
        if (!parsed) {
            throw ChatError(
                "invalid reasoning_effort " + py::repr(effort) +
                    ": expected one of none, minimal, low, medium, high, xhigh, max or a number "
                    "in [0, 0.99]",
                "reasoning_effort");
        }
        value = Json(*parsed);
    }
    if (!value.is_number() || !(value.get<double>() >= 0.0 && value.get<double>() <= 0.99)) {
        throw ChatError("reasoning_effort must be in [0.0, 0.99], got " + py::repr(value),
                        "reasoning_effort");
    }
    return Json(value.get<double>());
}

const ChatDialect* ChatFormat::match_dialect(const Tokenizer& tokenizer,
                                             std::span<const ChatDialect> dialects) noexcept {
    for (const ChatDialect& d : dialects) {
        if (d.probe_token.empty()) continue;
        if (!tokenizer.token_id(d.probe_token).has_value()) continue;
        if (!d.probe_token_alt.empty() && !tokenizer.token_id(d.probe_token_alt).has_value()) {
            continue;
        }
        return &d;
    }
    return nullptr;
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                  const ChatDialect& dialect, bool verbatim_template) {
    bool template_missing_required = false;
    if (!verbatim_template && !dialect.fallback_template.empty() && !chat_template.empty()) {
        for (const std::string_view req_tok : dialect.required_template_tokens) {
            if (!req_tok.empty() && chat_template.find(req_tok) == std::string::npos) {
                template_missing_required = true;
                break;
            }
        }
    }
    const std::string effective =
        verbatim_template
            ? chat_template
            : ((chat_template.empty() || template_missing_required)
                   ? std::string(dialect.fallback_template)
                   : chat_template);
    if (dialect.require_template && effective.empty()) {
        throw std::invalid_argument("tokenizer lacks a chat template");
    }
    auto data = std::make_shared<detail::FormatData>(
        std::move(tokenizer),
        JinjaTemplate(dialect.strip_generation_tags ? strip_generation(effective) : effective),
        dialect);
    const Tokenizer& tok = data->tokenizer;

    for (const std::string_view stop : dialect.required_stops) {
        if (!stop.empty()) data->stop_ids.insert(require_id(tok, stop));
    }
    for (const std::string_view stop : dialect.optional_stops) {
        if (!stop.empty()) {
            if (const auto id = tok.token_id(stop)) data->stop_ids.insert(*id);
        }
    }

    resolve_optional_id(tok, dialect.tool_args_sep, data->tool_args_id);
    resolve_optional_id(tok, dialect.tool_call_id_sep, data->tool_call_id_id);

    const auto tool_kind_for = [](ToolFraming tool_framing) noexcept {
        return tool_framing == ToolFraming::control_token_json ? detail::ContentTokenKind::tool_token
               : tool_framing == ToolFraming::inline_xml       ? detail::ContentTokenKind::tool_tag
                                                               : detail::ContentTokenKind::tool_json;
    };

    switch (dialect.framing) {
        case ChatFraming::inline_tags: {
            const bool inherit_probe_turn = dialect.effort_mode != EffortMode::three_tier_lhm;
            const std::string_view turn_open =
                (dialect.turn_open.empty() && inherit_probe_turn) ? dialect.probe_token
                                                                  : dialect.turn_open;
            const std::string_view turn_close =
                (dialect.turn_close.empty() && inherit_probe_turn) ? dialect.probe_token_alt
                                                                   : dialect.turn_close;
            resolve_optional_id(tok, turn_open, data->turn_open_id);
            resolve_optional_id(tok, turn_close, data->turn_close_id);
            resolve_optional_id(tok, dialect.think_open, data->think_open_id);
            resolve_optional_id(tok, dialect.think_close, data->think_close_id);
            resolve_optional_id(tok, dialect.tool_open, data->tool_open_id);
            resolve_optional_id(tok, dialect.tool_close, data->tool_close_id);
            if (data->think_open_id >= 0) {
                data->content_kind[data->think_open_id] = detail::ContentTokenKind::thinking;
            }
            if (data->think_close_id >= 0) {
                data->content_kind[data->think_close_id] = detail::ContentTokenKind::content;
            }
            if (data->tool_open_id >= 0) {
                data->content_kind[data->tool_open_id] = tool_kind_for(data->effective_tool_framing());
            }
            if (data->tool_close_id >= 0) {
                data->content_kind[data->tool_close_id] = detail::ContentTokenKind::content;
            }
            break;
        }
        case ChatFraming::structured_header: {
            if (!dialect.turn_open.empty()) data->turn_open_id = require_id(tok, dialect.turn_open);
            if (!dialect.turn_close.empty()) {
                data->turn_close_id = require_id(tok, dialect.turn_close);
            }
            if (!dialect.text_channel.empty()) {
                data->text_channel_id = require_id(tok, dialect.text_channel);
                data->content_kind[data->text_channel_id] = detail::ContentTokenKind::content;
            }
            if (!dialect.thinking_channel.empty()) {
                data->thinking_channel_id = require_id(tok, dialect.thinking_channel);
                data->content_kind[data->thinking_channel_id] = detail::ContentTokenKind::thinking;
            }
            if (!dialect.tool_error_channel.empty()) {
                data->content_kind[require_id(tok, dialect.tool_error_channel)] =
                    detail::ContentTokenKind::content;
            }
            if (!dialect.tool_text_channel.empty()) {
                data->content_kind[require_id(tok, dialect.tool_text_channel)] =
                    detail::ContentTokenKind::content;
            }
            if (!dialect.tool_json_channel.empty()) {
                data->tool_json_channel_id = require_id(tok, dialect.tool_json_channel);
                data->content_kind[data->tool_json_channel_id] =
                    tool_kind_for(data->effective_tool_framing());
            }
            break;
        }
        case ChatFraming::recipient_header: {
            resolve_optional_id(tok, dialect.turn_open, data->turn_open_id);
            resolve_optional_id(tok, dialect.turn_close, data->turn_close_id);
            resolve_optional_id(tok, dialect.message_sep, data->message_sep_id);
            resolve_optional_id(tok, dialect.tool_open, data->tool_open_id);
            resolve_optional_id(tok, dialect.tool_close, data->tool_close_id);
            if (!dialect.text_channel.empty() && !dialect.message_sep.empty()) {
                std::string trigger(dialect.recipient_prefix);
                trigger.append(dialect.text_channel);
                trigger.append(dialect.message_sep);
                data->trigger_sequence = tok.encode(trigger, true);
            }
            if (!dialect.structured_output_header.empty()) {
                data->structured_trigger_sequence =
                    tok.encode(std::string(dialect.structured_output_header), true);
            }
            break;
        }
    }

    bool explicit_hard_stops = false;
    for (const std::string_view stop : dialect.grammar_hard_stops) {
        if (stop.empty()) continue;
        explicit_hard_stops = true;
        if (const auto id = tok.token_id(stop)) {
            if (std::find(data->grammar_hard_stop_ids.begin(), data->grammar_hard_stop_ids.end(),
                          *id) == data->grammar_hard_stop_ids.end()) {
                data->grammar_hard_stop_ids.push_back(*id);
            }
        }
    }
    if (!explicit_hard_stops) {
        data->grammar_hard_stop_ids.assign(data->stop_ids.begin(), data->stop_ids.end());
    }
    std::sort(data->grammar_hard_stop_ids.begin(), data->grammar_hard_stop_ids.end());

    if (!dialect.image_placeholder.empty()) {
        if (const auto id = tok.token_id(dialect.image_placeholder)) {
            data->image_placeholder_id = *id;
        }
    }
    if (data->image_placeholder_id < 0) {
        data->image_placeholder_id = dialect.fallback_image_placeholder_id;
    }
    if (!dialect.image_start.empty()) {
        if (const auto id = tok.token_id(dialect.image_start)) {
            data->image_start_id = *id;
        }
    }
    if (!dialect.image_end.empty()) {
        if (const auto id = tok.token_id(dialect.image_end)) {
            data->image_end_id = *id;
        }
    }

    return ChatFormat(std::move(data));
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                  std::span<const ChatDialect> dialects, bool verbatim_template) {
    const ChatDialect* matched = match_dialect(tokenizer, dialects);
    if (matched == nullptr) {
        throw std::invalid_argument("tokenizer does not match any registered chat dialect");
    }
    return from_parts(std::move(tokenizer), chat_template, *matched, verbatim_template);
}

ChatFormat ChatFormat::from_gguf(const weights::gguf::File& file, const ChatDialect& dialect) {
    return load_from_gguf(file, dialect);
}

ChatFormat ChatFormat::from_gguf(const weights::gguf::File& file, std::span<const ChatDialect> dialects) {
    return load_from_gguf(file, dialects);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path, const ChatDialect& dialect,
                            std::string_view template_override) {
    return load_from_path(model_path, dialect, template_override);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path,
                            std::span<const ChatDialect> dialects,
                            std::string_view template_override) {
    return load_from_path(model_path, dialects, template_override);
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }
const ChatDialect& ChatFormat::dialect() const noexcept { return data_->dialect; }
int32_t ChatFormat::image_placeholder_id() const noexcept { return data_->image_placeholder_id; }
int32_t ChatFormat::image_start_id() const noexcept { return data_->image_start_id; }
int32_t ChatFormat::image_end_id() const noexcept { return data_->image_end_id; }

std::vector<int32_t> ChatFormat::stop_ids() const {
    std::vector<int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<int32_t> ChatFormat::no_thinking_prefill() const {
    switch (data_->framing()) {
        case ChatFraming::inline_tags:
            if (data_->think_open_id >= 0 && data_->think_close_id >= 0) {
                return {data_->think_open_id, data_->think_close_id};
            }
            return {};
        case ChatFraming::structured_header: {
            std::vector<int32_t> ids;
            if (data_->turn_open_id >= 0) ids.push_back(data_->turn_open_id);
            if (data_->text_channel_id >= 0) ids.push_back(data_->text_channel_id);
            return ids;
        }
        case ChatFraming::recipient_header:
            return data_->trigger_sequence;
    }
    return {};
}

ChatFormat::GrammarSpec ChatFormat::grammar_spec() const {
    GrammarSpec spec{};
    spec.framing = data_->framing();
    spec.hard_stop_ids = data_->grammar_hard_stop_ids;
    spec.tool_open = data_->tool_open_tag();
    spec.tool_close = data_->tool_close_tag();
    spec.tag_tools = data_->dialect.tag_tools;
    spec.tool_framing = data_->effective_tool_framing();
    spec.call_id_style = data_->dialect.call_id_style;
    if (data_->tool_args_id >= 0) spec.tool_args_sep_token = data_->tool_args_id;
    if (data_->tool_call_id_id >= 0) spec.tool_call_id_sep_token = data_->tool_call_id_id;
    switch (data_->framing()) {
        case ChatFraming::inline_tags:
            if (data_->think_open_id >= 0) spec.think_open_token = data_->think_open_id;
            if (data_->think_close_id >= 0) {
                spec.trigger_token = data_->think_close_id;
                spec.think_close_token = data_->think_close_id;
            }
            if (data_->tool_open_id >= 0) spec.tool_open_token = data_->tool_open_id;
            if (data_->tool_close_id >= 0) spec.tool_close_token = data_->tool_close_id;
            return spec;
        case ChatFraming::structured_header:
            if (data_->turn_open_id >= 0) spec.turn_open_token = data_->turn_open_id;
            if (data_->text_channel_id >= 0) spec.trigger_token = data_->text_channel_id;
            if (data_->thinking_channel_id >= 0) spec.think_open_token = data_->thinking_channel_id;
            if (data_->turn_close_id >= 0) {
                spec.soft_stop_token = data_->turn_close_id;
                spec.think_close_token = data_->turn_close_id;
            }
            if (data_->tool_json_channel_id >= 0) {
                spec.tool_json_channel_token = data_->tool_json_channel_id;
            }
            return spec;
        case ChatFraming::recipient_header:
            spec.trigger_sequence = data_->trigger_sequence;
            spec.structured_trigger_sequence = data_->structured_trigger_sequence;
            if (data_->turn_open_id >= 0) spec.turn_open_token = data_->turn_open_id;
            if (data_->turn_close_id >= 0) spec.soft_stop_token = data_->turn_close_id;
            if (data_->message_sep_id >= 0) spec.message_sep_token = data_->message_sep_id;
            if (data_->tool_open_id >= 0) spec.tool_open_token = data_->tool_open_id;
            if (data_->tool_close_id >= 0) spec.tool_close_token = data_->tool_close_id;
            spec.recipient_prefix = data_->dialect.recipient_prefix;
            spec.thinking_channel = data_->dialect.thinking_channel;
            spec.text_channel = data_->dialect.text_channel;
            spec.allow_bare_recipient_switch = data_->dialect.allow_bare_recipient_switch;
            return spec;
    }
    return spec;
}

void ChatFormat::clear_render_cache() const noexcept {
    if (!data_ || !data_->cache) return;
    std::lock_guard lock(data_->cache->mu);
    data_->cache->entries.clear();
    data_->cache->total_bytes = 0;
}

std::string ChatFormat::decode(std::span<const int32_t> ids) const {
    return data_->tokenizer.decode_lossy(ids);
}

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools,
                                  const ChatOptions& options) const {
    Json msgs = normalize_messages(messages);
    if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
    const ChatDialect& d = data_->dialect;
    const Json effort = normalize_effort(options.reasoning_effort);

    Json context = Json::object();
    if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
        throw ChatError("chat template error: template kwargs must be an object");
    }
    if (options.template_kwargs.is_object()) {
        for (const auto& [key, value] : options.template_kwargs.items()) {
            if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
                key == "reasoning_effort" || key == "enable_thinking" || key == "bos_token" ||
                key == "eos_token") {
                throw ChatError("chat template error: got multiple values for keyword argument '" +
                                key + "'");
            }
            if (key == "chat_template" || key == "continue_final_message" ||
                key == "sanitize_control_tokens" || key == "return_assistant_tokens_mask") {
                throw ChatError("chat template error: chat_template_kwargs key '" + key +
                                "' is not supported");
            }
            if (key == "documents" || key == "add_generation_prompt" || key == "padding" ||
                key == "truncation" || key == "max_length" || key == "return_tensors" ||
                key == "return_dict" || key == "tokenizer_kwargs") {
                continue;
            }
            context[key] = value;
        }
    }
    Json tool_schemas = nullptr;
    if (tools.is_array() && !tools.empty()) {
        tool_schemas = normalize_tools(tools);
    }
    const bool has_tools = tools.is_array() && !tools.empty();
    context["messages"] = std::move(msgs);
    context["tools"] = std::move(tool_schemas);
    context["documents"] = nullptr;
    context["add_generation_prompt"] = d.add_generation_prompt;
    const bool effort_is_none =
        effort.is_string() && effort.get_ref<const std::string&>() == "none";
    const bool passthrough_thinking_on = py::truthy(options.enable_thinking) && !effort_is_none;
    if (const auto bos = data_->tokenizer.bos_token_id()) {
        context["bos_token"] = std::string(data_->tokenizer.token_bytes_view(*bos));
    } else {
        context["bos_token"] = "";
    }
    if (const auto eos = data_->tokenizer.eos_token_id()) {
        context["eos_token"] = std::string(data_->tokenizer.token_bytes_view(*eos));
    } else {
        context["eos_token"] = "";
    }

    if (!options.response_json_schema.empty()) {
        Json parsed_schema;
        try {
            parsed_schema = parse::json_checked<Json>(options.response_json_schema);
        } catch (const std::exception& e) {
            throw ChatError(std::string("invalid response_json_schema: ") + e.what(),
                            "response_format");
        }
        if (!parsed_schema.is_object()) {
            throw ChatError("response_json_schema must be a JSON object", "response_format");
        }
        context["json_schema"] = std::move(parsed_schema);
        if (d.inject_json_schema_in_system) {
            const std::string schema_note =
                "Respond with a valid JSON object matching this JSON Schema:\n" +
                options.response_json_schema;
            Json& rendered_msgs = context["messages"];
            bool injected = false;
            for (Json& m : rendered_msgs) {
                const Json* role_ptr = detail::get_field(m, "role");
                if (role_ptr == nullptr || !role_ptr->is_string() ||
                    role_ptr->get_ref<const std::string&>() != "system") {
                    continue;
                }
                const auto content_it = m.find("content");
                if (content_it == m.end() || content_it->is_null()) {
                    m["content"] = schema_note;
                } else if (content_it->is_string()) {
                    std::string& s = content_it->get_ref<std::string&>();
                    if (!s.empty()) s += "\n\n";
                    s += schema_note;
                } else if (content_it->is_array()) {
                    content_it->push_back(Json{{"type", "text"}, {"text", "\n\n" + schema_note}});
                }
                injected = true;
                break;
            }
            if (!injected) {
                Json updated = Json::array();
                updated.push_back(Json{{"role", "system"}, {"content", schema_note}});
                for (Json& m : rendered_msgs) updated.push_back(std::move(m));
                rendered_msgs = std::move(updated);
            }
        }
    }

    if (d.normalize_content_parts) {
        for (Json& m : context["messages"]) {
            if (const auto it = m.find("content"); it != m.end()) *it = content_parts(*it);
        }
    }

    RenderedPrompt prompt;
    std::string_view tier_level;
    switch (d.effort_mode) {
        case EffortMode::passthrough:
            context["reasoning_effort"] =
                (!py::truthy(options.enable_thinking) && effort.is_null()) ? Json("none") : effort;
            context["enable_thinking"] = passthrough_thinking_on;
            break;
        case EffortMode::quantized_four_tier:
            tier_level = quantized_effort(effort, py::truthy(options.enable_thinking));
            context["enable_thinking"] = tier_level != "off";
            context["reasoning_effort"] = std::string(tier_level);
            break;
        case EffortMode::three_tier_lhm:
            tier_level = three_tier_lhm_effort(effort, py::truthy(options.enable_thinking));
            context["reasoning_effort"] = std::string(tier_level);
            break;
        case EffortMode::four_tier_lmhx:
            tier_level = four_tier_lmhx_effort(effort, py::truthy(options.enable_thinking));
            context["reasoning_effort"] = std::string(tier_level);
            break;
    }
    RenderedParts rendered;
    try {
        rendered = data_->chat_template.render_parts(context);
    } catch (const TemplateError& e) {
        const std::string first_err = e.what();
        if (!is_role_alternation_error(first_err)) {
            throw ChatError("chat template error: " + first_err);
        }
        bool recovered = false;
        for (const bool fold_sys : {false, true}) {
            Json retry_msgs = coalesce_alternating_messages(context["messages"], fold_sys,
                                                            d.normalize_content_parts);
            if (retry_msgs == context["messages"]) continue;
            Json retry_ctx = context;
            retry_ctx["messages"] = std::move(retry_msgs);
            try {
                rendered = data_->chat_template.render_parts(retry_ctx);
                context["messages"] = std::move(retry_ctx["messages"]);
                recovered = true;
                break;
            } catch (const TemplateError&) {
            }
        }
        if (!recovered) {
            throw ChatError("chat template error: " + first_err);
        }
    }
    bool appended_gen_prompt = false;
    switch (data_->framing()) {
        case ChatFraming::inline_tags:
            if (data_->think_open_id >= 0 && data_->think_close_id >= 0) {
                if (d.effort_mode == EffortMode::three_tier_lhm) {
                    if (!passthrough_thinking_on) {
                        bool has_assistant_prefix = false;
                        if (const auto& rendered_msgs = context["messages"];
                            rendered_msgs.is_array() && !rendered_msgs.empty() &&
                            rendered_msgs.back().is_object()) {
                            const Json* last_role = detail::get_field(rendered_msgs.back(), "role");
                            const Json* last_prefix =
                                detail::get_field(rendered_msgs.back(), "prefix");
                            has_assistant_prefix =
                                last_role != nullptr && last_role->is_string() &&
                                last_role->get_ref<const std::string&>() == "assistant" &&
                                last_prefix != nullptr && py::truthy(*last_prefix);
                        }
                        if (!has_assistant_prefix) {
                            append_structural(rendered, data_->think_open_tag());
                            append_structural(rendered, data_->think_close_tag());
                            prompt.prefill_ids = no_thinking_prefill();
                            appended_gen_prompt = true;
                        }
                    }
                } else {
                    const bool thinking_off =
                        d.effort_mode == EffortMode::quantized_four_tier
                            ? (tier_level == "off")
                            : !passthrough_thinking_on;
                    prompt.prefill_ids = thinking_off ? no_thinking_prefill()
                                                      : std::vector<int32_t>{data_->think_open_id};
                }
            }
            break;
        case ChatFraming::structured_header:
            if (!passthrough_thinking_on && !options.force_tool_call && !has_tools) {
                append_structural(rendered, d.turn_open);
                append_structural(rendered, d.text_channel);
                prompt.prefill_ids = no_thinking_prefill();
                appended_gen_prompt = true;
            }
            break;
        case ChatFraming::recipient_header: {
            const auto has_trailing_ascii_space = [](std::string_view text) noexcept {
                if (text.empty()) return false;
                const char tail = text.back();
                return tail == ' ' || tail == '\t' || tail == '\r' || tail == '\n';
            };
            const bool strip_leading_space =
                rendered.text.empty() || has_trailing_ascii_space(rendered.text);
            if (options.constrain_json && !d.structured_output_header.empty() &&
                !passthrough_thinking_on) {
                if (!strip_leading_space && !d.recipient_prefix.empty() &&
                    d.recipient_prefix.front() == ' ' &&
                    d.structured_output_header.front() != ' ') {
                    append_structural(rendered, " ");
                }
                append_structural(rendered,
                                  strip_leading_space
                                      ? detail::lstrip_ascii_spaces(d.structured_output_header)
                                      : d.structured_output_header);
                prompt.prefill_ids = data_->structured_trigger_sequence;
                appended_gen_prompt = true;
            } else if (!passthrough_thinking_on && !options.force_tool_call && !has_tools &&
                       !data_->trigger_sequence.empty()) {
                append_structural(rendered,
                                  strip_leading_space
                                      ? detail::lstrip_ascii_spaces(d.recipient_prefix)
                                      : d.recipient_prefix);
                append_structural(rendered, d.text_channel);
                append_structural(rendered, d.message_sep);
                prompt.prefill_ids = no_thinking_prefill();
                appended_gen_prompt = true;
            }
            break;
        }
    }
    if (log::is_zdr()) clear_render_cache();
    if (needs_part_isolation(rendered, *data_->added_index)) {
        std::vector<TextPart> spans;
        spans.reserve(rendered.parts.size());
        for (const RenderedPart& part : rendered.parts) {
            spans.push_back(TextPart{part.text, part.is_literal});
        }
        prompt.ids.reserve(rendered.text.size() / 3u + 1u);
        data_->tokenizer.encode_parts(spans, prompt.ids);
        prompt.text = std::move(rendered.text);
    } else {
        prompt.text = std::move(rendered.text);
        prompt.ids = encode_prompt(*data_, prompt.text, options.tenant_ns, options.cache_prompt);
    }
    if (data_->framing() == ChatFraming::inline_tags && data_->think_open_id >= 0 &&
        data_->think_close_id >= 0) {
        if (!prompt.ids.empty() && prompt.ids.back() == data_->think_open_id) {
            prompt.prefill_ids = {data_->think_open_id};
        } else if (prompt.ids.size() >= 2 &&
                   prompt.ids[prompt.ids.size() - 2] == data_->think_open_id &&
                   prompt.ids.back() == data_->think_close_id) {
            prompt.prefill_ids = no_thinking_prefill();
        }
    }
    if ((d.add_generation_prompt || appended_gen_prompt) && data_->turn_open_id >= 0 &&
        prompt.ids.size() > 1) {
        constexpr std::size_t k_max_gen_prompt_scan = 32;
        const std::size_t lo =
            prompt.ids.size() > k_max_gen_prompt_scan ? prompt.ids.size() - k_max_gen_prompt_scan
                                                      : 1;
        for (std::size_t i = prompt.ids.size(); i-- > lo;) {
            if (prompt.ids[i] == data_->turn_open_id) {
                prompt.gen_prompt_tokens = static_cast<int>(prompt.ids.size() - i);
                if (data_->turn_close_id >= 0 && i > 0) {
                    const std::size_t close_lo = i > 4 ? i - 4 : 0;
                    for (std::size_t j = i; j-- > close_lo;) {
                        if (prompt.ids[j] == data_->turn_close_id) {
                            prompt.trailing_turn_tokens = static_cast<int>(prompt.ids.size() - j);
                            break;
                        }
                    }
                }
                break;
            }
        }
    } else if (appended_gen_prompt && !prompt.prefill_ids.empty() &&
               prompt.ids.size() > prompt.prefill_ids.size() &&
               std::equal(prompt.prefill_ids.rbegin(), prompt.prefill_ids.rend(),
                          prompt.ids.rbegin())) {
        prompt.gen_prompt_tokens = static_cast<int>(prompt.prefill_ids.size());
    }
    return prompt;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, StreamOptions options) const {
    StreamParser p(data_, std::move(options));
    std::vector<Delta> discard;
    for (const int32_t t : prefill_ids) p.feed(t, discard);
    p.reset_counters_after_prefill();
    return p;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids,
                                std::vector<std::string> stop, CallIdGen call_id) const {
    StreamOptions options;
    options.stop = std::move(stop);
    options.call_id = std::move(call_id);
    return parser(prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop, CallIdGen call_id) const {
    StreamParser p = parser(prefill_ids, std::move(stop), std::move(call_id));
    std::vector<Delta> discard;
    for (const int32_t t : ids) {
        if (p.finished()) break;
        discard.clear();
        p.feed(t, discard);
    }
    discard.clear();
    p.finish(discard);
    return p.result();
}

}  // namespace seppia::text
