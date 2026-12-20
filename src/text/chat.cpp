#include "text/chat_internal.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/os.h"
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
        std::string text;
        std::vector<int32_t> ids;
        std::vector<TokenBoundary> boundaries;
    };
    static constexpr std::size_t k_entries = 4;
    std::mutex mu;
    std::deque<std::shared_ptr<const Entry>> entries;
};

struct AddedTokenIndex {
    std::array<bool, 256> first_byte{};
    std::array<std::vector<std::string_view>, 256> by_first{};
    std::size_t min_len = std::numeric_limits<std::size_t>::max();

    explicit AddedTokenIndex(const Tokenizer& tok) {
        for (const AddedToken& t : tok.added_tokens()) {
            if (t.content.empty()) continue;
            const auto b = static_cast<unsigned char>(t.content.front());
            first_byte[b] = true;
            by_first[b].push_back(t.content);
            min_len = std::min(min_len, t.content.size());
        }
    }

    bool contains_any(std::string_view text) const noexcept {
        if (text.size() < min_len) return false;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const auto b = static_cast<unsigned char>(text[i]);
            if (!first_byte[b]) continue;
            const std::size_t rem = text.size() - i;
            for (const std::string_view tok : by_first[b]) {
                if (tok.size() <= rem && text.compare(i, tok.size(), tok) == 0) return true;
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
    if (detail::is_none(arguments) ||
        (arguments->is_string() && arguments->get_ref<const std::string&>().empty())) {
        args = Json::object();
    } else if (arguments->is_string()) {
        const std::string& raw = arguments->get_ref<const std::string&>();
        try {
            Json parsed = py::json_loads(raw);
            args = parsed.is_object() ? std::move(parsed) : Json(raw);
        } catch (const py::JsonDecodeError&) {
            args = raw;
        }
    } else if (arguments->is_object()) {
        args = *arguments;
    } else {
        args = py::json_dumps(*arguments);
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

void validate_content(const Json* content) {
    if (detail::is_none(content)) return;
    if (content->is_array()) {
        for (const Json& part : *content) {
            if (part.is_object()) {
                const Json* type = detail::get_field(part, "type");
                if (!detail::is_none(type) &&
                    !(*type == "text" || *type == "input_text" || *type == "image_url" ||
                      *type == "input_image" || *type == "image")) {
                    throw ChatError("unsupported content part type " + py::repr(*type) +
                                    " (text and images only)");
                }
            } else if (!part.is_string()) {
                throw ChatError("content parts must be strings or objects");
            }
        }
    } else if (!content->is_string()) {
        throw ChatError("message content must be a string, a list of parts, or null");
    }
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
        validate_content(detail::get_field(message, "content"));

        const bool is_assistant = role == "assistant";
        const Json* rc = detail::get_field(message, "reasoning_content");
        const Json* reasoning = detail::get_field(message, "reasoning");
        const Json* thinking = detail::get_field(message, "thinking");
        const bool promote_reasoning = is_assistant && !(rc != nullptr && py::truthy(*rc)) &&
                                       reasoning != nullptr && reasoning->is_string();

        const Json* effective_rc =
            promote_reasoning ? reasoning : (rc != nullptr && !rc->is_null() ? rc : nullptr);
        const Json* alias_reasoning = nullptr;
        if (effective_rc != nullptr) {
            alias_reasoning = effective_rc;
        } else if (thinking != nullptr && !thinking->is_null()) {
            alias_reasoning = thinking;
        } else if (!is_assistant && reasoning != nullptr && !reasoning->is_null()) {
            alias_reasoning = reasoning;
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
                if (!v.is_null()) m[k] = v;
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

struct IsolatedPayloads {
    std::string marker_prefix;
    std::vector<std::string> texts;
};

bool is_tool_role(const Json& message) {
    const Json* role = detail::get_field(message, "role");
    return role != nullptr && role->is_string() && role->get_ref<const std::string&>() == "tool";
}

bool is_untrusted_role(const Json& message) {
    const Json* role = detail::get_field(message, "role");
    if (role == nullptr || !role->is_string()) return false;
    const std::string& r = role->get_ref<const std::string&>();
    return r == "user" || r == "tool";
}

bool is_text_content_part(const Json& part) {
    if (!part.is_object()) return false;
    const Json* text = detail::get_field(part, "text");
    if (text == nullptr || !text->is_string()) return false;
    const Json* type = detail::get_field(part, "type");
    if (detail::is_none(type)) return true;
    return type->is_string() && (*type == "text" || *type == "input_text");
}

bool json_contains_substr(const Json& value, std::string_view needle) {
    if (value.is_string()) {
        return value.get_ref<const std::string&>().find(needle) != std::string::npos;
    }
    if (value.is_array()) {
        for (const Json& item : value) {
            if (json_contains_substr(item, needle)) return true;
        }
        return false;
    }
    if (value.is_object()) {
        for (const auto& [k, v] : value.items()) {
            if (k.find(needle) != std::string::npos || json_contains_substr(v, needle)) return true;
        }
    }
    return false;
}

void collect_context_text(const Json& value, std::string& flat) {
    if (value.is_string()) {
        flat.append(value.get_ref<const std::string&>());
        return;
    }
    if (value.is_array()) {
        for (const Json& item : value) collect_context_text(item, flat);
        return;
    }
    if (value.is_object()) {
        for (const auto& [k, v] : value.items()) {
            if (k == "type" || k == "role") continue;
            collect_context_text(v, flat);
        }
    }
}

bool message_has_untrusted_added_token(const Json& message, const detail::AddedTokenIndex& idx) {
    if (!is_untrusted_role(message)) return false;
    if (is_tool_role(message)) {
        const Json* name = detail::get_field(message, "name");
        if (name != nullptr && name->is_string() &&
            idx.contains_any(name->get_ref<const std::string&>())) {
            return true;
        }
    }
    const Json* content = detail::get_field(message, "content");
    if (content == nullptr) return false;
    if (content->is_string()) return idx.contains_any(content->get_ref<const std::string&>());
    if (!content->is_array()) return false;
    std::string joined;
    std::size_t text_parts = 0;
    for (const Json& part : *content) {
        if (part.is_string()) {
            const std::string& s = part.get_ref<const std::string&>();
            if (idx.contains_any(s)) return true;
            joined += s;
            ++text_parts;
        } else if (is_text_content_part(part)) {
            const std::string& s = part.at("text").get_ref<const std::string&>();
            if (idx.contains_any(s)) return true;
            joined += s;
            ++text_parts;
        }
    }
    return text_parts >= 2u && idx.contains_any(joined);
}

IsolatedPayloads isolate_untrusted_payloads(Json& context, const detail::FormatData& fmt) {
    const detail::AddedTokenIndex& idx = *fmt.added_index;
    Json& messages = context["messages"];
    std::vector<std::size_t> hit_indices;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (message_has_untrusted_added_token(messages[i], idx)) hit_indices.push_back(i);
    }
    if (hit_indices.empty()) return {};

    std::string flat_text;
    collect_context_text(context, flat_text);

    IsolatedPayloads isolated;
    constexpr std::string_view k_base_prefix = "__SEPPIA_LIT_9f4b2c71a8e3d056_";
    isolated.marker_prefix = std::string(k_base_prefix);
    auto prefix_collides = [&](std::string_view p) {
        if (flat_text.find(p) != std::string::npos || json_contains_substr(context, p)) return true;
        for (const AddedToken& t : fmt.tokenizer.added_tokens()) {
            if (t.content.find(p) != std::string::npos) return true;
        }
        return false;
    };
    for (std::size_t attempt = 0; prefix_collides(isolated.marker_prefix); ++attempt) {
        isolated.marker_prefix = std::string(k_base_prefix) + std::to_string(attempt) + "_";
    }

    auto stash = [&](std::string& s) {
        if (s.empty()) return;
        const std::size_t slot = isolated.texts.size();
        isolated.texts.push_back(std::move(s));
        s = isolated.marker_prefix + std::to_string(slot) + "__";
    };

    for (const std::size_t msg_idx : hit_indices) {
        Json& msg = messages[msg_idx];
        if (is_tool_role(msg)) {
            if (const auto name_it = msg.find("name");
                name_it != msg.end() && name_it->is_string() &&
                idx.contains_any(name_it->get_ref<const std::string&>())) {
                stash(name_it->get_ref<std::string&>());
            }
        }
        const auto content_it = msg.find("content");
        if (content_it == msg.end()) continue;
        Json& content = *content_it;
        if (content.is_string()) {
            stash(content.get_ref<std::string&>());
        } else if (content.is_array()) {
            for (Json& part : content) {
                if (part.is_string()) {
                    stash(part.get_ref<std::string&>());
                } else if (is_text_content_part(part)) {
                    stash(part["text"].get_ref<std::string&>());
                }
            }
        }
    }
    return isolated;
}

void encode_isolated_prompt(const Tokenizer& tok, std::string_view marked_text,
                            const IsolatedPayloads& isolated, std::string& out_text,
                            std::vector<int32_t>& out_ids) {
    out_text.clear();
    out_ids.clear();
    std::size_t extra_bytes = 0;
    for (const std::string& s : isolated.texts) extra_bytes += s.size();
    out_text.reserve(marked_text.size() + extra_bytes);
    out_ids.reserve((marked_text.size() + extra_bytes) / 3u + 1u);

    std::size_t pos = 0;
    while (pos < marked_text.size()) {
        const std::size_t hit = marked_text.find(isolated.marker_prefix, pos);
        if (hit == std::string_view::npos) break;
        const std::size_t num_begin = hit + isolated.marker_prefix.size();
        std::size_t num_end = num_begin;
        while (num_end < marked_text.size() && marked_text[num_end] >= '0' &&
               marked_text[num_end] <= '9') {
            ++num_end;
        }
        std::size_t slot = 0;
        bool valid = num_end > num_begin && num_end + 2u <= marked_text.size() &&
                     marked_text.compare(num_end, 2u, "__") == 0;
        if (valid) {
            for (std::size_t k = num_begin; k < num_end; ++k) {
                slot = slot * 10u + static_cast<std::size_t>(marked_text[k] - '0');
                if (slot >= isolated.texts.size()) {
                    valid = false;
                    break;
                }
            }
        }
        if (!valid) {
            const std::string_view structural = marked_text.substr(pos, num_begin - pos);
            out_text.append(structural);
            tok.encode_special(structural, out_ids, nullptr, 0);
            pos = num_begin;
            continue;
        }
        if (hit > pos) {
            const std::string_view structural = marked_text.substr(pos, hit - pos);
            out_text.append(structural);
            tok.encode_special(structural, out_ids, nullptr, 0);
        }
        const std::string& payload = isolated.texts[slot];
        out_text.append(payload);
        const std::vector<int32_t> lit_ids = tok.encode(payload, false);
        out_ids.insert(out_ids.end(), lit_ids.begin(), lit_ids.end());
        pos = num_end + 2u;
    }
    if (pos < marked_text.size()) {
        const std::string_view tail = marked_text.substr(pos);
        out_text.append(tail);
        tok.encode_special(tail, out_ids, nullptr, 0);
    }
}

std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text) {
    detail::RenderCache& cache = *fmt.cache;
    std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
    {
        std::lock_guard lock(cache.mu);
        entries = cache.entries;
    }
    std::shared_ptr<const detail::RenderCache::Entry> base;
    std::size_t common = 0;
    for (const auto& e : entries) {
        const std::size_t p = common_prefix(e->text, text);
        if (p > common || !base) {
            base = e;
            common = p;
        }
    }

    auto entry = std::make_shared<detail::RenderCache::Entry>();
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
    {
        std::lock_guard lock(cache.mu);
        if (base && common >= base->text.size() - base->text.size() / 10) {
            cache.entries.erase(std::remove(cache.entries.begin(), cache.entries.end(), base),
                                cache.entries.end());
        }
        cache.entries.push_front(std::move(entry));
        while (cache.entries.size() > detail::RenderCache::k_entries) cache.entries.pop_back();
    }
    return ids;
}

template <class DialectArg>
ChatFormat load_from_gguf(const gguf::File& file, DialectArg&& dialect_arg) {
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

template <class DialectArg>
ChatFormat load_from_path(const std::filesystem::path& model_path, DialectArg&& dialect_arg) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (auto pg = checkpoint::open_primary_gguf(resolved)) {
        return ChatFormat::from_gguf(*pg, std::forward<DialectArg>(dialect_arg));
    }
    std::string tmpl =
        checkpoint::read_optional_meta_text(resolved, "chat_template.jinja").value_or("");
    if (tmpl.empty()) {
        if (const auto tok_cfg =
                checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json")) {
            const auto j = nlohmann::json::parse(*tok_cfg);
            if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string()) {
                tmpl = j["chat_template"].get<std::string>();
            }
        }
    }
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
                                  const ChatDialect& dialect) {
    bool template_missing_required = false;
    if (!dialect.fallback_template.empty() && !chat_template.empty()) {
        for (const std::string_view req_tok : dialect.required_template_tokens) {
            if (!req_tok.empty() && chat_template.find(req_tok) == std::string::npos) {
                template_missing_required = true;
                break;
            }
        }
    }
    const std::string effective =
        (chat_template.empty() || template_missing_required)
            ? std::string(dialect.fallback_template)
            : chat_template;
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
            const std::string_view turn_open =
                dialect.turn_open.empty() ? dialect.probe_token : dialect.turn_open;
            const std::string_view turn_close =
                dialect.turn_close.empty() ? dialect.probe_token_alt : dialect.turn_close;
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
                std::string trigger(detail::lstrip_ascii_spaces(dialect.recipient_prefix));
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

    return ChatFormat(std::move(data));
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                  std::span<const ChatDialect> dialects) {
    const ChatDialect* matched = match_dialect(tokenizer, dialects);
    if (matched == nullptr) {
        throw std::invalid_argument("tokenizer does not match any registered chat dialect");
    }
    return from_parts(std::move(tokenizer), chat_template, *matched);
}

ChatFormat ChatFormat::from_gguf(const gguf::File& file, const ChatDialect& dialect) {
    return load_from_gguf(file, dialect);
}

ChatFormat ChatFormat::from_gguf(const gguf::File& file, std::span<const ChatDialect> dialects) {
    return load_from_gguf(file, dialects);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path, const ChatDialect& dialect) {
    return load_from_path(model_path, dialect);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path,
                            std::span<const ChatDialect> dialects) {
    return load_from_path(model_path, dialects);
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }
const ChatDialect& ChatFormat::dialect() const noexcept { return data_->dialect; }
int32_t ChatFormat::image_placeholder_id() const noexcept { return data_->image_placeholder_id; }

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
            if (data_->turn_close_id >= 0) spec.soft_stop_token = data_->turn_close_id;
            if (data_->tool_open_id >= 0) spec.tool_open_token = data_->tool_open_id;
            if (data_->tool_close_id >= 0) spec.tool_close_token = data_->tool_close_id;
            return spec;
    }
    return spec;
}

std::string ChatFormat::decode(std::span<const int32_t> ids) const {
    return data_->tokenizer.decode_lossy(ids);
}

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools,
                                  const ChatOptions& options) const {
    Json msgs = normalize_messages(messages);
    if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
    const ChatDialect& d = data_->dialect;
    const bool quant_effort = d.effort_policy == EffortPolicy::quantized_four_tier;
    const bool lhm_effort = d.effort_policy == EffortPolicy::three_tier_lhm;
    const bool effort_off_alias =
        quant_effort && options.reasoning_effort.is_string() &&
        uni::py_lower(uni::py_strip(options.reasoning_effort.get_ref<const std::string&>())) ==
            "off";
    const Json effort =
        normalize_effort(effort_off_alias ? Json("none") : options.reasoning_effort);

    Json context = Json::object();
    if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
        throw ChatError("chat template error: template kwargs must be an object");
    }
    if (options.template_kwargs.is_object()) {
        for (const auto& [key, value] : options.template_kwargs.items()) {
            if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
                key == "reasoning_effort" || key == "enable_thinking") {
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
        for (const Json& tool : tools) {
            if (!tool.is_object()) {
                throw ChatError(
                    "chat template error: Tools should either be a JSON schema, or a callable "
                    "function with type hints and a docstring suitable for auto-conversion to a "
                    "schema.");
            }
        }
        tool_schemas = tools;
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
    }
    if (const auto eos = data_->tokenizer.eos_token_id()) {
        context["eos_token"] = std::string(data_->tokenizer.token_bytes_view(*eos));
    }
    context["reasoning_effort"] =
        (!quant_effort && !lhm_effort && !py::truthy(options.enable_thinking) && effort.is_null())
            ? Json("none")
            : effort;

    if (!options.response_json_schema.empty()) {
        Json parsed_schema;
        try {
            parsed_schema = Json::parse(options.response_json_schema);
        } catch (const nlohmann::json::exception& e) {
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
    if (quant_effort) {
        tier_level = quantized_effort(effort, py::truthy(options.enable_thinking));
        context["enable_thinking"] = tier_level != "off";
        context["reasoning_effort"] = std::string(tier_level);
    } else if (lhm_effort) {
        tier_level = three_tier_lhm_effort(effort, py::truthy(options.enable_thinking));
        context["reasoning_effort"] = std::string(tier_level);
    } else {
        context["enable_thinking"] = passthrough_thinking_on;
    }
    const IsolatedPayloads isolated = isolate_untrusted_payloads(context, *data_);
    std::string rendered_text;
    try {
        rendered_text = data_->chat_template.render(context);
    } catch (const TemplateError& e) {
        throw ChatError(std::string("chat template error: ") + e.what());
    }
    bool appended_gen_prompt = false;
    switch (data_->framing()) {
        case ChatFraming::inline_tags:
            if (!lhm_effort && data_->think_open_id >= 0 && data_->think_close_id >= 0) {
                const bool thinking_off =
                    quant_effort ? (tier_level == "off") : !passthrough_thinking_on;
                prompt.prefill_ids = thinking_off ? no_thinking_prefill()
                                                  : std::vector<int32_t>{data_->think_open_id};
            }
            break;
        case ChatFraming::structured_header:
            if (!passthrough_thinking_on && !options.force_tool_call && !has_tools) {
                rendered_text += d.turn_open;
                rendered_text += d.text_channel;
                prompt.prefill_ids = no_thinking_prefill();
                appended_gen_prompt = true;
            }
            break;
        case ChatFraming::recipient_header:
            if (options.constrain_json && !d.structured_output_header.empty() &&
                !passthrough_thinking_on) {
                rendered_text += d.structured_output_header;
                prompt.prefill_ids = data_->structured_trigger_sequence;
                appended_gen_prompt = true;
            } else if (!passthrough_thinking_on && !options.force_tool_call && !has_tools &&
                       !data_->trigger_sequence.empty()) {
                rendered_text += detail::lstrip_ascii_spaces(d.recipient_prefix);
                rendered_text += d.text_channel;
                rendered_text += d.message_sep;
                prompt.prefill_ids = no_thinking_prefill();
                appended_gen_prompt = true;
            }
            break;
    }
    if (isolated.texts.empty()) {
        prompt.text = std::move(rendered_text);
        prompt.ids = encode_prompt(*data_, prompt.text);
    } else {
        encode_isolated_prompt(data_->tokenizer, rendered_text, isolated, prompt.text, prompt.ids);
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
                break;
            }
        }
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
                                std::vector<std::string> stop,
                                std::function<std::string()> id_factory) const {
    StreamOptions options;
    options.stop = std::move(stop);
    options.id_factory = std::move(id_factory);
    return parser(prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop,
                             std::function<std::string()> id_factory) const {
    StreamParser p = parser(prefill_ids, std::move(stop), std::move(id_factory));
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
