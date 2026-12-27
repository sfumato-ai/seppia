#include "text/chat_tool.h"

#include "core/parse.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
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

std::optional<ParsedJsonToolCall> parse_json_tool_call(std::string_view body,
                                                       std::string_view fallback_name,
                                                       bool allow_prefix_recovery) {
    const std::string_view stripped = uni::py_strip(body);
    if (stripped.empty() && fallback_name.empty()) return std::nullopt;

    std::optional<Json> obj;
    try {
        obj = py::json_loads(stripped, true);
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
                        const Json parsed = py::json_loads(raw, true);
                        serialized_args = parsed.is_object() ? py::json_dumps(parsed, true) : raw;
                    } catch (const py::JsonDecodeError&) {
                        serialized_args = raw;
                    }
                }
            } else {
                try {
                    serialized_args = py::json_dumps(*a, true);
                } catch (const py::JsonDecodeError&) {
                    return std::nullopt;
                }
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

const Json& function_object(const Json& tool) {
    const Json* func = get_field(tool, "function");
    return func != nullptr && func->is_object() ? *func : tool;
}

std::string_view declared_name(const Json& func) {
    const Json* name = get_field(func, "name");
    return name != nullptr && name->is_string()
               ? std::string_view(name->get_ref<const std::string&>())
               : std::string_view{};
}

bool is_dotted_repeat(std::string_view name, std::string_view unit) noexcept {
    if (unit.empty() || !name.starts_with(unit)) return false;
    name.remove_prefix(unit.size());
    while (name.starts_with('.') && name.substr(1).starts_with(unit)) {
        name.remove_prefix(unit.size() + 1u);
    }
    return name.empty();
}

bool is_namespace(const Json& tool) {
    const Json* type = get_field(tool, "type");
    return type != nullptr && *type == "namespace";
}

std::string collapse_repeated_name(const Json& tools, std::string_view name) {
    if (!tools.is_array()) return std::string(name);
    std::string collapsed;
    const auto consider = [&](std::string_view declared) {
        if (declared.size() > collapsed.size() && is_dotted_repeat(name, declared)) {
            collapsed.assign(declared);
        }
    };
    for (const Json& tool : tools) {
        if (!is_namespace(tool)) {
            consider(declared_name(function_object(tool)));
            continue;
        }
        const std::string_view ns = declared_name(tool);
        if (ns.empty() || !name.starts_with(ns)) continue;
        const Json* members = get_field(tool, "tools");
        if (members == nullptr || !members->is_array()) continue;
        const std::string prefix = std::string(ns) + ".";
        for (const Json& member : *members) {
            const std::string_view fn = declared_name(function_object(member));
            if (!fn.empty()) consider(prefix + std::string(fn));
        }
    }
    if (collapsed.empty() || collapsed == name) return std::string(name);
    const bool is_ambiguous = std::any_of(tools.begin(), tools.end(), [&](const Json& tool) {
        if (!is_namespace(tool)) return false;
        const std::string_view ns = declared_name(tool);
        return ns.size() >= collapsed.size() && name.size() > ns.size() && name.starts_with(ns) &&
               name[ns.size()] == '.';
    });
    return is_ambiguous ? std::string(name) : collapsed;
}

constexpr int k_max_schema_depth = 16;

const Json* resolve_json_pointer(const Json& root, std::string_view ref) {
    if (ref == "#") return &root;
    if (!ref.starts_with("#/")) return nullptr;
    const Json* cur = &root;
    std::size_t pos = 2;
    while (pos <= ref.size()) {
        const std::size_t slash = ref.find('/', pos);
        const std::string_view raw_seg =
            slash == std::string_view::npos ? ref.substr(pos) : ref.substr(pos, slash - pos);
        std::string seg;
        seg.reserve(raw_seg.size());
        for (std::size_t i = 0; i < raw_seg.size(); ++i) {
            if (raw_seg[i] == '~' && i + 1 < raw_seg.size()) {
                if (raw_seg[i + 1] == '1') {
                    seg.push_back('/');
                    ++i;
                    continue;
                }
                if (raw_seg[i + 1] == '0') {
                    seg.push_back('~');
                    ++i;
                    continue;
                }
            }
            seg.push_back(raw_seg[i]);
        }
        if (cur->is_object()) {
            const auto it = cur->find(seg);
            if (it == cur->end()) return nullptr;
            cur = &*it;
        } else {
            return nullptr;
        }
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    return cur;
}

const Json* function_params_root(const Json& tools, std::string_view function, bool include_members) {
    if (!tools.is_array()) return nullptr;
    const auto parameters = [](const Json& func) {
        const Json* params = get_field(func, "parameters");
        if (params == nullptr) params = get_field(func, "input_schema");
        return params != nullptr && params->is_object() ? params : nullptr;
    };
    const Json* member = nullptr;
    bool ambiguous = false;
    for (const Json& tool : tools) {
        if (!is_namespace(tool)) {
            const Json& func = function_object(tool);
            if (declared_name(func) == function) return parameters(func);
            continue;
        }
        if (!include_members) continue;
        const std::string_view ns = declared_name(tool);
        if (ns.empty() || !function.starts_with(ns) || function.size() <= ns.size() + 1 ||
            function[ns.size()] != '.') continue;
        const Json* members = get_field(tool, "tools");
        if (members == nullptr || !members->is_array()) continue;
        const std::string_view name = function.substr(ns.size() + 1);
        for (const Json& entry : *members) {
            const Json& func = function_object(entry);
            if (declared_name(func) != name) continue;
            ambiguous = member != nullptr;
            member = &func;
        }
    }
    return member != nullptr && !ambiguous ? parameters(*member) : nullptr;
}

const Json* find_param_in_object_schema(const Json& node, const Json& root, std::string_view param,
                                        int depth, std::vector<const Json*>& visited) {
    if (!node.is_object() || depth > k_max_schema_depth) return nullptr;
    if (std::find(visited.begin(), visited.end(), &node) != visited.end()) return nullptr;
    visited.push_back(&node);
    const auto pop_guard = [&] { visited.pop_back(); };

    if (const Json* ref = get_field(node, "$ref"); ref != nullptr && ref->is_string()) {
        if (const Json* target = resolve_json_pointer(root, ref->get_ref<const std::string&>())) {
            if (const Json* found =
                    find_param_in_object_schema(*target, root, param, depth + 1, visited)) {
                pop_guard();
                return found;
            }
        }
    }
    if (const Json* props = get_field(node, "properties");
        props != nullptr && props->is_object()) {
        if (const auto it = props->find(std::string(param)); it != props->end()) {
            pop_guard();
            return &*it;
        }
    }
    for (const char* comb : {"allOf", "anyOf", "oneOf"}) {
        const Json* branches = get_field(node, comb);
        if (branches == nullptr || !branches->is_array()) continue;
        for (const Json& branch : *branches) {
            if (const Json* found =
                    find_param_in_object_schema(branch, root, param, depth + 1, visited)) {
                pop_guard();
                return found;
            }
        }
    }
    pop_guard();
    return nullptr;
}

struct ParamSchemaView {
    const Json* schema = nullptr;
    const Json* root = nullptr;
};

ParamSchemaView param_schema_view(const Json& tools, std::string_view function,
                                  std::string_view param, bool include_members = false) {
    const Json* root = function_params_root(tools, function, include_members);
    if (root == nullptr) return {};
    std::vector<const Json*> visited;
    const Json* found = find_param_in_object_schema(*root, *root, param, 0, visited);
    return {found, root};
}

const Json* param_schema(const Json& tools, std::string_view function, std::string_view param) {
    return param_schema_view(tools, function, param).schema;
}

bool object_schema_has_any_properties(const Json& node, const Json& root, int depth,
                                      std::vector<const Json*>& visited) {
    if (!node.is_object() || depth > k_max_schema_depth) return false;
    if (std::find(visited.begin(), visited.end(), &node) != visited.end()) return false;
    visited.push_back(&node);
    const auto done = [&](bool res) {
        visited.pop_back();
        return res;
    };
    if (const Json* ref = get_field(node, "$ref"); ref != nullptr && ref->is_string()) {
        if (const Json* target = resolve_json_pointer(root, ref->get_ref<const std::string&>())) {
            if (object_schema_has_any_properties(*target, root, depth + 1, visited)) {
                return done(true);
            }
        }
    }
    if (const Json* props = get_field(node, "properties");
        props != nullptr && props->is_object() && !props->empty()) {
        return done(true);
    }
    for (const char* comb : {"allOf", "anyOf", "oneOf"}) {
        const Json* branches = get_field(node, comb);
        if (branches == nullptr || !branches->is_array()) continue;
        for (const Json& branch : *branches) {
            if (object_schema_has_any_properties(branch, root, depth + 1, visited)) {
                return done(true);
            }
        }
    }
    return done(false);
}

bool function_has_schema_properties(const Json& tools, std::string_view function) {
    const Json* root = function_params_root(tools, function, false);
    if (root == nullptr) return false;
    std::vector<const Json*> visited;
    return object_schema_has_any_properties(*root, *root, 0, visited);
}

constexpr std::size_t k_max_value_probe_bytes = 192;

enum class HeaderStatus : uint8_t { incomplete, matched, rejected };

struct ParsedHeader {
    HeaderStatus status = HeaderStatus::rejected;
    std::string_view inner;
    std::size_t end = 0;
};

ParsedHeader parse_tag_header(std::string_view input, std::string_view open,
                              std::string_view close) noexcept {
    if (open.empty() || close.empty()) return {};
    if (input.size() < open.size()) {
        return open.starts_with(input) ? ParsedHeader{HeaderStatus::incomplete, {}, 0}
                                       : ParsedHeader{};
    }
    if (!input.starts_with(open)) return {};
    const std::string_view tail = input.substr(open.size());
    const std::string_view bounded =
        tail.substr(0, std::min(tail.size(), k_max_value_probe_bytes));
    const std::size_t close_pos = bounded.find(close);
    const std::string_view scan =
        close_pos == std::string_view::npos ? bounded : bounded.substr(0, close_pos);
    for (const char ch : scan) {
        if (ch == '\r' || ch == '\n' || ch == '<') return {};
    }
    if (close_pos == std::string_view::npos) {
        return tail.size() >= k_max_value_probe_bytes
                   ? ParsedHeader{}
                   : ParsedHeader{HeaderStatus::incomplete, {}, 0};
    }
    return ParsedHeader{HeaderStatus::matched, scan, open.size() + close_pos + close.size()};
}

std::pair<std::string_view, std::optional<bool>> strip_param_string_attr(
    std::string_view raw, const TagToolSpec& spec) noexcept {
    std::optional<bool> is_string_attr;
    if (!spec.param_string_true_attr.empty() && raw.ends_with(spec.param_string_true_attr)) {
        raw.remove_suffix(spec.param_string_true_attr.size());
        is_string_attr = true;
    } else if (!spec.param_string_false_attr.empty() &&
               raw.ends_with(spec.param_string_false_attr)) {
        raw.remove_suffix(spec.param_string_false_attr.size());
        is_string_attr = false;
    }
    return {parse::trim_ascii(raw), is_string_attr};
}

struct StringSchemaKind {
    bool is_string = false;
    bool is_nullable = false;
};

bool is_null_only_schema(const Json& schema, const Json* root, int depth,
                         std::vector<const Json*>& visited) {
    if (!schema.is_object() || depth > k_max_schema_depth) return false;
    if (std::find(visited.begin(), visited.end(), &schema) != visited.end()) return false;
    visited.push_back(&schema);
    if (const Json* ref = get_field(schema, "$ref");
        ref != nullptr && ref->is_string() && root != nullptr) {
        if (const Json* target = resolve_json_pointer(*root, ref->get_ref<const std::string&>())) {
            const bool res = is_null_only_schema(*target, root, depth + 1, visited);
            visited.pop_back();
            return res;
        }
    }
    const Json* type = get_field(schema, "type");
    if (type != nullptr && type->is_string()) {
        const bool res = (*type == "null");
        visited.pop_back();
        return res;
    }
    if (type != nullptr && type->is_array()) {
        const bool res = !type->empty() &&
                         std::all_of(type->begin(), type->end(),
                                     [](const Json& t) { return t == "null"; });
        visited.pop_back();
        return res;
    }
    if (const Json* c = get_field(schema, "const"); c != nullptr) {
        const bool res = c->is_null();
        visited.pop_back();
        return res;
    }
    if (const Json* values = get_field(schema, "enum");
        values != nullptr && values->is_array() && !values->empty()) {
        const bool res = std::all_of(values->begin(), values->end(),
                                     [](const Json& v) { return v.is_null(); });
        visited.pop_back();
        return res;
    }
    visited.pop_back();
    return false;
}

StringSchemaKind classify_string_schema_impl(const Json& schema, const Json* root, int depth,
                                             std::vector<const Json*>& visited) {
    if (!schema.is_object() || depth > k_max_schema_depth) return {};
    if (std::find(visited.begin(), visited.end(), &schema) != visited.end()) return {};
    visited.push_back(&schema);
    const auto finish = [&](StringSchemaKind r) {
        visited.pop_back();
        return r;
    };

    const Json* nullable_field = get_field(schema, "nullable");
    const bool nullable_flag =
        nullable_field != nullptr && nullable_field->is_boolean() && nullable_field->get<bool>();

    if (const Json* ref = get_field(schema, "$ref");
        ref != nullptr && ref->is_string() && root != nullptr) {
        if (const Json* target = resolve_json_pointer(*root, ref->get_ref<const std::string&>())) {
            StringSchemaKind sub = classify_string_schema_impl(*target, root, depth + 1, visited);
            if (sub.is_string) sub.is_nullable = sub.is_nullable || nullable_flag;
            return finish(sub);
        }
        return finish({});
    }

    const Json* type = get_field(schema, "type");
    if (type != nullptr && type->is_string()) {
        return finish({*type == "string", *type == "string" && nullable_flag});
    }
    if (type != nullptr && type->is_array()) {
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& t : *type) {
            if (t == "null") {
                has_null = true;
            } else if (t == "string") {
                has_str = true;
            } else {
                return finish({});
            }
        }
        return finish({has_str, has_str && has_null});
    }
    if (const Json* all_of = get_field(schema, "allOf");
        all_of != nullptr && all_of->is_array() && !all_of->empty()) {
        bool found_str = false;
        bool all_nullable = true;
        for (const Json& branch : *all_of) {
            if (!branch.is_object()) continue;
            const StringSchemaKind sub =
                classify_string_schema_impl(branch, root, depth + 1, visited);
            if (sub.is_string) {
                found_str = true;
                all_nullable = all_nullable && sub.is_nullable;
            } else if (const Json* bt = get_field(branch, "type");
                       bt != nullptr && bt->is_string() && *bt != "string") {
                return finish({});
            }
        }
        if (found_str) return finish({true, nullable_flag || all_nullable});
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        const Json* branches = get_field(schema, union_key);
        if (branches == nullptr || !branches->is_array() || branches->empty()) continue;
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& branch : *branches) {
            if (!branch.is_object()) return finish({});
            if (is_null_only_schema(branch, root, depth + 1, visited)) {
                has_null = true;
                continue;
            }
            const StringSchemaKind sub =
                classify_string_schema_impl(branch, root, depth + 1, visited);
            if (!sub.is_string) return finish({});
            has_str = true;
            has_null = has_null || sub.is_nullable;
        }
        return finish({has_str, has_str && has_null});
    }
    if (const Json* c = get_field(schema, "const"); c != nullptr && c->is_string()) {
        return finish({true, nullable_flag});
    }
    const Json* values = get_field(schema, "enum");
    if (type == nullptr && values != nullptr && values->is_array() && !values->empty()) {
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& v : *values) {
            if (v.is_null()) {
                has_null = true;
            } else if (v.is_string()) {
                has_str = true;
            } else {
                return finish({});
            }
        }
        return finish({has_str, has_str && has_null});
    }
    return finish({});
}

StringSchemaKind classify_string_schema(const Json& schema, const Json* root = nullptr) {
    std::vector<const Json*> visited;
    return classify_string_schema_impl(schema, root, 0, visited);
}

StringSchemaKind param_string_kind(const Json& tools, std::string_view function,
                                   std::string_view param, std::optional<bool> attr) {
    if (attr.has_value()) return {*attr, false};
    const ParamSchemaView view = param_schema_view(tools, function, param, true);
    if (view.schema == nullptr) return {};
    return classify_string_schema(*view.schema, view.root);
}

bool starts_with_or_is_prefix_of_tag(std::string_view tail, const TagToolSpec& spec) noexcept {
    for (const std::string_view tag : {spec.param_close, spec.invoke_close, spec.param_open}) {
        if (tag.empty()) continue;
        if (tail.starts_with(tag) || tag.starts_with(tail)) return true;
    }
    return false;
}

bool can_still_be_nullable_literal(std::string_view raw, const TagToolSpec& spec) noexcept {
    if (spec.unwrap_param_newlines && raw.starts_with('\n')) raw.remove_prefix(1);
    while (!raw.empty() &&
           (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n')) {
        raw.remove_prefix(1);
    }
    if (raw.empty()) return true;
    constexpr std::string_view k_null = "null";
    constexpr std::string_view k_none = "None";
    if (raw.size() <= 4u) {
        return k_null.starts_with(raw) || k_none.starts_with(raw);
    }
    if (raw.starts_with(k_null) || raw.starts_with(k_none)) {
        std::string_view tail = raw.substr(4);
        while (!tail.empty() &&
               (tail.front() == ' ' || tail.front() == '\t' || tail.front() == '\r' ||
                tail.front() == '\n')) {
            tail.remove_prefix(1);
        }
        return tail.empty() || starts_with_or_is_prefix_of_tag(tail, spec);
    }
    return false;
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
    const ParamSchemaView view =
        force_non_string ? ParamSchemaView{} : param_schema_view(tools, function, param, true);
    const StringSchemaKind sk =
        view.schema != nullptr ? classify_string_schema(*view.schema, view.root) : StringSchemaKind{};
    if (sk.is_string) {
        if (sk.is_nullable) {
            const std::string_view lit = parse::trim_ascii(raw);
            if (lit == "null" || lit == "None") return "null";
        }
        return py::json_dumps(Json(std::string(raw)));
    }
    const std::string_view lit = parse::trim_ascii(raw);
    if (lit == "True") return "true";
    if (lit == "False") return "false";
    if (lit == "None") return "null";
    try {
        const Json value = py::json_loads(raw, true);
        if (!value.is_number_float() || std::isfinite(value.get<double>())) {
            return py::json_dumps(value, true);
        }
    } catch (const py::JsonDecodeError&) {
    }
    return py::json_dumps(Json(std::string(raw)));
}

std::size_t find_tag_respecting_json_strings(std::string_view body, std::string_view tag) {
    if (tag.empty()) return std::string_view::npos;
    const std::string_view trimmed = lstrip_unicode(body);
    if (trimmed.empty() || (trimmed[0] != '{' && trimmed[0] != '[')) {
        return body.find(tag);
    }
    JsonStringState str;
    for (std::size_t i = 0; i + tag.size() <= body.size(); ++i) {
        if (!str.is_in_string && body.compare(i, tag.size(), tag) == 0) return i;
        str.feed(body[i]);
    }
    return std::string_view::npos;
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
    close_hold_.clear();
    json_str_.reset();
    close_scan_str_.reset();
    args_str_.reset();
    is_prefix_matched_ = false;
    defer_to_full_parse_ = false;
    args_object_closed_ = false;
    has_open_brace_ = false;
    brace_depth_ = 0;
    args_brace_depth_ = 0;
}

void JsonToolParser::stream_args_object(std::string_view chunk, const ToolSink& sink) {
    if (chunk.empty() || args_object_closed_ || call_index_ < 0) return;
    std::size_t emit_end = chunk.size();
    for (std::size_t i = 0; i < chunk.size(); ++i) {
        const char ch = chunk[i];
        const bool was_in_str = args_str_.is_in_string;
        args_str_.feed(ch);
        if (!was_in_str) {
            if (ch == '{') {
                ++args_brace_depth_;
            } else if (ch == '}' && args_brace_depth_ > 0) {
                --args_brace_depth_;
                if (args_brace_depth_ == 0) {
                    emit_end = i + 1;
                    args_object_closed_ = true;
                    break;
                }
            }
        }
    }
    if (emit_end > 0) sink.append_args(call_index_, chunk.substr(0, emit_end));
}

void JsonToolParser::consume_payload(std::string_view payload, const ToolSink& sink) {
    if (payload.empty()) return;
    json_str_.feed(payload);
    if (is_prefix_matched_) {
        stream_args_object(payload, sink);
        return;
    }
    prefix_buf_.append(payload);
    if (defer_to_full_parse_) return;
    const auto match = match_tool_prefix(prefix_buf_);
    if (!match) return;
    if (match->end >= prefix_buf_.size()) return;
    if (prefix_buf_[match->end] != '{') {
        defer_to_full_parse_ = true;
        return;
    }
    std::string name = decode_name_literal(match->name_literal);
    if (name.empty()) name = fallback_name_;
    if (name.empty()) return;
    is_prefix_matched_ = true;
    const std::string tail = prefix_buf_.substr(match->end);
    prefix_buf_.clear();
    prefix_buf_.shrink_to_fit();
    call_index_ = sink.open_call(name);
    stream_args_object(tail, sink);
}

ToolParseResult JsonToolParser::feed(std::string_view chunk, const ToolSink& sink) {
    if (chunk.empty()) return {};

    if (!close_tag_.empty()) {
        close_hold_.append(chunk);
        JsonStringState scan = close_scan_str_;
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

bool JsonToolParser::flush(const ToolSink& sink, bool is_truncated) {
    if (!close_hold_.empty()) {
        const std::string tail = std::move(close_hold_);
        close_hold_.clear();
        consume_payload(tail, sink);
    }
    if (is_prefix_matched_) {
        const bool hit_limit = !is_truncated && sink.finish_call();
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
    const bool hit_limit = !is_truncated && sink.finish_call();
    reset();
    return hit_limit;
}

TagToolParser::TagToolParser(TagToolSpec tag_spec, std::string_view open_tag,
                             std::string_view close_tag, bool close_on_non_tag_after_invoke)
    : tag_spec_(tag_spec),
      open_tag_(open_tag),
      close_tag_(close_tag),
      close_on_non_tag_after_invoke_(close_on_non_tag_after_invoke) {}

std::size_t TagToolParser::max_tag_bytes() const noexcept {
    return std::max({open_tag_.size(), close_tag_.size(), tag_spec_.invoke_open.size(),
                     tag_spec_.invoke_close.size(), tag_spec_.param_open.size(),
                     tag_spec_.param_close.size()});
}

void TagToolParser::reset() {
    phase_ = Phase::open;
    buf_.clear();
    param_key_.clear();
    scan_.reset();
    raw_json_str_.reset();
    is_raw_json_ = false;
    has_any_invoke_ = false;
    has_any_param_ = false;
    is_streaming_string_ = false;
    is_probing_nullable_string_ = false;
    has_checked_leading_nl_ = false;
    param_is_string_.reset();
    active_call_index_.reset();
    active_fn_name_.clear();
    seen_params_.clear();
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
                outcome = step_value(sink, false);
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
        std::size_t pos = scan_.scanned_bytes;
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
                    scan_.scanned_bytes = pos;
                    return StepOutcome::need_more;
                }
            }
            raw_json_str_.feed(buf_[pos]);
            ++pos;
        }
        scan_.scanned_bytes = pos;
        return StepOutcome::need_more;
    }
    const std::size_t end = buf_.find(close_tag_, scan_.scanned_bytes);
    if (end == std::string::npos) {
        scan_.scanned_bytes = buf_.size() - std::min(buf_.size(), close_tag_.size());
        return StepOutcome::need_more;
    }
    pending_remainder_ = buf_.substr(end + close_tag_.size());
    const bool hit_limit = close_raw(std::string_view(buf_).substr(0, end), sink);
    return hit_limit ? StepOutcome::limit_reached : StepOutcome::closed;
}

void TagToolParser::update_nesting_depth(std::size_t scan_limit) noexcept {
    const std::size_t limit = std::min(scan_limit, buf_.size());
    std::size_t cursor = scan_.depth_scanned_bytes;
    if (cursor >= limit) return;
    const std::string_view slice(buf_.data(), std::min(buf_.size(), limit + max_tag_bytes()));
    const std::array<std::string_view, 7> markers = {
        open_tag_,
        close_tag_,
        tag_spec_.invoke_open,
        tag_spec_.invoke_close,
        tag_spec_.param_open,
        tag_spec_.param_close,
        "\n",
    };
    std::array<std::size_t, 7> next_at = {0, 0, 0, 0, 0, 0, 0};
    std::array<bool, 7> has_cached = {false, false, false, false, false, false, false};
    while (cursor < limit) {
        std::size_t best_pos = std::string::npos;
        int kind = -1;
        for (int k = 0; k < 7; ++k) {
            const auto idx = static_cast<std::size_t>(k);
            const std::string_view tag = markers[idx];
            if (tag.empty()) continue;
            if (!has_cached[idx] ||
                (next_at[idx] != std::string::npos && next_at[idx] < cursor)) {
                next_at[idx] = slice.find(tag, cursor);
                has_cached[idx] = true;
            }
            if (next_at[idx] < limit && next_at[idx] < best_pos) {
                best_pos = next_at[idx];
                kind = k;
            }
        }
        if (best_pos == std::string::npos) {
            scan_.depth_scanned_bytes = limit;
            return;
        }
        if (kind == 0) ++scan_.inner_tool_depth;
        else if (kind == 1 && scan_.inner_tool_depth > 0) --scan_.inner_tool_depth;
        else if (kind == 2) ++scan_.inner_invoke_depth;
        else if (kind == 3 && scan_.inner_invoke_depth > 0) --scan_.inner_invoke_depth;
        else if (kind == 4) {
            ++scan_.inner_param_depth;
            ++scan_.same_line_param_depth;
        } else if (kind == 5) {
            if (scan_.inner_param_depth > 0) --scan_.inner_param_depth;
            if (scan_.same_line_param_depth > 0) --scan_.same_line_param_depth;
        } else if (kind == 6) {
            scan_.same_line_param_depth = 0;
        }
        cursor = best_pos + markers[static_cast<std::size_t>(kind)].size();
    }
    scan_.depth_scanned_bytes = cursor;
}

void TagToolParser::flush_streaming_prefix(std::size_t limit, const ToolSink& sink) {
    if (!is_streaming_string_ || limit == 0 || buf_.empty()) return;
    const std::size_t safe_end = trim_trailing_utf8_split(buf_, std::min(limit, buf_.size()));
    if (safe_end == 0) return;
    update_nesting_depth(safe_end);
    scan_.last_flushed_char = buf_[safe_end - 1u];
    std::string escaped;
    escaped.reserve(safe_end + 8u);
    py::append_json_escaped(escaped, std::string_view(buf_.data(), safe_end));
    sink.append_args(*active_call_index_, escaped);
    buf_.erase(0, safe_end);
    scan_.depth_scanned_bytes =
        scan_.depth_scanned_bytes > safe_end ? scan_.depth_scanned_bytes - safe_end : 0;
    scan_.scanned_bytes = scan_.scanned_bytes > safe_end ? scan_.scanned_bytes - safe_end : 0;
}

TagToolParser::CloseVerdict TagToolParser::validate_close_tail(std::string_view after_close,
                                                               bool nested_active,
                                                               bool is_eof) const {
    const std::string_view ws = lstrip_unicode(after_close);
    if (scan_.inner_tool_depth == 0 && !open_tag_.empty() && ws.starts_with(open_tag_)) {
        return CloseVerdict::confirm_close;
    }
    if (ws.empty()) {
        return (is_eof || after_close.size() >= k_max_value_probe_bytes)
                   ? CloseVerdict::confirm_close
                   : CloseVerdict::need_more;
    }
    if (nested_active) {
        if (scan_.inner_tool_depth == 0 && is_partial_prefix(ws, open_tag_)) {
            return is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more;
        }
        return CloseVerdict::reject_literal;
    }
    const std::size_t max_tag = max_tag_bytes();
    const std::string_view probe =
        after_close.substr(0, std::min(after_close.size(), k_max_value_probe_bytes + max_tag));
    std::size_t next_block = std::string_view::npos;
    bool next_block_incomplete = false;
    const std::string_view block_tag = open_tag_.empty() ? tag_spec_.invoke_open : open_tag_;
    if (!block_tag.empty()) {
        std::size_t pos = 0;
        while ((pos = probe.find(block_tag, pos)) != std::string_view::npos) {
            const std::string_view after_tag =
                open_tag_.empty() ? probe.substr(pos)
                                  : lstrip_unicode(probe.substr(pos + open_tag_.size()));
            if (after_tag.empty()) {
                next_block = pos;
                next_block_incomplete = true;
                break;
            }
            const ParsedHeader im =
                parse_tag_header(after_tag, tag_spec_.invoke_open, tag_spec_.invoke_name_close);
            if (im.status == HeaderStatus::matched && !parse::trim_ascii(im.inner).empty()) {
                next_block = pos;
                break;
            }
            if (im.status == HeaderStatus::incomplete) {
                next_block = pos;
                next_block_incomplete = true;
                break;
            }
            pos += block_tag.size();
        }
    }
    const std::string_view before_next =
        next_block == std::string_view::npos ? probe : probe.substr(0, next_block);
    if ((!tag_spec_.param_close.empty() &&
         before_next.find(tag_spec_.param_close) != std::string_view::npos) ||
        (!tag_spec_.invoke_close.empty() &&
         before_next.find(tag_spec_.invoke_close) != std::string_view::npos)) {
        return CloseVerdict::reject_literal;
    }
    if (next_block != std::string_view::npos && !next_block_incomplete) {
        return CloseVerdict::confirm_close;
    }
    return (is_eof || after_close.size() >= k_max_value_probe_bytes) ? CloseVerdict::confirm_close
                                                                     : CloseVerdict::need_more;
}

TagToolParser::CloseVerdict TagToolParser::validate_invoke_tail(std::string_view after_invoke,
                                                                bool nested_active,
                                                                bool is_eof) const {
    const auto incomplete = [&](std::size_t n) noexcept {
        if (is_eof) return CloseVerdict::confirm_close;
        return n >= k_max_value_probe_bytes ? CloseVerdict::reject_literal : CloseVerdict::need_more;
    };
    const std::string_view ws = lstrip_unicode(after_invoke);
    if (ws.empty()) return incomplete(after_invoke.size());
    if (!close_tag_.empty() && ws.starts_with(close_tag_)) {
        return validate_close_tail(ws.substr(close_tag_.size()), nested_active, is_eof);
    }
    if (is_partial_prefix(ws, close_tag_)) return incomplete(after_invoke.size());

    if (!nested_active) {
        const auto check_next_invoke = [&](std::string_view invoke_start) -> CloseVerdict {
            const ParsedHeader im =
                parse_tag_header(invoke_start, tag_spec_.invoke_open, tag_spec_.invoke_name_close);
            if (im.status == HeaderStatus::incomplete) return incomplete(after_invoke.size());
            if (im.status != HeaderStatus::matched || parse::trim_ascii(im.inner).empty()) {
                return CloseVerdict::reject_literal;
            }
            const std::string_view after_hdr = invoke_start.substr(im.end);
            const std::string_view next = lstrip_unicode(after_hdr);
            if (next.empty()) return incomplete(after_invoke.size());
            if (!tag_spec_.invoke_close.empty() && !next.starts_with(tag_spec_.invoke_close)) {
                if (is_partial_prefix(next, tag_spec_.invoke_close)) {
                    return incomplete(after_invoke.size());
                }
                const ParsedHeader pm =
                    parse_tag_header(next, tag_spec_.param_open, tag_spec_.param_name_close);
                if (pm.status == HeaderStatus::incomplete) return incomplete(after_invoke.size());
                if (pm.status != HeaderStatus::matched ||
                    strip_param_string_attr(pm.inner, tag_spec_).first.empty()) {
                    return CloseVerdict::reject_literal;
                }
            }
            const std::string_view probe_hdr = after_hdr.substr(
                0, std::min(after_hdr.size(), k_max_value_probe_bytes + max_tag_bytes()));
            const std::size_t i2 = tag_spec_.invoke_close.empty()
                                       ? std::string_view::npos
                                       : probe_hdr.find(tag_spec_.invoke_close);
            if (i2 == std::string_view::npos) {
                if (is_eof || after_invoke.size() >= k_max_value_probe_bytes) {
                    return CloseVerdict::confirm_close;
                }
                return CloseVerdict::need_more;
            }
            const std::string_view after_i2 =
                lstrip_unicode(after_hdr.substr(i2 + tag_spec_.invoke_close.size()));
            if (after_i2.empty()) return incomplete(after_invoke.size());
            if (!close_tag_.empty() && after_i2.starts_with(close_tag_)) {
                return validate_close_tail(after_i2.substr(close_tag_.size()), false, is_eof);
            }
            if (is_partial_prefix(after_i2, close_tag_)) return incomplete(after_invoke.size());
            if ((!tag_spec_.invoke_open.empty() && after_i2.starts_with(tag_spec_.invoke_open)) ||
                (!open_tag_.empty() && after_i2.starts_with(open_tag_))) {
                return CloseVerdict::confirm_close;
            }
            if (is_partial_prefix(after_i2, tag_spec_.invoke_open) ||
                is_partial_prefix(after_i2, open_tag_)) {
                return incomplete(after_invoke.size());
            }
            if (close_tag_.empty() && close_on_non_tag_after_invoke_) {
                if ((!tag_spec_.param_close.empty() &&
                     after_i2.starts_with(tag_spec_.param_close)) ||
                    (!tag_spec_.invoke_close.empty() &&
                     after_i2.starts_with(tag_spec_.invoke_close))) {
                    return CloseVerdict::reject_literal;
                }
                return CloseVerdict::confirm_close;
            }
            return CloseVerdict::reject_literal;
        };

        if (ws.starts_with(tag_spec_.invoke_open) || is_partial_prefix(ws, tag_spec_.invoke_open)) {
            return check_next_invoke(ws);
        }
        if (!open_tag_.empty() && ws.starts_with(open_tag_)) {
            const std::string_view next = lstrip_unicode(ws.substr(open_tag_.size()));
            if (next.empty()) return incomplete(after_invoke.size());
            return check_next_invoke(next);
        }
        if (is_partial_prefix(ws, open_tag_)) return incomplete(after_invoke.size());
    }

    if (close_tag_.empty() && close_on_non_tag_after_invoke_) {
        if ((!tag_spec_.param_close.empty() && ws.starts_with(tag_spec_.param_close)) ||
            (!tag_spec_.invoke_close.empty() && ws.starts_with(tag_spec_.invoke_close))) {
            return CloseVerdict::reject_literal;
        }
        if (is_partial_prefix(ws, tag_spec_.param_close) ||
            is_partial_prefix(ws, tag_spec_.invoke_close)) {
            return incomplete(after_invoke.size());
        }
        if (!nested_active) return CloseVerdict::confirm_close;
    }
    return CloseVerdict::reject_literal;
}

TagToolParser::CloseVerdict TagToolParser::validate_next_param(std::string_view after_param_open,
                                                               std::string_view param_name,
                                                               bool has_string_attr,
                                                               std::size_t probe_bytes,
                                                               bool nested_active,
                                                               bool has_explicit_close, bool is_eof,
                                                               const Json& tools) const {
    const bool is_seen =
        std::find(seen_params_.begin(), seen_params_.end(), param_name) != seen_params_.end();
    const ParamSchemaView cur_view = param_schema_view(tools, active_fn_name_, param_key_);
    const bool cur_is_string_like =
        is_streaming_string_ || is_probing_nullable_string_ ||
        (!param_is_string_.has_value() &&
         (cur_view.schema == nullptr ||
          classify_string_schema(*cur_view.schema, cur_view.root).is_string));
    if (is_seen && cur_is_string_like) return CloseVerdict::reject_literal;

    const bool has_schema = function_has_schema_properties(tools, active_fn_name_);
    const bool declared = has_schema && param_schema(tools, active_fn_name_, param_name) != nullptr;
    if (has_schema && !declared && !has_string_attr) return CloseVerdict::reject_literal;
    if (has_explicit_close && declared) {
        if (after_param_open.empty()) {
            return is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more;
        }
        if (after_param_open[0] == '\n') return CloseVerdict::confirm_close;
    }

    const std::string_view probe_body = after_param_open.substr(
        0, std::min(after_param_open.size(), k_max_value_probe_bytes + max_tag_bytes()));
    const std::size_t p2 = find_tag_respecting_json_strings(probe_body, tag_spec_.param_close);
    const std::size_t i2 = find_tag_respecting_json_strings(probe_body, tag_spec_.invoke_close);
    if (p2 < i2) {
        const std::string_view after_p2 =
            lstrip_unicode(after_param_open.substr(p2 + tag_spec_.param_close.size()));
        if (after_p2.empty()) {
            return (is_eof || probe_bytes >= k_max_value_probe_bytes) ? CloseVerdict::confirm_close
                                                                      : CloseVerdict::need_more;
        }
        if (!tag_spec_.invoke_close.empty() && after_p2.starts_with(tag_spec_.invoke_close)) {
            return validate_invoke_tail(after_p2.substr(tag_spec_.invoke_close.size()),
                                        nested_active, is_eof);
        }
        if (is_partial_prefix(after_p2, tag_spec_.invoke_close)) {
            return is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more;
        }
        if (!close_tag_.empty() && after_p2.starts_with(close_tag_)) {
            return validate_close_tail(after_p2.substr(close_tag_.size()), nested_active, is_eof);
        }
        if (is_partial_prefix(after_p2, close_tag_)) {
            return is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more;
        }
        const ParsedHeader pm2 =
            parse_tag_header(after_p2, tag_spec_.param_open, tag_spec_.param_name_close);
        if (pm2.status == HeaderStatus::matched &&
            !strip_param_string_attr(pm2.inner, tag_spec_).first.empty()) {
            return CloseVerdict::confirm_close;
        }
        if (pm2.status == HeaderStatus::incomplete) {
            return is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more;
        }
        const ParsedHeader im2 =
            parse_tag_header(after_p2, tag_spec_.invoke_open, tag_spec_.invoke_name_close);
        if (im2.status == HeaderStatus::matched && !parse::trim_ascii(im2.inner).empty()) {
            return validate_invoke_tail(after_p2, nested_active, is_eof);
        }
        return im2.status == HeaderStatus::incomplete
                   ? (is_eof ? CloseVerdict::confirm_close : CloseVerdict::need_more)
                   : CloseVerdict::reject_literal;
    }
    if (i2 != std::string_view::npos) {
        return validate_invoke_tail(after_param_open.substr(i2 + tag_spec_.invoke_close.size()),
                                    nested_active, is_eof);
    }
    return (is_eof || probe_bytes >= k_max_value_probe_bytes) ? CloseVerdict::confirm_close
                                                              : CloseVerdict::need_more;
}

TagToolParser::CloseVerdict TagToolParser::classify_value_close(std::size_t pos,
                                                                std::string_view matched_tag,
                                                                bool is_eof,
                                                                const Json& tools) const {
    const bool nested_active = scan_.is_nested();
    const std::string_view tail = std::string_view(buf_).substr(pos + matched_tag.size());
    if (matched_tag == tag_spec_.invoke_close) {
        return validate_invoke_tail(tail, nested_active, is_eof);
    }
    if (matched_tag == tag_spec_.param_close) {
        if (!is_eof && scan_.same_line_param_depth > 0) return CloseVerdict::reject_literal;
        const auto incomplete = [&]() noexcept {
            if (is_eof) return CloseVerdict::confirm_close;
            return tail.size() >= k_max_value_probe_bytes ? CloseVerdict::reject_literal
                                                          : CloseVerdict::need_more;
        };
        const std::string_view ws = lstrip_unicode(tail);
        if (ws.empty()) return incomplete();
        if (!tag_spec_.invoke_close.empty() && ws.starts_with(tag_spec_.invoke_close)) {
            return validate_invoke_tail(ws.substr(tag_spec_.invoke_close.size()), nested_active,
                                        is_eof);
        }
        if (is_partial_prefix(ws, tag_spec_.invoke_close)) return incomplete();
        const ParsedHeader pm =
            parse_tag_header(ws, tag_spec_.param_open, tag_spec_.param_name_close);
        if (pm.status == HeaderStatus::incomplete) return incomplete();
        if (pm.status == HeaderStatus::matched) {
            const auto [name, attr] = strip_param_string_attr(pm.inner, tag_spec_);
            if (name.empty()) return CloseVerdict::reject_literal;
            return validate_next_param(ws.substr(pm.end), name, attr.has_value(), tail.size(),
                                       nested_active, true, is_eof, tools);
        }
        const ParsedHeader im =
            parse_tag_header(ws, tag_spec_.invoke_open, tag_spec_.invoke_name_close);
        if (im.status == HeaderStatus::incomplete) return incomplete();
        if (im.status == HeaderStatus::matched && !parse::trim_ascii(im.inner).empty()) {
            return validate_invoke_tail(ws, nested_active, is_eof);
        }
        if (!close_tag_.empty() && ws.starts_with(close_tag_)) {
            return validate_close_tail(ws.substr(close_tag_.size()), nested_active, is_eof);
        }
        if (is_partial_prefix(ws, close_tag_)) return incomplete();
        return CloseVerdict::reject_literal;
    }

    if (nested_active || scan_.inner_param_depth > 0) return CloseVerdict::reject_literal;
    const std::size_t value_start =
        (!is_streaming_string_ && tag_spec_.unwrap_param_newlines && !buf_.empty() &&
         buf_[0] == '\n')
            ? 1u
            : 0u;
    if (pos <= value_start && scan_.last_flushed_char == '\0') return CloseVerdict::reject_literal;
    const char prev_ch = pos > 0 ? buf_[pos - 1u] : scan_.last_flushed_char;
    if (prev_ch != '\n') return CloseVerdict::reject_literal;
    const std::string_view from_tag = std::string_view(buf_).substr(pos);
    const ParsedHeader pm =
        parse_tag_header(from_tag, tag_spec_.param_open, tag_spec_.param_name_close);
    if (pm.status == HeaderStatus::rejected) return CloseVerdict::reject_literal;
    if (pm.status == HeaderStatus::incomplete) {
        return (is_eof || from_tag.size() >= k_max_value_probe_bytes) ? CloseVerdict::reject_literal
                                                                      : CloseVerdict::need_more;
    }
    const auto [name, attr] = strip_param_string_attr(pm.inner, tag_spec_);
    if (name.empty() ||
        std::find(seen_params_.begin(), seen_params_.end(), name) != seen_params_.end()) {
        return CloseVerdict::reject_literal;
    }
    if (function_has_schema_properties(tools, active_fn_name_) &&
        param_schema(tools, active_fn_name_, name) == nullptr) {
        return CloseVerdict::reject_literal;
    }
    const std::string_view body = from_tag.substr(pm.end);
    const std::string_view probe_body =
        body.substr(0, std::min(body.size(), k_max_value_probe_bytes + max_tag_bytes()));
    const std::size_t p2 = find_tag_respecting_json_strings(probe_body, tag_spec_.param_close);
    const std::size_t i2 = find_tag_respecting_json_strings(probe_body, tag_spec_.invoke_close);
    if (p2 < i2) {
        if (lstrip_unicode(body.substr(0, p2)).empty()) return CloseVerdict::reject_literal;
        return validate_next_param(body, name, attr.has_value(), from_tag.size(), false, false,
                                   is_eof, tools);
    }
    if (i2 != std::string_view::npos) {
        return validate_invoke_tail(body.substr(i2 + tag_spec_.invoke_close.size()), false, is_eof);
    }
    return (is_eof || from_tag.size() >= k_max_value_probe_bytes) ? CloseVerdict::reject_literal
                                                                  : CloseVerdict::need_more;
}

TagToolParser::StepOutcome TagToolParser::step_value(const ToolSink& sink, bool is_eof) {
    if (is_probing_nullable_string_ && !buf_.empty() &&
        !can_still_be_nullable_literal(buf_, tag_spec_)) {
        is_probing_nullable_string_ = false;
        if (active_call_index_.has_value()) begin_streaming_string(sink);
    }
    if (is_streaming_string_ && tag_spec_.unwrap_param_newlines && !has_checked_leading_nl_ &&
        !buf_.empty()) {
        has_checked_leading_nl_ = true;
        if (buf_[0] == '\n') buf_.erase(0, 1);
    }
    const std::size_t max_tag = max_tag_bytes();
    const std::array<std::string_view, 3> cand_tags = {
        tag_spec_.param_close,
        tag_spec_.invoke_close,
        tag_spec_.param_open,
    };
    std::array<std::size_t, 3> next_at = {0, 0, 0};
    std::array<bool, 3> has_cached = {false, false, false};
    while (true) {
        std::size_t end = std::string::npos;
        std::string_view matched_tag;
        for (std::size_t k = 0; k < cand_tags.size(); ++k) {
            if (cand_tags[k].empty()) continue;
            if (!has_cached[k] ||
                (next_at[k] != std::string::npos && next_at[k] < scan_.scanned_bytes)) {
                next_at[k] = buf_.find(cand_tags[k], scan_.scanned_bytes);
                has_cached[k] = true;
            }
            if (next_at[k] < end) {
                end = next_at[k];
                matched_tag = cand_tags[k];
            }
        }
        CloseVerdict verdict = CloseVerdict::no_candidate;
        if (end != std::string::npos) {
            update_nesting_depth(end);
            verdict = classify_value_close(end, matched_tag, is_eof, sink.tools());
        }
        switch (verdict) {
            case CloseVerdict::no_candidate:
                if (is_streaming_string_ && buf_.size() > max_tag + 1u) {
                    flush_streaming_prefix(buf_.size() - (max_tag + 1u), sink);
                }
                scan_.scanned_bytes =
                    std::max(scan_.scanned_bytes, buf_.size() - std::min(buf_.size(), max_tag));
                return StepOutcome::need_more;
            case CloseVerdict::reject_literal:
                scan_.scanned_bytes = end + matched_tag.size();
                continue;
            case CloseVerdict::need_more:
                if (is_streaming_string_ && end > 1u) {
                    const std::size_t before_size = buf_.size();
                    flush_streaming_prefix(end - 1u, sink);
                    scan_.scanned_bytes = end - (before_size - buf_.size());
                } else {
                    scan_.scanned_bytes = end;
                }
                return StepOutcome::need_more;
            case CloseVerdict::confirm_close:
                if (is_streaming_string_) {
                    finish_streaming_string(std::string_view(buf_).substr(0, end), sink);
                } else {
                    const std::string_view raw_val(buf_.data(), end);
                    emit_param(
                        tag_spec_.unwrap_param_newlines ? unwrap_newlines(raw_val) : raw_val, sink);
                }
                buf_.erase(0, end + (matched_tag == tag_spec_.param_close ? matched_tag.size() : 0));
                phase_ = Phase::invoke;
                scan_.reset();
                return StepOutcome::continue_loop;
        }
    }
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
        scan_.scanned_bytes = 0;
        return StepOutcome::continue_loop;
    }
    if (tag_spec_.active() && buf_.starts_with(tag_spec_.invoke_open)) {
        const std::size_t search_from = std::max(tag_spec_.invoke_open.size(), scan_.scanned_bytes);
        const std::size_t close_pos = buf_.find(tag_spec_.invoke_name_close, search_from);
        if (close_pos == std::string::npos) {
            scan_.scanned_bytes =
                buf_.size() - std::min(buf_.size(), tag_spec_.invoke_name_close.size());
            return StepOutcome::need_more;
        }
        open_invoke(parse::trim_ascii(std::string_view(buf_).substr(
                        tag_spec_.invoke_open.size(), close_pos - tag_spec_.invoke_open.size())),
                    sink);
        buf_.erase(0, close_pos + tag_spec_.invoke_name_close.size());
        phase_ = Phase::invoke;
        scan_.scanned_bytes = 0;
        return StepOutcome::continue_loop;
    }
    if ((tag_spec_.active() && is_partial_prefix(buf_, tag_spec_.invoke_open)) ||
        is_partial_prefix(buf_, close_tag_) || is_partial_prefix(buf_, open_tag_)) {
        return StepOutcome::need_more;
    }
    if (!has_any_invoke_) {
        phase_ = Phase::raw;
        scan_.scanned_bytes = 0;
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
    scan_.scanned_bytes = 0;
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
        const std::size_t search_from = std::max(tag_spec_.param_open.size(), scan_.scanned_bytes);
        const std::size_t close_pos = buf_.find(tag_spec_.param_name_close, search_from);
        if (close_pos == std::string::npos) {
            scan_.scanned_bytes =
                buf_.size() - std::min(buf_.size(), tag_spec_.param_name_close.size());
            return StepOutcome::need_more;
        }
        const auto [key, attr] = strip_param_string_attr(
            std::string_view(buf_).substr(tag_spec_.param_open.size(),
                                          close_pos - tag_spec_.param_open.size()),
            tag_spec_);
        param_is_string_ = attr;
        param_key_ = std::string(key);
        seen_params_.push_back(param_key_);
        buf_.erase(0, close_pos + tag_spec_.param_name_close.size());
        phase_ = Phase::value;
        scan_.reset();
        is_streaming_string_ = false;
        is_probing_nullable_string_ = false;
        has_checked_leading_nl_ = false;
        if (active_call_index_.has_value()) {
            const StringSchemaKind sk =
                param_string_kind(sink.tools(), active_fn_name_, param_key_, param_is_string_);
            if (sk.is_string && !sk.is_nullable) {
                begin_streaming_string(sink);
            } else if (sk.is_string && sk.is_nullable) {
                is_probing_nullable_string_ = true;
            }
        }
        return StepOutcome::continue_loop;
    }
    if (tag_spec_.active() &&
        (buf_.starts_with(tag_spec_.invoke_close) || buf_.starts_with(tag_spec_.invoke_open))) {
        if (buf_.starts_with(tag_spec_.invoke_close)) buf_.erase(0, tag_spec_.invoke_close.size());
        const bool hit_limit = close_invoke(sink);
        phase_ = Phase::open;
        scan_.scanned_bytes = 0;
        return hit_limit ? StepOutcome::limit_reached : StepOutcome::continue_loop;
    }
    if ((tag_spec_.active() && (is_partial_prefix(buf_, tag_spec_.param_open) ||
                                is_partial_prefix(buf_, tag_spec_.invoke_close) ||
                                is_partial_prefix(buf_, tag_spec_.invoke_open))) ||
        is_partial_prefix(buf_, close_tag_)) {
        return StepOutcome::need_more;
    }
    erase_to_next_tag(buf_);
    scan_.scanned_bytes = 0;
    return buf_.empty() ? StepOutcome::need_more : StepOutcome::continue_loop;
}

bool TagToolParser::flush(const ToolSink& sink, bool is_truncated) {
    while (true) {
        StepOutcome outcome = StepOutcome::need_more;
        switch (phase_) {
            case Phase::value:
                outcome = step_value(sink, true);
                break;
            case Phase::invoke:
                outcome = step_invoke(sink);
                break;
            case Phase::open:
                outcome = step_open(sink);
                break;
            case Phase::raw:
                outcome = StepOutcome::need_more;
                break;
        }
        if (outcome == StepOutcome::continue_loop) continue;
        if (outcome == StepOutcome::limit_reached) {
            reset();
            return !is_truncated;
        }
        if (outcome == StepOutcome::closed) {
            std::string rem = std::move(pending_remainder_);
            reset();
            if (!rem.empty()) sink.emit_remainder(std::move(rem));
            return false;
        }
        break;
    }
    bool hit_limit = false;
    if (phase_ == Phase::value) {
        std::string_view value = buf_;
        bool had_explicit_close_tag = false;
        if (!close_tag_.empty()) {
            const std::string_view trimmed = uni::py_rstrip(value);
            if (trimmed.ends_with(close_tag_)) {
                value = trimmed.substr(0, trimmed.size() - close_tag_.size());
                had_explicit_close_tag = true;
            }
        }
        if (!tag_spec_.param_close.empty()) {
            value.remove_suffix(partial_tag_suffix(value, tag_spec_.param_close));
        }
        if (is_truncated && !had_explicit_close_tag) {
            if (is_streaming_string_) {
                if (tag_spec_.unwrap_param_newlines && !has_checked_leading_nl_ &&
                    value.starts_with('\n')) {
                    value.remove_prefix(1);
                }
                if (!value.empty() && active_call_index_.has_value()) {
                    std::string out;
                    out.reserve(value.size() + 8u);
                    py::append_json_escaped(out, value);
                    sink.append_args(*active_call_index_, out);
                }
            } else if (active_call_index_.has_value()) {
                if (tag_spec_.unwrap_param_newlines && value.starts_with('\n')) {
                    value.remove_prefix(1);
                }
                std::string args = has_any_param_ ? "," : "{";
                args += py::json_dumps(Json(param_key_));
                args += ":\"";
                py::append_json_escaped(args, value);
                sink.append_args(*active_call_index_, args);
            }
        } else {
            if (is_streaming_string_) {
                if (tag_spec_.unwrap_param_newlines && !has_checked_leading_nl_ &&
                    value.starts_with('\n')) {
                    value.remove_prefix(1);
                }
                finish_streaming_string(value, sink);
            } else {
                emit_param(tag_spec_.unwrap_param_newlines ? unwrap_newlines(value) : value, sink);
            }
            hit_limit = close_invoke(sink);
        }
    } else if (phase_ == Phase::invoke) {
        if (!is_truncated) {
            hit_limit = close_invoke(sink);
        } else if (active_call_index_.has_value() && !has_any_param_ && uni::py_strip(buf_).empty()) {
            sink.append_args(*active_call_index_, "{}");
            active_call_index_.reset();
        }
    } else if (phase_ == Phase::raw) {
        hit_limit = close_raw(buf_, sink) && !is_truncated;
    } else if (phase_ == Phase::open) {
        const std::string_view leftover = uni::py_strip(buf_);
        if (!leftover.empty()) sink.emit_fallback_content(leftover);
    }
    reset();
    return is_truncated ? false : hit_limit;
}

void TagToolParser::open_invoke(std::string_view name, const ToolSink& sink) {
    has_any_invoke_ = true;
    has_any_param_ = false;
    seen_params_.clear();
    active_call_index_.reset();
    active_fn_name_.clear();
    if (name.empty()) return;
    active_fn_name_ = tag_spec_.collapse_repeated_invoke_name
                          ? collapse_repeated_name(sink.tools(), name)
                          : std::string(name);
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
    if (tag_spec_.unwrap_param_newlines && tail.ends_with('\n')) tail.remove_suffix(1);
    std::string out;
    out.reserve(tail.size() + 9u);
    py::append_json_escaped(out, tail);
    out.push_back('"');
    sink.append_args(*active_call_index_, out);
    is_streaming_string_ = false;
    is_probing_nullable_string_ = false;
    has_checked_leading_nl_ = false;
    param_is_string_.reset();
}

void TagToolParser::emit_param(std::string_view value, const ToolSink& sink) {
    is_probing_nullable_string_ = false;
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
    seen_params_.clear();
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

bool TokenToolParser::commit_call(const ToolSink& sink, bool& hit_limit, bool is_truncated) {
    if (phase_ != Phase::args || fn_name_.empty()) return false;
    const std::string_view trimmed = uni::py_strip(args_buf_);
    const int idx = sink.open_call(fn_name_, call_id_);
    if (!trimmed.empty()) {
        sink.append_args(idx, trimmed);
    } else {
        sink.append_args(idx, "{}");
    }
    hit_limit = !is_truncated && sink.finish_call();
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

bool TokenToolParser::flush(const ToolSink& sink, bool is_truncated) {
    bool hit_limit = false;
    if (phase_ != Phase::between_calls) {
        if (!commit_call(sink, hit_limit, is_truncated)) emit_fallback(sink);
    }
    reset();
    return is_truncated ? false : hit_limit;
}

}  // namespace seppia::text::detail
