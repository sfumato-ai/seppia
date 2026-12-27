#include "text/tool_args.h"

#include "core/parse.h"
#include "text/chat_internal.h"
#include "text/limits.h"
#include "text/pyjson.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace seppia::text {
namespace {

using Json = nlohmann::ordered_json;

const Json& function_object(const Json& tool) {
    const Json* func = detail::get_field(tool, "function");
    return func != nullptr && func->is_object() ? *func : tool;
}

std::string_view declared_name(const Json& func) {
    const Json* name = detail::get_field(func, "name");
    return name != nullptr && name->is_string()
               ? std::string_view(name->get_ref<const std::string&>())
               : std::string_view{};
}

bool is_namespace(const Json& tool) {
    const Json* type = detail::get_field(tool, "type");
    return type != nullptr && *type == "namespace";
}

bool is_dotted_repeat(std::string_view name, std::string_view unit) noexcept {
    if (unit.empty() || !name.starts_with(unit)) return false;
    name.remove_prefix(unit.size());
    while (name.starts_with('.') && name.substr(1).starts_with(unit)) {
        name.remove_prefix(unit.size() + 1u);
    }
    return name.empty();
}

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
        if (!cur->is_object()) return nullptr;
        const auto it = cur->find(seg);
        if (it == cur->end()) return nullptr;
        cur = &*it;
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    return cur;
}

const Json* function_params_root(const Json& tools, std::string_view function, bool include_members) {
    if (!tools.is_array()) return nullptr;
    const auto parameters = [](const Json& func) {
        const Json* params = detail::get_field(func, "parameters");
        if (params == nullptr) params = detail::get_field(func, "input_schema");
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
        const Json* members = detail::get_field(tool, "tools");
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

template <class OnPropsFn>
const Json* walk_object_schema(const Json& node, const Json& root, int depth,
                               std::vector<const Json*>& visited, const OnPropsFn& on_props) {
    if (!node.is_object() || depth > limits::k_max_tool_schema_depth) return nullptr;
    if (std::find(visited.begin(), visited.end(), &node) != visited.end()) return nullptr;
    visited.push_back(&node);
    const auto finish = [&](const Json* res) noexcept {
        visited.pop_back();
        return res;
    };

    if (const Json* ref = detail::get_field(node, "$ref"); ref != nullptr && ref->is_string()) {
        if (const Json* target = resolve_json_pointer(root, ref->get_ref<const std::string&>())) {
            if (const Json* found = walk_object_schema(*target, root, depth + 1, visited, on_props)) {
                return finish(found);
            }
        }
    }
    if (const Json* props = detail::get_field(node, "properties");
        props != nullptr && props->is_object()) {
        if (const Json* hit = on_props(*props)) return finish(hit);
    }
    for (const char* comb : {"allOf", "anyOf", "oneOf"}) {
        const Json* branches = detail::get_field(node, comb);
        if (branches == nullptr || !branches->is_array()) continue;
        for (const Json& branch : *branches) {
            if (const Json* found = walk_object_schema(branch, root, depth + 1, visited, on_props)) {
                return finish(found);
            }
        }
    }
    return finish(nullptr);
}

bool is_null_only_schema(const Json& schema, const Json* root, int depth,
                         std::vector<const Json*>& visited) {
    if (!schema.is_object() || depth > limits::k_max_tool_schema_depth) return false;
    if (std::find(visited.begin(), visited.end(), &schema) != visited.end()) return false;
    visited.push_back(&schema);
    const auto finish = [&](bool res) noexcept {
        visited.pop_back();
        return res;
    };
    if (const Json* ref = detail::get_field(schema, "$ref");
        ref != nullptr && ref->is_string() && root != nullptr) {
        if (const Json* target = resolve_json_pointer(*root, ref->get_ref<const std::string&>())) {
            return finish(is_null_only_schema(*target, root, depth + 1, visited));
        }
    }
    if (const Json* type = detail::get_field(schema, "type"); type != nullptr) {
        if (type->is_string()) return finish(*type == "null");
        if (type->is_array()) {
            return finish(!type->empty() &&
                          std::all_of(type->begin(), type->end(),
                                      [](const Json& t) { return t == "null"; }));
        }
    }
    if (const Json* c = detail::get_field(schema, "const"); c != nullptr) {
        return finish(c->is_null());
    }
    if (const Json* values = detail::get_field(schema, "enum");
        values != nullptr && values->is_array() && !values->empty()) {
        return finish(std::all_of(values->begin(), values->end(),
                                  [](const Json& v) { return v.is_null(); }));
    }
    return finish(false);
}

ParamKind classify_schema_impl(const Json& schema, const Json* root, int depth,
                               std::vector<const Json*>& visited) {
    if (!schema.is_object() || depth > limits::k_max_tool_schema_depth) return {};
    if (std::find(visited.begin(), visited.end(), &schema) != visited.end()) return {};
    visited.push_back(&schema);
    const auto finish = [&](ParamKind r) noexcept {
        visited.pop_back();
        return r;
    };

    const Json* nullable_field = detail::get_field(schema, "nullable");
    const bool nullable_flag =
        nullable_field != nullptr && nullable_field->is_boolean() && nullable_field->get<bool>();

    if (const Json* ref = detail::get_field(schema, "$ref");
        ref != nullptr && ref->is_string() && root != nullptr) {
        if (const Json* target = resolve_json_pointer(*root, ref->get_ref<const std::string&>())) {
            ParamKind sub = classify_schema_impl(*target, root, depth + 1, visited);
            if (sub.is_string) sub.is_nullable = sub.is_nullable || nullable_flag;
            return finish(sub);
        }
        return finish({});
    }

    const Json* type = detail::get_field(schema, "type");
    if (type != nullptr && type->is_string()) {
        return finish({*type == "string", *type == "string" && nullable_flag});
    }
    if (type != nullptr && type->is_array()) {
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& t : *type) {
            if (t == "null") has_null = true;
            else if (t == "string") has_str = true;
            else return finish({});
        }
        return finish({has_str, has_str && has_null});
    }
    if (const Json* all_of = detail::get_field(schema, "allOf");
        all_of != nullptr && all_of->is_array() && !all_of->empty()) {
        bool found_str = false;
        bool all_nullable = true;
        for (const Json& branch : *all_of) {
            if (!branch.is_object()) continue;
            const ParamKind sub = classify_schema_impl(branch, root, depth + 1, visited);
            if (sub.is_string) {
                found_str = true;
                all_nullable = all_nullable && sub.is_nullable;
            } else if (const Json* bt = detail::get_field(branch, "type");
                       bt != nullptr && bt->is_string() && *bt != "string") {
                return finish({});
            }
        }
        if (found_str) return finish({true, nullable_flag || all_nullable});
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        const Json* branches = detail::get_field(schema, union_key);
        if (branches == nullptr || !branches->is_array() || branches->empty()) continue;
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& branch : *branches) {
            if (!branch.is_object()) return finish({});
            if (is_null_only_schema(branch, root, depth + 1, visited)) {
                has_null = true;
                continue;
            }
            const ParamKind sub = classify_schema_impl(branch, root, depth + 1, visited);
            if (!sub.is_string) return finish({});
            has_str = true;
            has_null = has_null || sub.is_nullable;
        }
        return finish({has_str, has_str && has_null});
    }
    if (const Json* c = detail::get_field(schema, "const"); c != nullptr && c->is_string()) {
        return finish({true, nullable_flag});
    }
    const Json* values = detail::get_field(schema, "enum");
    if (type == nullptr && values != nullptr && values->is_array() && !values->empty()) {
        bool has_str = false;
        bool has_null = nullable_flag;
        for (const Json& v : *values) {
            if (v.is_null()) has_null = true;
            else if (v.is_string()) has_str = true;
            else return finish({});
        }
        return finish({has_str, has_str && has_null});
    }
    return finish({});
}

bool starts_with_or_is_prefix_of_tag(std::string_view tail, const TagToolSpec& spec) noexcept {
    for (const std::string_view tag : {spec.param_close, spec.invoke_close, spec.param_open}) {
        if (tag.empty()) continue;
        if (tail.starts_with(tag) || tag.starts_with(tail)) return true;
    }
    return false;
}

ToolSchemaView param_schema(const Json* root, std::string_view param) {
    if (root == nullptr) return {};
    std::vector<const Json*> visited;
    const std::string key(param);
    const Json* found = walk_object_schema(*root, *root, 0, visited, [&](const Json& props) -> const Json* {
        const auto it = props.find(key);
        return it == props.end() ? nullptr : &*it;
    });
    return {found, root};
}

}  // namespace

ToolSchemaView find_tool_param_schema(const Json& tools, std::string_view function,
                                      std::string_view param) {
    return param_schema(function_params_root(tools, function, false), param);
}

bool tool_has_schema_properties(const Json& tools, std::string_view function) {
    const Json* root = function_params_root(tools, function, false);
    if (root == nullptr) return false;
    std::vector<const Json*> visited;
    return walk_object_schema(*root, *root, 0, visited, [&](const Json& props) -> const Json* {
               return props.empty() ? nullptr : &props;
           }) != nullptr;
}

ParamKind classify_tool_param(const Json& tools, std::string_view function, std::string_view param,
                              std::optional<bool> attr) {
    if (attr.has_value()) return {*attr, false};
    const ToolSchemaView view = param_schema(function_params_root(tools, function, true), param);
    if (view.schema == nullptr) return {};
    std::vector<const Json*> visited;
    return classify_schema_impl(*view.schema, view.root, 0, visited);
}

bool may_be_nullable_literal(std::string_view raw, const TagToolSpec& spec) noexcept {
    if (spec.unwrap_param_newlines && raw.starts_with('\n')) raw.remove_prefix(1);
    raw = detail::lstrip_ascii_spaces(raw);
    if (raw.empty()) return true;
    constexpr std::string_view k_null = "null";
    constexpr std::string_view k_none = "None";
    if (raw.size() <= 4u) return k_null.starts_with(raw) || k_none.starts_with(raw);
    if (raw.starts_with(k_null) || raw.starts_with(k_none)) {
        const std::string_view tail = detail::lstrip_ascii_spaces(raw.substr(4));
        return tail.empty() || starts_with_or_is_prefix_of_tag(tail, spec);
    }
    return false;
}

std::string collapse_repeated_tool_name(const Json& tools, std::string_view name) {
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
        const Json* members = detail::get_field(tool, "tools");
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

std::string coerce_tool_args(const Json& tools, std::string_view function, std::string_view param,
                             std::string_view raw, bool force_non_string) {
    const ParamKind pk =
        force_non_string ? ParamKind{} : classify_tool_param(tools, function, param);
    if (pk.is_string) {
        if (pk.is_nullable) {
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

}  // namespace seppia::text
