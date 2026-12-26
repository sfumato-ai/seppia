#include "text/grammar.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "text/chat_frame.h"
#include "text/unicode.h"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::text {
namespace detail {

struct BacktickToken {
    int32_t id = 0;
    uint8_t leading_ticks = 0;
    bool all_ticks = false;
};

}  // namespace detail

namespace {

constexpr int64_t k_grammar_cache_max_bytes = int64_t{256} << 20;
constexpr int k_compiler_shards = 4;
constexpr int k_grammar_compiler_threads = 2;
constexpr int k_max_schema_depth = 64;
constexpr int k_max_additional_property_name_chars = 48;
constexpr const char* k_json_object_schema = R"({"type":"object"})";
constexpr const char* k_leading_ws_regex = R"([ \n\r\t]{0,4})";
constexpr int k_thinking_loop_window_tokens = 2048;

std::vector<std::size_t> build_kmp_lps(std::span<const int32_t> pattern) {
    std::vector<std::size_t> lps(pattern.size(), 0);
    std::size_t len = 0;
    for (std::size_t i = 1; i < pattern.size(); ++i) {
        while (len > 0 && pattern[i] != pattern[len]) len = lps[len - 1];
        if (pattern[i] == pattern[len]) ++len;
        lps[i] = len;
    }
    return lps;
}

std::size_t advance_kmp(std::span<const int32_t> pattern, std::span<const std::size_t> lps,
                        std::size_t pos, int32_t tok) noexcept {
    if (pattern.empty()) return 0;
    while (pos > 0 && tok != pattern[pos]) pos = lps[pos - 1];
    if (tok == pattern[pos]) ++pos;
    return pos;
}

struct PrefillTriggerMatch {
    bool is_matched = false;
    std::size_t tail_pos = 0;
};

PrefillTriggerMatch scan_prefill_trigger(std::span<const int32_t> prefill,
                                         std::span<const int32_t> pattern,
                                         std::span<const std::size_t> lps) noexcept {
    if (pattern.empty()) return PrefillTriggerMatch{true, 0};
    std::size_t pos = 0;
    for (const int32_t tok : prefill) {
        pos = advance_kmp(pattern, lps, pos, tok);
        if (pos == pattern.size()) return PrefillTriggerMatch{true, 0};
    }
    return PrefillTriggerMatch{false, pos};
}

bool contains_subsequence(std::span<const int32_t> haystack,
                          std::span<const int32_t> needle) noexcept {
    if (needle.empty() || needle.size() > haystack.size()) return false;
    return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end()) !=
           haystack.end();
}

bool ends_inside_think(std::span<const int32_t> prefill_ids, int32_t open_tok,
                       int32_t close_tok) noexcept {
    for (std::size_t i = prefill_ids.size(); i-- > 0;) {
        if (prefill_ids[i] == close_tok) return false;
        if (prefill_ids[i] == open_tok) return true;
    }
    return false;
}

bool is_object_schema(const nlohmann::ordered_json& node) {
    if (const auto t = node.find("type"); t != node.end()) {
        if (t->is_string()) return t->get_ref<const std::string&>() == "object";
        if (t->is_array()) {
            for (const auto& elem : *t) {
                if (elem.is_string() && elem.get_ref<const std::string&>() == "object") {
                    return true;
                }
            }
        }
    }
    return node.contains("properties") || node.contains("additionalProperties") ||
           node.contains("unevaluatedProperties");
}

bool allows_unbounded_additional_properties(const nlohmann::ordered_json& node, bool strict) {
    if (const auto ap = node.find("additionalProperties"); ap != node.end()) {
        if (ap->is_boolean()) return ap->get<bool>();
        return ap->is_object();
    }
    if (const auto up = node.find("unevaluatedProperties"); up != node.end()) {
        if (up->is_boolean()) return up->get<bool>();
        return up->is_object();
    }
    return !strict;
}

void normalize_schema_node(nlohmann::ordered_json& node, bool strict, int depth) {
    if (depth > k_max_schema_depth) {
        throw GrammarError("invalid response_format json_schema: maximum nesting depth exceeded");
    }
    if (!node.is_object()) return;
    if (strict) {
        if (const auto props = node.find("properties");
            props != node.end() && props->is_object() && props->empty() &&
            !node.contains("additionalProperties") && !node.contains("unevaluatedProperties")) {
            node["additionalProperties"] = true;
        }
    }
    if (is_object_schema(node) && !node.contains("propertyNames") &&
        !node.contains("patternProperties") &&
        allows_unbounded_additional_properties(node, strict)) {
        int max_key_chars = k_max_additional_property_name_chars;
        if (const auto props = node.find("properties"); props != node.end() && props->is_object()) {
            for (const auto& [k, v] : props->items()) {
                (void)v;
                max_key_chars = std::max(max_key_chars, static_cast<int>(k.size()));
            }
        }
        if (const auto req = node.find("required"); req != node.end() && req->is_array()) {
            for (const auto& elem : *req) {
                if (elem.is_string()) {
                    max_key_chars = std::max(
                        max_key_chars,
                        static_cast<int>(elem.get_ref<const std::string&>().size()));
                }
            }
        }
        node["propertyNames"] = nlohmann::ordered_json{{"maxLength", max_key_chars}};
    }
    for (const char* map_key : {"properties", "$defs", "definitions", "patternProperties"}) {
        if (const auto it = node.find(map_key); it != node.end() && it->is_object()) {
            for (auto& [k, v] : it->items()) {
                (void)k;
                normalize_schema_node(v, strict, depth + 1);
            }
        }
    }
    for (const char* obj_key :
         {"additionalProperties", "unevaluatedProperties", "items", "not", "if", "then", "else"}) {
        if (const auto it = node.find(obj_key); it != node.end() && it->is_object()) {
            normalize_schema_node(*it, strict, depth + 1);
        }
    }
    for (const char* arr_key : {"anyOf", "oneOf", "allOf", "prefixItems"}) {
        if (const auto it = node.find(arr_key); it != node.end() && it->is_array()) {
            for (auto& elem : *it) {
                normalize_schema_node(elem, strict, depth + 1);
            }
        }
    }
}

std::string prepare_schema_json(const std::string& raw_schema, bool strict) {
    nlohmann::ordered_json parsed;
    try {
        parsed = parse::json_checked<nlohmann::ordered_json>(raw_schema);
    } catch (const std::exception& e) {
        throw GrammarError(std::string("invalid response_format json_schema: ") + e.what());
    }
    if (!parsed.is_object()) {
        if (strict) {
            throw GrammarError(
                "invalid response_format json_schema: root schema must be an object");
        }
        return raw_schema;
    }
    normalize_schema_node(parsed, strict, 0);
    return parsed.dump();
}

uint64_t hash_ngram(const int32_t* tokens, int count) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ull;
        h *= 0x100000001b3ull;
    }
    return h;
}

bool contains_token(std::span<const int32_t> ids, int32_t target) noexcept {
    return std::find(ids.begin(), ids.end(), target) != ids.end();
}

void set_allowed_tokens(uint32_t* dst_words, int word_count, std::span<const int32_t> allowed) {
    std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
    for (const int32_t id : allowed) {
        if (id >= 0 && (id >> 5) < word_count) {
            dst_words[id >> 5] |= (uint32_t{1} << (id & 31));
        }
    }
}

void add_allowed_token(uint32_t* dst_words, int word_count, int32_t id) noexcept {
    if (id >= 0 && (id >> 5) < word_count) {
        dst_words[id >> 5] |= (uint32_t{1} << (id & 31));
    }
}

void clear_allowed_tokens(uint32_t* dst_words, int word_count,
                          std::span<const int32_t> disallowed) noexcept {
    for (const int32_t id : disallowed) {
        if (id >= 0 && (id >> 5) < word_count) {
            dst_words[id >> 5] &= ~(uint32_t{1} << (id & 31));
        }
    }
}

void set_all_valid_tokens(uint32_t* dst_words, int word_count, int vocab_size) noexcept {
    if (dst_words == nullptr || word_count <= 0) return;
    std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
    if (vocab_size <= 0) return;
    const int full_words = std::min(word_count, vocab_size >> 5);
    if (full_words > 0) {
        std::memset(dst_words, 0xFF, static_cast<std::size_t>(full_words) * sizeof(uint32_t));
    }
    const int rem_bits = vocab_size & 31;
    if (rem_bits > 0 && full_words < word_count) {
        dst_words[full_words] = (uint32_t{1} << static_cast<unsigned>(rem_bits)) - uint32_t{1};
    }
}

bool fill_matcher_bitmask(xgrammar::GrammarMatcher& matcher, int vocab_size, int bitmask_words,
                          uint32_t* dst_words, int word_count, bool materialize_all) {
    int64_t shape[1] = {static_cast<int64_t>(bitmask_words)};
    DLTensor tensor{};
    tensor.data = dst_words;
    tensor.device = DLDevice{kDLCPU, 0};
    tensor.ndim = 1;
    tensor.dtype = xgrammar::GetBitmaskDLType();
    tensor.shape = shape;

    const bool has_mask = matcher.FillNextTokenBitmask(&tensor);
    if (materialize_all || word_count > bitmask_words) {
        if (!has_mask) {
            std::memset(dst_words, 0xFF,
                        static_cast<std::size_t>(bitmask_words) * sizeof(uint32_t));
            const int rem = vocab_size & 31;
            if (rem != 0) dst_words[bitmask_words - 1] = (uint32_t{1} << rem) - 1u;
        }
        if (word_count > bitmask_words) {
            std::memset(dst_words + bitmask_words, 0,
                        static_cast<std::size_t>(word_count - bitmask_words) * sizeof(uint32_t));
        }
        return true;
    }
    return has_mask;
}

std::string escape_ebnf_literal(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char ch : s) {
        if (ch == '\\' || ch == '"') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

struct ToolEntry {
    std::string name;
    nlohmann::ordered_json parameters;
};

std::vector<ToolEntry> select_allowed_tools(const ToolChoice& choice,
                                            const nlohmann::ordered_json& tools) {
    std::vector<ToolEntry> out;
    if (!tools.is_array()) return out;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const auto fn = t.find("function");
        const nlohmann::ordered_json* obj =
            (fn != t.end() && fn->is_object()) ? &*fn : &t;
        const auto name_it = obj->find("name");
        if (name_it == obj->end() || !name_it->is_string()) continue;
        const std::string& name = name_it->get_ref<const std::string&>();
        if (name.empty()) continue;
        if (choice.kind == ToolChoiceKind::named && name != choice.function_name) continue;
        if (choice.kind == ToolChoiceKind::allowed_tools &&
            std::find(choice.allowed_names.begin(), choice.allowed_names.end(), name) ==
                choice.allowed_names.end()) {
            continue;
        }
        nlohmann::ordered_json params = nlohmann::ordered_json::object();
        if (const auto pit = obj->find("parameters"); pit != obj->end() && pit->is_object()) {
            params = *pit;
        }
        out.push_back(ToolEntry{name, std::move(params)});
    }
    return out;
}

std::string escape_ebnf_char_class_cp(std::string_view cp) {
    if (cp.size() == 1) {
        const char ch = cp[0];
        if (ch == '\\' || ch == ']' || ch == '^' || ch == '-' || ch == '$' || ch == '.' ||
            ch == '*' || ch == '+' || ch == '?' || ch == '(' || ch == ')' || ch == '[' ||
            ch == '{' || ch == '}' || ch == '|' || ch == '/') {
            return std::string{'\\', ch};
        }
        if (ch == '\n') return "\\n";
        if (ch == '\r') return "\\r";
        if (ch == '\t') return "\\t";
        if (ch == '\0') return "\\x00";
        return std::string{ch};
    }
    return std::string(cp);
}

std::string build_not_containing_rule(std::string_view stop, std::string_view rule_name) {
    std::vector<std::string_view> cps;
    for (std::size_t pos = 0; pos < stop.size();) {
        const auto cp = unicode::utf8_codepoint_at(stop, pos, "grammar stop");
        cps.push_back(stop.substr(pos, cp.length));
        pos += cp.length;
    }
    if (cps.empty()) return std::string(rule_name) + " ::= [^\\x00]*\n";
    const std::size_t n = cps.size();
    if (n == 1) {
        return std::string(rule_name) + " ::= [^" + escape_ebnf_char_class_cp(cps[0]) + "]*\n";
    }

    std::vector<std::size_t> lps(n, 0);
    for (std::size_t i = 1, len = 0; i < n; ++i) {
        while (len > 0 && cps[i] != cps[len]) len = lps[len - 1];
        if (cps[i] == cps[len]) ++len;
        lps[i] = len;
    }

    const auto kmp_next = [&](std::size_t state, std::string_view ch) -> std::size_t {
        while (state > 0 && ch != cps[state]) state = lps[state - 1];
        if (ch == cps[state]) ++state;
        return state;
    };

    const std::string pfx(rule_name);
    std::string rules;
    rules += pfx + " ::= " + pfx + "_0\n";
    rules += pfx + "_0 ::= [^" + escape_ebnf_char_class_cp(cps[0]) + "]* (\"\" | " +
             escape_ebnf_literal(cps[0]) + " " + pfx + "_1)\n";

    for (std::size_t q = 1; q < n; ++q) {
        std::vector<std::pair<std::string_view, std::size_t>> transitions;
        std::vector<std::string_view> excluded;
        excluded.push_back(cps[q]);
        if (q + 1 < n) transitions.emplace_back(cps[q], q + 1);

        std::size_t f = lps[q - 1];
        for (;;) {
            const std::string_view cand = cps[f];
            if (std::find(excluded.begin(), excluded.end(), cand) == excluded.end()) {
                const std::size_t ns = kmp_next(q, cand);
                if (ns > 0) {
                    excluded.push_back(cand);
                    if (ns < n) transitions.emplace_back(cand, ns);
                }
            }
            if (f == 0) break;
            f = lps[f - 1];
        }

        std::string cls;
        for (const std::string_view ex : excluded) cls += escape_ebnf_char_class_cp(ex);
        rules += pfx + "_" + std::to_string(q) + " ::= \"\" | [^" + cls + "] " + pfx + "_0";
        for (const auto& [ch, ns] : transitions) {
            rules += " | " + escape_ebnf_literal(ch) + " " + pfx + "_" + std::to_string(ns);
        }
        rules += "\n";
    }
    return rules;
}

enum class TagWrapMode : uint8_t { none, both, close_only };

std::string build_tag_tool_ebnf(const std::vector<ToolEntry>& tools,
                                const ChatFormat::GrammarSpec& spec, TagWrapMode wrap_mode,
                                bool parallel_tool_calls) {
    const TagToolSpec& ts = spec.tag_tools;
    if (!ts.active()) {
        throw GrammarError("inline tag tool_choice requires active TagToolSpec on ChatDialect");
    }
    std::string ebnf;
    if (wrap_mode == TagWrapMode::both) {
        if (parallel_tool_calls) {
            ebnf += "root ::= block (ws block)* ws\n";
            ebnf += "block ::= ws " + escape_ebnf_literal(spec.tool_open) +
                    " ws invoke (ws invoke)* ws " + escape_ebnf_literal(spec.tool_close) + "\n";
        } else {
            ebnf += "root ::= ws " + escape_ebnf_literal(spec.tool_open) + " ws invoke ws " +
                    escape_ebnf_literal(spec.tool_close) + " ws\n";
        }
    } else if (wrap_mode == TagWrapMode::close_only) {
        if (parallel_tool_calls) {
            ebnf += "root ::= ws invoke (ws invoke)* ws " + escape_ebnf_literal(spec.tool_close) +
                    "\n";
        } else {
            ebnf += "root ::= ws invoke ws " + escape_ebnf_literal(spec.tool_close) + "\n";
        }
    } else if (parallel_tool_calls) {
        ebnf += "root ::= ws invoke (ws invoke)* ws\n";
    } else {
        ebnf += "root ::= ws invoke ws\n";
    }
    ebnf += "invoke ::= " + escape_ebnf_literal(ts.invoke_open) + " fn_name " +
            escape_ebnf_literal(ts.invoke_name_close) + " \"\\n\" param* " +
            escape_ebnf_literal(ts.invoke_close) + "\n";
    ebnf += "fn_name ::= ";
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(tools[i].name);
    }
    ebnf += "\n";
    const bool has_typed_attrs =
        !ts.param_string_true_attr.empty() || !ts.param_string_false_attr.empty();
    const bool wrap_param_nl = ts.unwrap_param_newlines && !has_typed_attrs;
    const std::string val_body = wrap_param_nl ? " \"\\n\" param_val \"\\n\" " : " param_val ";
    if (has_typed_attrs) {
        ebnf += "param ::= " + escape_ebnf_literal(ts.param_open) + " param_name param_attr " +
                escape_ebnf_literal(ts.param_name_close) + val_body +
                escape_ebnf_literal(ts.param_close) + " \"\\n\"\n";
        ebnf += "param_attr ::= \"\"";
        if (!ts.param_string_true_attr.empty()) {
            ebnf += " | " + escape_ebnf_literal(ts.param_string_true_attr);
        }
        if (!ts.param_string_false_attr.empty()) {
            ebnf += " | " + escape_ebnf_literal(ts.param_string_false_attr);
        }
        ebnf += "\n";
    } else {
        ebnf += "param ::= " + escape_ebnf_literal(ts.param_open) + " param_name " +
                escape_ebnf_literal(ts.param_name_close) + val_body +
                escape_ebnf_literal(ts.param_close) + " \"\\n\"\n";
    }
    ebnf += "param_name ::= [A-Za-z0-9_.-]+\n";
    ebnf += build_not_containing_rule(ts.param_close, "param_val");
    ebnf += "ws ::= [ \\n\\r\\t]{0,4}\n";
    return ebnf;
}

nlohmann::ordered_json normalize_tool_args_schema(const ToolEntry& tool) {
    nlohmann::ordered_json args_schema = tool.parameters;
    if (!args_schema.is_object() || args_schema.empty()) {
        args_schema = nlohmann::ordered_json{{"type", "object"}};
    } else if (!args_schema.contains("type")) {
        args_schema["type"] = "object";
    }
    normalize_schema_node(args_schema, false, 0);
    return args_schema;
}

std::string build_json_tool_schema(const ToolEntry& tool) {
    nlohmann::ordered_json schema{
        {"type", "object"},
        {"properties",
         {{"name", {{"const", tool.name}}},
          {"args", normalize_tool_args_schema(tool)}}},
        {"required", nlohmann::ordered_json::array({"name", "args"})},
        {"additionalProperties", false},
    };
    return schema.dump();
}

std::string build_args_only_schema(const ToolEntry& tool) {
    return normalize_tool_args_schema(tool).dump();
}

std::string build_fn_name_ebnf(const std::vector<ToolEntry>& tools) {
    std::string ebnf = "root ::= ";
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(tools[i].name);
    }
    ebnf += "\n";
    return ebnf;
}

constexpr const char* k_call_id_ebnf = "root ::= [A-Za-z0-9_-]{1,64}\n";
constexpr const char* k_alnum9_call_id_ebnf = "root ::= [A-Za-z0-9]{9}\n";

std::string_view lstrip_ascii_spaces_view(std::string_view s) noexcept {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    return s;
}

std::string build_recipient_header_ebnf(const std::vector<ToolEntry>& tools,
                                        const ChatFormat::GrammarSpec& spec,
                                        std::string_view tool_text_channel,
                                        bool include_thinking, bool include_tool_text,
                                        bool allow_role_prefix) {
    const std::string_view full_pfx = spec.recipient_prefix;
    const std::string_view bare_pfx = lstrip_ascii_spaces_view(full_pfx);
    std::vector<std::string> prefixes;
    if (allow_role_prefix) {
        prefixes.push_back(full_pfx.empty() ? std::string("assistant")
                                            : "assistant" + std::string(full_pfx));
    }
    if (!full_pfx.empty()) prefixes.push_back(std::string(full_pfx));
    if (!bare_pfx.empty() && bare_pfx != full_pfx) prefixes.push_back(std::string(bare_pfx));
    if (prefixes.empty()) prefixes.emplace_back();

    const auto is_reserved = [&](std::string_view name) noexcept {
        return name.empty() ||
               (!spec.text_channel.empty() && name == spec.text_channel) ||
               (!tool_text_channel.empty() && name == tool_text_channel) ||
               (!spec.thinking_channel.empty() && name == spec.thinking_channel) ||
               (!spec.thinking_channel_alt.empty() && name == spec.thinking_channel_alt);
    };

    std::vector<std::string> recipients;
    const auto add_unique = [&](std::string val) {
        if (val.empty()) return;
        if (std::find(recipients.begin(), recipients.end(), val) == recipients.end()) {
            recipients.push_back(std::move(val));
        }
    };
    if (include_thinking) {
        if (!spec.thinking_channel.empty()) add_unique(std::string(spec.thinking_channel));
        if (!spec.thinking_channel_alt.empty()) add_unique(std::string(spec.thinking_channel_alt));
    }
    if (include_tool_text && !tool_text_channel.empty()) {
        add_unique(std::string(tool_text_channel));
    }
    for (const ToolEntry& entry : tools) {
        if (!is_reserved(entry.name)) add_unique(entry.name);
        if (entry.name.find('.') == std::string::npos) {
            add_unique("functions." + entry.name);
        }
    }
    if (!is_reserved("tool")) add_unique("tool");
    if (!is_reserved("tools")) add_unique("tools");

    std::string ebnf = "root ::= pfx recipient\npfx ::= ";
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(prefixes[i]);
    }
    ebnf += "\nrecipient ::= ";
    for (std::size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(recipients[i]);
    }
    ebnf += "\n";
    return ebnf;
}

bool is_ascii_whitespace_only(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    for (const char ch : sv) {
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') return false;
    }
    return true;
}

struct ConstraintConfig {
    int vocab_size = 0;
    std::vector<int32_t> trigger_sequence;
    std::size_t initial_trigger_pos = 0;
    std::vector<int32_t> alt_trigger_sequence;
    std::size_t initial_alt_trigger_pos = 0;
    bool start_active = true;
    std::vector<int32_t> prefix_tokens;
    std::optional<int32_t> soft_stop_token;
    std::vector<int32_t> hard_stop_ids;
    std::vector<int32_t> ws_token_ids;
    std::vector<detail::BacktickToken> bt_tokens;
    std::optional<std::vector<int>> override_stop_tokens;
    bool force_hard_stop_after_soft = true;
    bool loop_after_soft_stop = false;
    bool reset_to_dormant_after_soft = false;
    bool gate_trigger_on_think = false;
    bool initial_in_think = false;
    bool allow_think_turn = false;
    bool allow_optional_think = false;
    bool mask_hard_stops_while_dormant = false;
    bool allow_ws_before_prefix = false;
    const Tokenizer* tokenizer = nullptr;
    int32_t turn_open_token = -1;
    int32_t think_open_token = -1;
    int32_t think_close_token = -1;
    int32_t tool_channel_token = -1;
};

class GrammarConstraint final : public TokenConstraint {
  public:
    GrammarConstraint(const xgrammar::CompiledGrammar& compiled, ConstraintConfig cfg)
        : matcher_(compiled, cfg.override_stop_tokens),
          vocab_size_(cfg.vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(cfg.vocab_size)),
          trigger_sequence_(std::move(cfg.trigger_sequence)),
          trigger_lps_(build_kmp_lps(trigger_sequence_)),
          trigger_pos_(cfg.initial_trigger_pos),
          alt_trigger_sequence_(std::move(cfg.alt_trigger_sequence)),
          alt_trigger_lps_(build_kmp_lps(alt_trigger_sequence_)),
          alt_trigger_pos_(cfg.initial_alt_trigger_pos),
          prefix_tokens_(std::move(cfg.prefix_tokens)),
          soft_stop_token_(cfg.soft_stop_token),
          hard_stop_ids_(std::move(cfg.hard_stop_ids)),
          ws_token_ids_(std::move(cfg.ws_token_ids)),
          bt_tokens_(std::move(cfg.bt_tokens)),
          force_hard_stop_after_soft_(cfg.force_hard_stop_after_soft),
          loop_after_soft_stop_(cfg.loop_after_soft_stop),
          reset_to_dormant_after_soft_(cfg.reset_to_dormant_after_soft),
          gate_trigger_on_think_(cfg.gate_trigger_on_think),
          in_think_(cfg.initial_in_think),
          mask_hard_stops_while_dormant_(cfg.mask_hard_stops_while_dormant),
          allow_ws_before_prefix_(cfg.allow_ws_before_prefix),
          tokenizer_(cfg.tokenizer),
          turn_open_token_(cfg.turn_open_token),
          think_open_token_(cfg.think_open_token),
          think_close_token_(cfg.think_close_token),
          tool_channel_token_(cfg.tool_channel_token) {
        if (cfg.allow_think_turn) {
            phase_ = Phase::choose_turn_open;
        } else if (cfg.allow_optional_think && think_open_token_ >= 0) {
            phase_ = Phase::optional_think;
        } else if (!cfg.start_active) {
            phase_ = Phase::dormant;
        } else if (!prefix_tokens_.empty()) {
            phase_ = Phase::forcing_prefix;
        } else {
            phase_ = Phase::active;
        }
    }

    bool is_active() const noexcept override {
        if (phase_ == Phase::dormant && mask_hard_stops_while_dormant_ && !hard_stop_ids_.empty()) {
            return true;
        }
        return phase_ == Phase::choose_turn_open || phase_ == Phase::choose_turn_channel ||
               phase_ == Phase::optional_think || phase_ == Phase::probing_think_close ||
               phase_ == Phase::forcing_prefix || phase_ == Phase::active ||
               phase_ == Phase::between_calls || phase_ == Phase::forcing_stop;
    }

    bool may_activate_mid_round() const noexcept override {
        return phase_ == Phase::dormant || phase_ == Phase::optional_think ||
               phase_ == Phase::probing_think_close;
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::done) return false;
        if (phase_ == Phase::dormant) {
            if (!mask_hard_stops_while_dormant_ || hard_stop_ids_.empty()) return false;
            set_all_valid_tokens(dst_words, word_count, vocab_size_);
            clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            return true;
        }
        if (phase_ == Phase::choose_turn_open) {
            const int32_t allowed[1] = {turn_open_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            const int32_t allowed[2] = {think_open_token_, tool_channel_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::optional_think) {
            if (!prefix_tokens_.empty()) {
                const int32_t allowed[2] = {think_open_token_, prefix_tokens_[0]};
                set_allowed_tokens(dst_words, word_count, allowed);
                return true;
            }
            if (matcher_.IsTerminated()) return false;
            fill_matcher_bitmask(matcher_, vocab_size_, bitmask_words_, dst_words, word_count, true);
            add_allowed_token(dst_words, word_count, think_open_token_);
            return true;
        }
        if (phase_ == Phase::probing_think_close) {
            if (probe_consumed_tick_) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            } else if (!prefix_tokens_.empty()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
                add_allowed_token(dst_words, word_count, prefix_tokens_[0]);
                if (allow_ws_before_prefix_) {
                    for (const int32_t ws_id : ws_token_ids_) {
                        add_allowed_token(dst_words, word_count, ws_id);
                    }
                }
            } else if (!matcher_.IsTerminated()) {
                fill_matcher_bitmask(matcher_, vocab_size_, bitmask_words_, dst_words, word_count,
                                     true);
            } else {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            }
            for (const detail::BacktickToken bt : bt_tokens_) {
                if (bt.leading_ticks == probe_ticks_remaining_ ||
                    (bt.all_ticks && bt.leading_ticks < probe_ticks_remaining_)) {
                    add_allowed_token(dst_words, word_count, bt.id);
                }
            }
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            if (prefix_pos_ == 0 && allow_ws_before_prefix_ && ws_before_prefix_count_ < 4 &&
                !ws_token_ids_.empty()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
                add_allowed_token(dst_words, word_count, prefix_tokens_[0]);
                for (const int32_t ws_id : ws_token_ids_) {
                    add_allowed_token(dst_words, word_count, ws_id);
                }
                return true;
            }
            const int32_t allowed[1] = {prefix_tokens_[prefix_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::between_calls) {
            std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            for (const int32_t stop_id : hard_stop_ids_) {
                add_allowed_token(dst_words, word_count, stop_id);
            }
            if (!prefix_tokens_.empty()) {
                add_allowed_token(dst_words, word_count, prefix_tokens_[0]);
            }
            for (const int32_t ws_id : ws_token_ids_) {
                add_allowed_token(dst_words, word_count, ws_id);
            }
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            set_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            return true;
        }
        if (matcher_.IsTerminated()) return false;
        return fill_matcher_bitmask(matcher_, vocab_size_, bitmask_words_, dst_words, word_count,
                                    false);
    }

    bool try_accept(int32_t token) override {
        if (phase_ == Phase::choose_turn_open) {
            if (token != turn_open_token_) return false;
            history_.push_back(
                Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false, in_think_, -1});
            phase_ = Phase::choose_turn_channel;
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            if (token == tool_channel_token_) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                phase_ = Phase::active;
                return true;
            }
            if (token == think_open_token_) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                trigger_pos_ = 0;
                alt_trigger_pos_ = 0;
                phase_ = Phase::dormant;
                return true;
            }
            return false;
        }
        if (phase_ == Phase::optional_think) {
            if (token == think_open_token_) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                trigger_pos_ = 0;
                alt_trigger_pos_ = 0;
                phase_ = Phase::dormant;
                return true;
            }
            if (!prefix_tokens_.empty()) {
                if (token != prefix_tokens_[0]) return false;
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                prefix_pos_ = 1;
                phase_ = (prefix_pos_ >= prefix_tokens_.size()) ? Phase::active
                                                                : Phase::forcing_prefix;
                return true;
            }
            if (matcher_.IsTerminated() || !matcher_.AcceptToken(token)) return false;
            history_.push_back(
                Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, true, in_think_, -1});
            if (matcher_.IsTerminated()) {
                on_matcher_terminated(token);
            } else {
                phase_ = Phase::active;
            }
            return true;
        }
        if (phase_ == Phase::probing_think_close) {
            const detail::ThinkBacktickState prev_bt = think_bt_;
            const uint8_t prev_probe = probe_ticks_remaining_;
            const bool prev_consumed = probe_consumed_tick_;
            if (tokenizer_ != nullptr && !tokenizer_->is_special(token) &&
                !tokenizer_->is_added(token)) {
                const std::string_view bytes = tokenizer_->token_bytes_view(token);
                std::size_t ticks = 0;
                while (ticks < bytes.size() && bytes[ticks] == '`') ++ticks;
                if (ticks == static_cast<std::size_t>(prev_probe)) {
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt,
                                            ws_before_prefix_count_, prev_probe, prev_consumed});
                    think_bt_.advance(bytes);
                    probe_ticks_remaining_ = 0;
                    probe_consumed_tick_ = false;
                    phase_ = Phase::dormant;
                    return true;
                }
                if (ticks > 0u && bytes.size() == ticks &&
                    ticks < static_cast<std::size_t>(prev_probe)) {
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt,
                                            ws_before_prefix_count_, prev_probe, prev_consumed});
                    think_bt_.advance(bytes);
                    probe_ticks_remaining_ = static_cast<uint8_t>(prev_probe - ticks);
                    probe_consumed_tick_ = true;
                    return true;
                }
            }
            if (probe_consumed_tick_) return false;
            if (!prefix_tokens_.empty()) {
                if (allow_ws_before_prefix_ &&
                    std::binary_search(ws_token_ids_.begin(), ws_token_ids_.end(), token)) {
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt, ws_before_prefix_count_,
                                            prev_probe, prev_consumed});
                    think_bt_.reset();
                    probe_ticks_remaining_ = 0;
                    probe_consumed_tick_ = false;
                    prefix_pos_ = 0;
                    ws_before_prefix_count_ = 1;
                    phase_ = Phase::forcing_prefix;
                    return true;
                }
                if (token != prefix_tokens_[0]) return false;
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1, prev_bt, ws_before_prefix_count_,
                                        prev_probe, prev_consumed});
                think_bt_.reset();
                probe_ticks_remaining_ = 0;
                probe_consumed_tick_ = false;
                ws_before_prefix_count_ = 0;
                prefix_pos_ = 1;
                phase_ = prefix_pos_ >= prefix_tokens_.size() ? Phase::active
                                                              : Phase::forcing_prefix;
                return true;
            }
            int snap_idx = -1;
            if (matcher_.IsTerminated()) {
                snap_idx = static_cast<int>(snapshots_.size());
                snapshots_.push_back(matcher_.Fork());
                matcher_.Reset();
            }
            if (!matcher_.AcceptToken(token)) {
                if (snap_idx >= 0) {
                    matcher_ = std::move(snapshots_.back());
                    snapshots_.pop_back();
                }
                return false;
            }
            history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, true,
                                    in_think_, snap_idx, prev_bt, ws_before_prefix_count_,
                                    prev_probe, prev_consumed});
            think_bt_.reset();
            probe_ticks_remaining_ = 0;
            probe_consumed_tick_ = false;
            ws_before_prefix_count_ = 0;
            if (matcher_.IsTerminated()) {
                on_matcher_terminated(token);
            } else {
                phase_ = Phase::active;
            }
            return true;
        }
        if (phase_ == Phase::dormant) {
            if (mask_hard_stops_while_dormant_ && contains_token(hard_stop_ids_, token)) {
                return false;
            }
            const detail::ThinkBacktickState prev_bt = think_bt_;
            const bool is_waiting_think_close =
                think_close_token_ >= 0 &&
                (in_think_ ||
                 (trigger_sequence_.size() == 1u && trigger_sequence_[0] == think_close_token_));
            if (gate_trigger_on_think_) {
                if (think_open_token_ >= 0 && token == think_open_token_) {
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt,
                                            ws_before_prefix_count_});
                    in_think_ = true;
                    think_bt_.reset();
                    trigger_pos_ = 0;
                    alt_trigger_pos_ = 0;
                    return true;
                }
                if (think_close_token_ >= 0 && token == think_close_token_) {
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt,
                                            ws_before_prefix_count_});
                    if (!think_bt_.in_code_span_before_non_tick()) {
                        in_think_ = false;
                        think_bt_.reset();
                    } else if (tokenizer_ != nullptr) {
                        think_bt_.advance(tokenizer_->token_bytes_view(token));
                    }
                    trigger_pos_ = 0;
                    alt_trigger_pos_ = 0;
                    return true;
                }
                if (in_think_) {
                    if (tokenizer_ != nullptr && !tokenizer_->is_special(token)) {
                        think_bt_.advance(tokenizer_->token_bytes_view(token));
                    }
                    history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_,
                                            false, in_think_, -1, prev_bt,
                                            ws_before_prefix_count_});
                    return true;
                }
            }
            if ((reset_to_dormant_after_soft_ || gate_trigger_on_think_) &&
                contains_token(hard_stop_ids_, token)) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1, prev_bt, ws_before_prefix_count_});
                phase_ = Phase::done;
                return true;
            }
            if (is_waiting_think_close && !gate_trigger_on_think_) {
                if (token == think_close_token_ && tokenizer_ != nullptr) {
                    const uint8_t open_ticks = think_bt_.open_inline_ticks_at_end();
                    if (open_ticks > 0u) {
                        history_.push_back(Step{Phase::dormant, prefix_pos_, trigger_pos_,
                                                alt_trigger_pos_, false, in_think_, -1, prev_bt,
                                                ws_before_prefix_count_, probe_ticks_remaining_,
                                                probe_consumed_tick_});
                        think_bt_.advance(tokenizer_->token_bytes_view(think_close_token_));
                        phase_ = Phase::probing_think_close;
                        probe_ticks_remaining_ = open_ticks;
                        probe_consumed_tick_ = false;
                        return true;
                    }
                }
                if (token != think_close_token_ && tokenizer_ != nullptr &&
                    !tokenizer_->is_special(token)) {
                    think_bt_.advance(tokenizer_->token_bytes_view(token));
                }
            }
            const std::size_t prev_trig = trigger_pos_;
            const std::size_t prev_alt = alt_trigger_pos_;
            bool triggered = false;
            if (!trigger_sequence_.empty()) {
                trigger_pos_ = advance_kmp(trigger_sequence_, trigger_lps_, trigger_pos_, token);
                if (trigger_pos_ == trigger_sequence_.size()) triggered = true;
            }
            if (!alt_trigger_sequence_.empty()) {
                alt_trigger_pos_ =
                    advance_kmp(alt_trigger_sequence_, alt_trigger_lps_, alt_trigger_pos_, token);
                if (alt_trigger_pos_ == alt_trigger_sequence_.size()) triggered = true;
            }
            int snap_idx = -1;
            const int prev_ws = ws_before_prefix_count_;
            if (triggered) {
                if (matcher_.IsTerminated()) {
                    snap_idx = static_cast<int>(snapshots_.size());
                    snapshots_.push_back(matcher_.Fork());
                    matcher_.Reset();
                }
                trigger_pos_ = 0;
                alt_trigger_pos_ = 0;
                prefix_pos_ = 0;
                ws_before_prefix_count_ = 0;
                think_bt_.reset();
                phase_ = prefix_tokens_.empty() ? Phase::active : Phase::forcing_prefix;
            }
            history_.push_back(Step{Phase::dormant, prefix_pos_, prev_trig, prev_alt, false,
                                    in_think_, snap_idx, prev_bt, prev_ws});
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            if (prefix_pos_ == 0 && allow_ws_before_prefix_ && ws_before_prefix_count_ < 4 &&
                std::binary_search(ws_token_ids_.begin(), ws_token_ids_.end(), token)) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1, think_bt_, ws_before_prefix_count_});
                ++ws_before_prefix_count_;
                return true;
            }
            if (token != prefix_tokens_[prefix_pos_]) return false;
            history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                    in_think_, -1, think_bt_, ws_before_prefix_count_});
            ++prefix_pos_;
            if (prefix_pos_ >= prefix_tokens_.size()) phase_ = Phase::active;
            return true;
        }
        if (phase_ == Phase::active) {
            if (matcher_.IsTerminated() || !matcher_.AcceptToken(token)) return false;
            history_.push_back(
                Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, true, in_think_, -1});
            if (matcher_.IsTerminated()) {
                on_matcher_terminated(token);
            }
            return true;
        }
        if (phase_ == Phase::between_calls) {
            if (contains_token(hard_stop_ids_, token)) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                phase_ = Phase::done;
                return true;
            }
            if (!prefix_tokens_.empty() && token == prefix_tokens_[0]) {
                const int snap_idx = static_cast<int>(snapshots_.size());
                snapshots_.push_back(matcher_.Fork());
                matcher_.Reset();
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, snap_idx});
                prefix_pos_ = 1;
                phase_ = (prefix_pos_ >= prefix_tokens_.size()) ? Phase::active
                                                                : Phase::forcing_prefix;
                return true;
            }
            if (std::binary_search(ws_token_ids_.begin(), ws_token_ids_.end(), token)) {
                history_.push_back(Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false,
                                        in_think_, -1});
                return true;
            }
            return false;
        }
        if (phase_ == Phase::forcing_stop) {
            if (!contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(
                Step{phase_, prefix_pos_, trigger_pos_, alt_trigger_pos_, false, in_think_, -1});
            phase_ = Phase::done;
            return true;
        }
        return false;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "grammar: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "grammar: rollback mark out of range");
        for (int i = cur; i-- > mark;) {
            const Step& s = history_[static_cast<std::size_t>(i)];
            if (s.snapshot_idx >= 0) {
                SEPPIA_CHECK(s.snapshot_idx < static_cast<int>(snapshots_.size()),
                             "grammar: invalid rollback snapshot");
                matcher_ = std::move(snapshots_[static_cast<std::size_t>(s.snapshot_idx)]);
                snapshots_.erase(snapshots_.begin() + static_cast<std::ptrdiff_t>(s.snapshot_idx),
                                 snapshots_.end());
            } else if (s.matcher_advanced) {
                matcher_.Rollback(1);
            }
            phase_ = s.prev_phase;
            prefix_pos_ = s.prev_prefix_pos;
            trigger_pos_ = s.prev_trigger_pos;
            alt_trigger_pos_ = s.prev_alt_trigger_pos;
            in_think_ = s.prev_in_think;
            think_bt_ = s.prev_think_bt;
            ws_before_prefix_count_ = s.prev_ws_before_prefix_count;
            probe_ticks_remaining_ = s.prev_probe_ticks_remaining;
            probe_consumed_tick_ = s.prev_probe_consumed_tick;
        }
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    enum class Phase : uint8_t {
        choose_turn_open,
        choose_turn_channel,
        optional_think,
        dormant,
        probing_think_close,
        forcing_prefix,
        active,
        between_calls,
        forcing_stop,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::dormant;
        std::size_t prev_prefix_pos = 0;
        std::size_t prev_trigger_pos = 0;
        std::size_t prev_alt_trigger_pos = 0;
        bool matcher_advanced = false;
        bool prev_in_think = false;
        int snapshot_idx = -1;
        detail::ThinkBacktickState prev_think_bt{};
        int prev_ws_before_prefix_count = 0;
        uint8_t prev_probe_ticks_remaining = 0;
        bool prev_probe_consumed_tick = false;
    };

    void on_matcher_terminated(int32_t token) noexcept {
        const bool hit_soft =
            (!soft_stop_token_.has_value() && !contains_token(hard_stop_ids_, token)) ||
            (soft_stop_token_.has_value() && token == *soft_stop_token_);
        if (reset_to_dormant_after_soft_ && hit_soft) {
            phase_ = Phase::dormant;
        } else if (loop_after_soft_stop_ && soft_stop_token_.has_value() &&
                   token == *soft_stop_token_ && !prefix_tokens_.empty()) {
            phase_ = Phase::between_calls;
        } else if (force_hard_stop_after_soft_ && hit_soft && !hard_stop_ids_.empty()) {
            phase_ = Phase::forcing_stop;
        } else {
            phase_ = Phase::done;
        }
    }

    xgrammar::GrammarMatcher matcher_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    std::vector<int32_t> trigger_sequence_;
    std::vector<std::size_t> trigger_lps_;
    std::size_t trigger_pos_ = 0;
    std::vector<int32_t> alt_trigger_sequence_;
    std::vector<std::size_t> alt_trigger_lps_;
    std::size_t alt_trigger_pos_ = 0;
    std::vector<int32_t> prefix_tokens_;
    std::size_t prefix_pos_ = 0;
    std::optional<int32_t> soft_stop_token_;
    std::vector<int32_t> hard_stop_ids_;
    std::vector<int32_t> ws_token_ids_;
    std::vector<detail::BacktickToken> bt_tokens_;
    bool force_hard_stop_after_soft_ = true;
    bool loop_after_soft_stop_ = false;
    bool reset_to_dormant_after_soft_ = false;
    bool gate_trigger_on_think_ = false;
    bool in_think_ = false;
    bool mask_hard_stops_while_dormant_ = false;
    bool allow_ws_before_prefix_ = false;
    const Tokenizer* tokenizer_ = nullptr;
    int32_t turn_open_token_ = -1;
    int32_t think_open_token_ = -1;
    int32_t think_close_token_ = -1;
    int32_t tool_channel_token_ = -1;
    Phase phase_ = Phase::dormant;
    detail::ThinkBacktickState think_bt_{};
    int ws_before_prefix_count_ = 0;
    uint8_t probe_ticks_remaining_ = 0;
    bool probe_consumed_tick_ = false;
    std::vector<Step> history_;
    std::vector<xgrammar::GrammarMatcher> snapshots_;
};

class ControlTokenToolConstraint final : public TokenConstraint {
  public:
    struct Config {
        int vocab_size = 0;
        const Tokenizer* tokenizer = nullptr;
        std::vector<std::string> tool_names;
        int32_t tool_open_token = -1;
        int32_t tool_args_token = -1;
        std::optional<int32_t> tool_call_id_token;
        std::vector<int32_t> hard_stop_ids;
        std::vector<int32_t> ws_token_ids;
        bool parallel_tool_calls = true;
        bool allow_optional_think = false;
        bool start_dormant = false;
        bool auto_mode = false;
        bool initial_in_think = false;
        int32_t think_open_token = -1;
        int32_t think_close_token = -1;
    };

    ControlTokenToolConstraint(const xgrammar::CompiledGrammar& fn_name_compiled,
                               const xgrammar::CompiledGrammar& call_id_compiled,
                               const std::vector<xgrammar::CompiledGrammar>& args_compiled,
                               Config cfg)
        : fn_name_matcher_(fn_name_compiled),
          call_id_matcher_(call_id_compiled),
          vocab_size_(cfg.vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(cfg.vocab_size)),
          tokenizer_(cfg.tokenizer),
          tool_names_(std::move(cfg.tool_names)),
          tool_open_token_(cfg.tool_open_token),
          tool_args_token_(cfg.tool_args_token),
          tool_call_id_token_(cfg.tool_call_id_token),
          hard_stop_ids_(std::move(cfg.hard_stop_ids)),
          ws_token_ids_(std::move(cfg.ws_token_ids)),
          parallel_tool_calls_(cfg.parallel_tool_calls),
          auto_mode_(cfg.auto_mode),
          in_think_(cfg.initial_in_think),
          think_open_token_(cfg.think_open_token),
          think_close_token_(cfg.think_close_token) {
        args_matchers_.reserve(args_compiled.size());
        for (const auto& cg : args_compiled) {
            args_matchers_.emplace_back(cg);
        }
        if (auto_mode_) {
            phase_ = Phase::dormant;
        } else if (cfg.allow_optional_think && think_open_token_ >= 0 && think_close_token_ >= 0) {
            phase_ = Phase::optional_think;
        } else if (cfg.start_dormant && think_close_token_ >= 0) {
            phase_ = Phase::dormant;
        } else {
            phase_ = Phase::tool_open;
        }
    }

    bool is_active() const noexcept override {
        if (phase_ == Phase::dormant && !auto_mode_ && !hard_stop_ids_.empty()) return true;
        return phase_ != Phase::dormant && phase_ != Phase::done;
    }

    bool may_activate_mid_round() const noexcept override {
        return phase_ == Phase::dormant || phase_ == Phase::optional_think;
    }

    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == Phase::tool_open && tool_open_token_ >= 0) {
            return std::span<const int32_t>(&tool_open_token_, 1);
        }
        return {};
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::done) return false;
        if (phase_ == Phase::dormant) {
            if (auto_mode_ || hard_stop_ids_.empty()) return false;
            set_all_valid_tokens(dst_words, word_count, vocab_size_);
            clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            return true;
        }
        if (phase_ == Phase::optional_think) {
            const int32_t allowed[2] = {think_open_token_, tool_open_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::tool_open) {
            const int32_t allowed[1] = {tool_open_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::fn_name) {
            if (fn_name_matcher_.IsTerminated()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            } else {
                fill_matcher_bitmask(fn_name_matcher_, vocab_size_, bitmask_words_, dst_words,
                                     word_count, true);
            }
            clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            if (fn_name_matcher_.IsCompleted() && find_tool_index(fn_name_buf_) >= 0) {
                add_allowed_token(dst_words, word_count, tool_args_token_);
                if (tool_call_id_token_.has_value()) {
                    add_allowed_token(dst_words, word_count, *tool_call_id_token_);
                }
            }
            return true;
        }
        if (phase_ == Phase::call_id) {
            if (call_id_matcher_.IsTerminated()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            } else {
                fill_matcher_bitmask(call_id_matcher_, vocab_size_, bitmask_words_, dst_words,
                                     word_count, true);
            }
            clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            if (call_id_matcher_.IsCompleted()) {
                add_allowed_token(dst_words, word_count, tool_args_token_);
            }
            return true;
        }
        if (phase_ == Phase::args) {
            SEPPIA_CHECK(active_tool_idx_ >= 0 &&
                             active_tool_idx_ < static_cast<int>(args_matchers_.size()),
                         "grammar: invalid active tool index");
            xgrammar::GrammarMatcher& am =
                args_matchers_[static_cast<std::size_t>(active_tool_idx_)];
            if (am.IsTerminated()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            } else {
                fill_matcher_bitmask(am, vocab_size_, bitmask_words_, dst_words, word_count, true);
            }
            if (am.IsCompleted()) {
                add_post_call_tokens(dst_words, word_count);
            } else {
                clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            }
            return true;
        }
        std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
        add_post_call_tokens(dst_words, word_count);
        return true;
    }

    bool try_accept(int32_t token) override {
        if (phase_ == Phase::optional_think) {
            if (token == think_open_token_) {
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, -1});
                phase_ = Phase::dormant;
                return true;
            }
            if (token == tool_open_token_) {
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, -1});
                phase_ = Phase::fn_name;
                return true;
            }
            return false;
        }
        if (phase_ == Phase::dormant) {
            if (!auto_mode_ && contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                    MatcherKind::none, in_think_, -1});
            if (auto_mode_) {
                if (think_open_token_ >= 0 && token == think_open_token_) {
                    in_think_ = true;
                } else if (think_close_token_ >= 0 && token == think_close_token_) {
                    in_think_ = false;
                } else if (contains_token(hard_stop_ids_, token)) {
                    phase_ = Phase::done;
                } else if (!in_think_ && token == tool_open_token_) {
                    phase_ = Phase::fn_name;
                }
            } else if (token == think_close_token_) {
                phase_ = Phase::tool_open;
            }
            return true;
        }
        if (phase_ == Phase::tool_open) {
            if (token != tool_open_token_) return false;
            history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                    MatcherKind::none, in_think_, -1});
            phase_ = Phase::fn_name;
            return true;
        }
        if (phase_ == Phase::fn_name) {
            if (contains_token(hard_stop_ids_, token)) return false;
            if (fn_name_matcher_.IsCompleted()) {
                const int idx = find_tool_index(fn_name_buf_);
                if (idx >= 0 && tool_call_id_token_.has_value() && token == *tool_call_id_token_) {
                    history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                            MatcherKind::none, in_think_, -1});
                    active_tool_idx_ = idx;
                    phase_ = Phase::call_id;
                    return true;
                }
                if (idx >= 0 && token == tool_args_token_) {
                    history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                            MatcherKind::none, in_think_, -1});
                    active_tool_idx_ = idx;
                    phase_ = Phase::args;
                    return true;
                }
            }
            if (fn_name_matcher_.IsTerminated() || !fn_name_matcher_.AcceptToken(token)) {
                return false;
            }
            const std::size_t prev_len = fn_name_buf_.size();
            fn_name_buf_.append(tokenizer_->token_bytes_view(token));
            history_.push_back(
                Step{phase_, active_tool_idx_, prev_len, MatcherKind::fn_name, in_think_, -1});
            return true;
        }
        if (phase_ == Phase::call_id) {
            if (contains_token(hard_stop_ids_, token)) return false;
            if (call_id_matcher_.IsCompleted() && token == tool_args_token_) {
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, -1});
                phase_ = Phase::args;
                return true;
            }
            if (call_id_matcher_.IsTerminated() || !call_id_matcher_.AcceptToken(token)) {
                return false;
            }
            history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                    MatcherKind::call_id, in_think_, -1});
            return true;
        }
        if (phase_ == Phase::args) {
            xgrammar::GrammarMatcher& am =
                args_matchers_[static_cast<std::size_t>(active_tool_idx_)];
            if (am.IsCompleted()) {
                if (contains_token(hard_stop_ids_, token)) {
                    history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                            MatcherKind::none, in_think_, -1});
                    phase_ = Phase::done;
                    return true;
                }
                if (parallel_tool_calls_ && token == tool_open_token_) {
                    const int snap_idx = save_call_snapshot();
                    history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                            MatcherKind::none, in_think_, snap_idx});
                    reset_for_next_call();
                    return true;
                }
                if (parallel_tool_calls_ && is_ws_token(token)) {
                    history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                            MatcherKind::none, in_think_, -1});
                    phase_ = Phase::between_calls;
                    return true;
                }
            }
            if (contains_token(hard_stop_ids_, token) || am.IsTerminated() ||
                !am.AcceptToken(token)) {
                return false;
            }
            history_.push_back(
                Step{phase_, active_tool_idx_, fn_name_buf_.size(), MatcherKind::args, in_think_,
                     -1});
            return true;
        }
        if (phase_ == Phase::between_calls) {
            if (contains_token(hard_stop_ids_, token)) {
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, -1});
                phase_ = Phase::done;
                return true;
            }
            if (parallel_tool_calls_ && token == tool_open_token_) {
                const int snap_idx = save_call_snapshot();
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, snap_idx});
                reset_for_next_call();
                return true;
            }
            if (parallel_tool_calls_ && is_ws_token(token)) {
                history_.push_back(Step{phase_, active_tool_idx_, fn_name_buf_.size(),
                                        MatcherKind::none, in_think_, -1});
                return true;
            }
            return false;
        }
        return false;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "grammar: accepted token violates active tool constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "grammar: rollback mark out of range");
        for (int i = cur; i-- > mark;) {
            const Step& s = history_[static_cast<std::size_t>(i)];
            if (s.snapshot_idx >= 0) {
                restore_call_snapshot(s.snapshot_idx);
            } else if (s.matcher_kind == MatcherKind::fn_name) {
                fn_name_matcher_.Rollback(1);
                fn_name_buf_.resize(s.prev_fn_name_len);
            } else if (s.matcher_kind == MatcherKind::call_id) {
                call_id_matcher_.Rollback(1);
            } else if (s.matcher_kind == MatcherKind::args) {
                args_matchers_[static_cast<std::size_t>(s.prev_tool_idx)].Rollback(1);
            }
            phase_ = s.prev_phase;
            active_tool_idx_ = s.prev_tool_idx;
            in_think_ = s.prev_in_think;
        }
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    enum class Phase : uint8_t {
        optional_think,
        dormant,
        tool_open,
        fn_name,
        call_id,
        args,
        between_calls,
        done,
    };

    enum class MatcherKind : uint8_t { none, fn_name, call_id, args };

    struct Step {
        Phase prev_phase = Phase::tool_open;
        int prev_tool_idx = -1;
        std::size_t prev_fn_name_len = 0;
        MatcherKind matcher_kind = MatcherKind::none;
        bool prev_in_think = false;
        int snapshot_idx = -1;
    };

    struct CallSnapshot {
        std::string fn_name_buf;
        int tool_idx = -1;
        xgrammar::GrammarMatcher fn_name_matcher{xgrammar::NullObj{}};
        xgrammar::GrammarMatcher call_id_matcher{xgrammar::NullObj{}};
        std::optional<xgrammar::GrammarMatcher> args_matcher;
    };

    int find_tool_index(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < tool_names_.size(); ++i) {
            if (tool_names_[i] == name) return static_cast<int>(i);
        }
        return -1;
    }

    bool is_ws_token(int32_t token) const noexcept {
        return std::binary_search(ws_token_ids_.begin(), ws_token_ids_.end(), token);
    }

    void add_post_call_tokens(uint32_t* dst_words, int word_count) const noexcept {
        for (const int32_t stop_id : hard_stop_ids_) {
            add_allowed_token(dst_words, word_count, stop_id);
        }
        if (parallel_tool_calls_) {
            add_allowed_token(dst_words, word_count, tool_open_token_);
            for (const int32_t ws_id : ws_token_ids_) {
                add_allowed_token(dst_words, word_count, ws_id);
            }
        }
    }

    int save_call_snapshot() {
        std::optional<xgrammar::GrammarMatcher> am;
        if (active_tool_idx_ >= 0 && active_tool_idx_ < static_cast<int>(args_matchers_.size())) {
            am.emplace(args_matchers_[static_cast<std::size_t>(active_tool_idx_)].Fork());
        }
        snapshots_.push_back(CallSnapshot{
            .fn_name_buf = fn_name_buf_,
            .tool_idx = active_tool_idx_,
            .fn_name_matcher = fn_name_matcher_.Fork(),
            .call_id_matcher = call_id_matcher_.Fork(),
            .args_matcher = std::move(am),
        });
        return static_cast<int>(snapshots_.size()) - 1;
    }

    void reset_for_next_call() {
        fn_name_matcher_.Reset();
        call_id_matcher_.Reset();
        if (active_tool_idx_ >= 0 && active_tool_idx_ < static_cast<int>(args_matchers_.size())) {
            args_matchers_[static_cast<std::size_t>(active_tool_idx_)].Reset();
        }
        fn_name_buf_.clear();
        active_tool_idx_ = -1;
        phase_ = Phase::fn_name;
    }

    void restore_call_snapshot(int idx) {
        SEPPIA_CHECK(idx >= 0 && idx < static_cast<int>(snapshots_.size()),
                     "grammar: invalid call snapshot");
        CallSnapshot& snap = snapshots_[static_cast<std::size_t>(idx)];
        fn_name_buf_ = std::move(snap.fn_name_buf);
        fn_name_matcher_ = std::move(snap.fn_name_matcher);
        call_id_matcher_ = std::move(snap.call_id_matcher);
        if (snap.args_matcher.has_value() && snap.tool_idx >= 0 &&
            snap.tool_idx < static_cast<int>(args_matchers_.size())) {
            args_matchers_[static_cast<std::size_t>(snap.tool_idx)] =
                std::move(*snap.args_matcher);
        }
        snapshots_.resize(static_cast<std::size_t>(idx));
    }

    xgrammar::GrammarMatcher fn_name_matcher_;
    xgrammar::GrammarMatcher call_id_matcher_;
    std::vector<xgrammar::GrammarMatcher> args_matchers_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    const Tokenizer* tokenizer_ = nullptr;
    std::vector<std::string> tool_names_;
    int32_t tool_open_token_ = -1;
    int32_t tool_args_token_ = -1;
    std::optional<int32_t> tool_call_id_token_;
    std::vector<int32_t> hard_stop_ids_;
    std::vector<int32_t> ws_token_ids_;
    bool parallel_tool_calls_ = true;
    bool auto_mode_ = false;
    bool in_think_ = false;
    int32_t think_open_token_ = -1;
    int32_t think_close_token_ = -1;
    Phase phase_ = Phase::tool_open;
    int active_tool_idx_ = -1;
    std::string fn_name_buf_;
    std::vector<Step> history_;
    std::vector<CallSnapshot> snapshots_;
};

class RecipientToolConstraint final : public TokenConstraint {
  public:
    struct Config {
        int vocab_size = 0;
        const Tokenizer* tokenizer = nullptr;
        int32_t message_sep_token = -1;
        std::optional<int32_t> turn_open_token;
        std::optional<int32_t> soft_stop_token;
        std::vector<int32_t> hard_stop_ids;
        std::string_view recipient_prefix;
        std::string_view thinking_channel;
        std::string_view thinking_channel_alt;
        std::string_view tool_text_channel;
        std::vector<std::string> tool_names;
        bool enable_thinking = false;
        bool parallel_tool_calls = true;
        bool allow_bare_recipient_switch = false;
    };

    RecipientToolConstraint(const xgrammar::CompiledGrammar& initial_header_compiled,
                            const xgrammar::CompiledGrammar& post_think_start_header_compiled,
                            const xgrammar::CompiledGrammar& post_think_bare_header_compiled,
                            const xgrammar::CompiledGrammar& post_start_header_compiled,
                            const xgrammar::CompiledGrammar& bare_tool_header_compiled,
                            const xgrammar::CompiledGrammar& any_body_compiled,
                            const std::vector<xgrammar::CompiledGrammar>& per_tool_body_compiled,
                            Config cfg, std::span<const int32_t> prefill_ids)
        : initial_header_matcher_(initial_header_compiled),
          post_think_start_header_matcher_(post_think_start_header_compiled),
          post_think_bare_header_matcher_(post_think_bare_header_compiled),
          post_start_header_matcher_(post_start_header_compiled),
          bare_tool_header_matcher_(bare_tool_header_compiled),
          any_body_matcher_(any_body_compiled),
          vocab_size_(cfg.vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(cfg.vocab_size)),
          tokenizer_(cfg.tokenizer),
          message_sep_token_(cfg.message_sep_token),
          turn_open_token_(cfg.turn_open_token),
          soft_stop_token_(cfg.soft_stop_token),
          hard_stop_ids_(std::move(cfg.hard_stop_ids)),
          recipient_prefix_(cfg.recipient_prefix),
          thinking_channel_(cfg.thinking_channel),
          thinking_channel_alt_(cfg.thinking_channel_alt),
          tool_text_channel_(cfg.tool_text_channel),
          tool_names_(std::move(cfg.tool_names)),
          enable_thinking_(cfg.enable_thinking),
          parallel_tool_calls_(cfg.parallel_tool_calls),
          allow_bare_recipient_switch_(cfg.allow_bare_recipient_switch) {
        per_tool_body_matchers_.reserve(per_tool_body_compiled.size());
        for (const auto& cg : per_tool_body_compiled) {
            per_tool_body_matchers_.emplace_back(cg);
        }
        if (!prefill_ids.empty() && prefill_ids.back() == message_sep_token_) {
            const std::string prefill_text =
                tokenizer_->decode_lossy(prefill_ids.subspan(0, prefill_ids.size() - 1));
            if (enable_thinking_ && is_thinking_header(prefill_text)) {
                phase_ = Phase::thinking_body;
            } else if (is_tool_text_header(prefill_text)) {
                phase_ = Phase::commentary_body;
            } else {
                active_tool_idx_ = resolve_tool_index(extract_recipient(prefill_text));
                phase_ = Phase::tool_body;
            }
        } else {
            phase_ = Phase::initial_header;
        }
    }

    bool is_active() const noexcept override { return phase_ != Phase::done; }

    bool may_activate_mid_round() const noexcept override { return false; }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::done) return false;
        if (phase_ == Phase::initial_header) {
            return fill_header_bitmask(initial_header_matcher_, dst_words, word_count);
        }
        if (phase_ == Phase::post_think_start_header) {
            return fill_header_bitmask(post_think_start_header_matcher_, dst_words, word_count);
        }
        if (phase_ == Phase::post_think_bare_header) {
            return fill_header_bitmask(post_think_bare_header_matcher_, dst_words, word_count);
        }
        if (phase_ == Phase::post_start_header) {
            return fill_header_bitmask(post_start_header_matcher_, dst_words, word_count);
        }
        if (phase_ == Phase::bare_tool_header) {
            return fill_header_bitmask(bare_tool_header_matcher_, dst_words, word_count);
        }
        if (phase_ == Phase::thinking_body || phase_ == Phase::commentary_body) {
            std::memset(dst_words, 0xFF,
                        static_cast<std::size_t>(bitmask_words_) * sizeof(uint32_t));
            const int rem = vocab_size_ & 31;
            if (rem != 0) dst_words[bitmask_words_ - 1] = (uint32_t{1} << rem) - 1u;
            if (word_count > bitmask_words_) {
                std::memset(dst_words + bitmask_words_, 0,
                            static_cast<std::size_t>(word_count - bitmask_words_) *
                                sizeof(uint32_t));
            }
            clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            if (message_sep_token_ >= 0) {
                const int32_t tok[1] = {message_sep_token_};
                clear_allowed_tokens(dst_words, word_count, tok);
            }
            return true;
        }
        if (phase_ == Phase::after_think_eom || phase_ == Phase::after_commentary_eom ||
            phase_ == Phase::after_tool_eom) {
            xgrammar::GrammarMatcher& bare_matcher =
                phase_ == Phase::after_think_eom ? post_think_bare_header_matcher_
                                                 : bare_tool_header_matcher_;
            if (allow_bare_recipient_switch_ && !bare_matcher.IsTerminated()) {
                fill_matcher_bitmask(bare_matcher, vocab_size_, bitmask_words_,
                                     dst_words, word_count, true);
                clear_control_tokens(dst_words, word_count);
            } else {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            }
            if (phase_ == Phase::after_tool_eom) {
                for (const int32_t stop_id : hard_stop_ids_) {
                    add_allowed_token(dst_words, word_count, stop_id);
                }
            }
            if (turn_open_token_.has_value()) {
                add_allowed_token(dst_words, word_count, *turn_open_token_);
            }
            return true;
        }
        if (phase_ == Phase::tool_body) {
            xgrammar::GrammarMatcher& body = active_body_matcher();
            if (body.IsTerminated()) {
                std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
            } else {
                fill_matcher_bitmask(body, vocab_size_, bitmask_words_, dst_words, word_count,
                                     true);
            }
            clear_control_tokens(dst_words, word_count);
            if (body.IsCompleted()) {
                for (const int32_t stop_id : hard_stop_ids_) {
                    add_allowed_token(dst_words, word_count, stop_id);
                }
                if (soft_stop_token_.has_value()) {
                    add_allowed_token(dst_words, word_count, *soft_stop_token_);
                }
            }
            return true;
        }
        set_allowed_tokens(dst_words, word_count, hard_stop_ids_);
        return true;
    }

    bool try_accept(int32_t token) override {
        if (phase_ == Phase::initial_header) {
            return accept_header_token(initial_header_matcher_, MatcherKind::initial_header, token,
                                       enable_thinking_, !tool_text_channel_.empty());
        }
        if (phase_ == Phase::post_think_start_header) {
            return accept_header_token(post_think_start_header_matcher_,
                                       MatcherKind::post_think_start_header, token, false,
                                       !tool_text_channel_.empty());
        }
        if (phase_ == Phase::post_think_bare_header) {
            return accept_header_token(post_think_bare_header_matcher_,
                                       MatcherKind::post_think_bare_header, token, false,
                                       !tool_text_channel_.empty());
        }
        if (phase_ == Phase::post_start_header) {
            return accept_header_token(post_start_header_matcher_, MatcherKind::post_start_header,
                                       token, false, false);
        }
        if (phase_ == Phase::bare_tool_header) {
            return accept_header_token(bare_tool_header_matcher_, MatcherKind::bare_tool_header,
                                       token, false, false);
        }
        if (phase_ == Phase::thinking_body || phase_ == Phase::commentary_body) {
            if (contains_token(hard_stop_ids_, token) || token == message_sep_token_) return false;
            const bool is_thinking = (phase_ == Phase::thinking_body);
            if (soft_stop_token_.has_value() && token == *soft_stop_token_) {
                const int snap_idx = save_snapshot();
                history_.push_back(
                    Step{phase_, header_buf_.size(), MatcherKind::none, snap_idx, active_tool_idx_});
                header_buf_.clear();
                phase_ = is_thinking ? Phase::after_think_eom : Phase::after_commentary_eom;
                return true;
            }
            if (turn_open_token_.has_value() && token == *turn_open_token_) {
                const int snap_idx = save_snapshot();
                history_.push_back(
                    Step{phase_, header_buf_.size(), MatcherKind::none, snap_idx, active_tool_idx_});
                header_buf_.clear();
                phase_ = is_thinking ? Phase::post_think_start_header : Phase::post_start_header;
                return true;
            }
            history_.push_back(
                Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
            return true;
        }
        if (phase_ == Phase::after_think_eom || phase_ == Phase::after_commentary_eom ||
            phase_ == Phase::after_tool_eom) {
            if (phase_ == Phase::after_tool_eom && contains_token(hard_stop_ids_, token)) {
                history_.push_back(
                    Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
                phase_ = Phase::done;
                return true;
            }
            const bool from_think = (phase_ == Phase::after_think_eom);
            if (turn_open_token_.has_value() && token == *turn_open_token_) {
                history_.push_back(
                    Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
                phase_ = from_think ? Phase::post_think_start_header : Phase::post_start_header;
                return true;
            }
            xgrammar::GrammarMatcher& bare_matcher =
                from_think ? post_think_bare_header_matcher_ : bare_tool_header_matcher_;
            if (allow_bare_recipient_switch_ && !is_blocked_special(token) &&
                !bare_matcher.IsTerminated() && bare_matcher.AcceptToken(token)) {
                const std::size_t prev_len = header_buf_.size();
                header_buf_.append(tokenizer_->token_bytes_view(token));
                history_.push_back(Step{phase_, prev_len,
                                        from_think ? MatcherKind::post_think_bare_header
                                                   : MatcherKind::bare_tool_header,
                                        -1, active_tool_idx_});
                phase_ = from_think ? Phase::post_think_bare_header : Phase::bare_tool_header;
                return true;
            }
            return false;
        }
        if (phase_ == Phase::tool_body) {
            xgrammar::GrammarMatcher& body = active_body_matcher();
            if (body.IsCompleted()) {
                if (contains_token(hard_stop_ids_, token)) {
                    history_.push_back(
                        Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
                    phase_ = Phase::done;
                    return true;
                }
                if (soft_stop_token_.has_value() && token == *soft_stop_token_) {
                    if (parallel_tool_calls_) {
                        const int snap_idx = save_snapshot();
                        history_.push_back(Step{phase_, header_buf_.size(), MatcherKind::none,
                                                snap_idx, active_tool_idx_});
                        post_start_header_matcher_.Reset();
                        bare_tool_header_matcher_.Reset();
                        body.Reset();
                        active_tool_idx_ = -1;
                        header_buf_.clear();
                        phase_ = Phase::after_tool_eom;
                    } else {
                        history_.push_back(Step{phase_, header_buf_.size(), MatcherKind::none, -1,
                                                active_tool_idx_});
                        phase_ = Phase::forcing_stop;
                    }
                    return true;
                }
            }
            if (is_blocked_special(token) || body.IsTerminated() || !body.AcceptToken(token)) {
                return false;
            }
            history_.push_back(
                Step{phase_, header_buf_.size(), MatcherKind::body, -1, active_tool_idx_});
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            if (!contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(
                Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
            phase_ = Phase::done;
            return true;
        }
        return false;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "grammar: accepted token violates active recipient tool constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "grammar: rollback mark out of range");
        for (int i = cur; i-- > mark;) {
            const Step& s = history_[static_cast<std::size_t>(i)];
            if (s.snapshot_idx >= 0) {
                restore_snapshot(s.snapshot_idx);
            } else if (s.matcher_kind == MatcherKind::initial_header) {
                initial_header_matcher_.Rollback(1);
                header_buf_.resize(s.prev_header_len);
            } else if (s.matcher_kind == MatcherKind::post_think_start_header) {
                post_think_start_header_matcher_.Rollback(1);
                header_buf_.resize(s.prev_header_len);
            } else if (s.matcher_kind == MatcherKind::post_think_bare_header) {
                post_think_bare_header_matcher_.Rollback(1);
                header_buf_.resize(s.prev_header_len);
            } else if (s.matcher_kind == MatcherKind::post_start_header) {
                post_start_header_matcher_.Rollback(1);
                header_buf_.resize(s.prev_header_len);
            } else if (s.matcher_kind == MatcherKind::bare_tool_header) {
                bare_tool_header_matcher_.Rollback(1);
                header_buf_.resize(s.prev_header_len);
            } else if (s.matcher_kind == MatcherKind::body) {
                if (s.prev_active_tool_idx >= 0 &&
                    s.prev_active_tool_idx < static_cast<int>(per_tool_body_matchers_.size())) {
                    per_tool_body_matchers_[static_cast<std::size_t>(s.prev_active_tool_idx)]
                        .Rollback(1);
                } else {
                    any_body_matcher_.Rollback(1);
                }
            }
            phase_ = s.prev_phase;
            active_tool_idx_ = s.prev_active_tool_idx;
        }
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    enum class Phase : uint8_t {
        initial_header,
        thinking_body,
        after_think_eom,
        post_think_start_header,
        post_think_bare_header,
        commentary_body,
        after_commentary_eom,
        post_start_header,
        bare_tool_header,
        tool_body,
        after_tool_eom,
        forcing_stop,
        done,
    };

    enum class MatcherKind : uint8_t {
        none,
        initial_header,
        post_think_start_header,
        post_think_bare_header,
        post_start_header,
        bare_tool_header,
        body,
    };

    struct Step {
        Phase prev_phase = Phase::initial_header;
        std::size_t prev_header_len = 0;
        MatcherKind matcher_kind = MatcherKind::none;
        int snapshot_idx = -1;
        int prev_active_tool_idx = -1;
    };

    struct Snapshot {
        std::string header_buf;
        xgrammar::GrammarMatcher post_think_start_header_matcher{xgrammar::NullObj{}};
        xgrammar::GrammarMatcher post_think_bare_header_matcher{xgrammar::NullObj{}};
        xgrammar::GrammarMatcher post_start_header_matcher{xgrammar::NullObj{}};
        xgrammar::GrammarMatcher bare_tool_header_matcher{xgrammar::NullObj{}};
        int saved_tool_idx = -1;
        xgrammar::GrammarMatcher saved_body_matcher{xgrammar::NullObj{}};
    };

    xgrammar::GrammarMatcher& active_body_matcher() noexcept {
        if (active_tool_idx_ >= 0 &&
            active_tool_idx_ < static_cast<int>(per_tool_body_matchers_.size())) {
            return per_tool_body_matchers_[static_cast<std::size_t>(active_tool_idx_)];
        }
        return any_body_matcher_;
    }

    bool is_blocked_special(int32_t token) const noexcept {
        return tokenizer_->is_special(token) || token == message_sep_token_ ||
               (turn_open_token_.has_value() && token == *turn_open_token_) ||
               (soft_stop_token_.has_value() && token == *soft_stop_token_) ||
               contains_token(hard_stop_ids_, token);
    }

    void clear_control_tokens(uint32_t* dst_words, int word_count) const noexcept {
        clear_allowed_tokens(dst_words, word_count, hard_stop_ids_);
        if (soft_stop_token_.has_value()) {
            const int32_t tok[1] = {*soft_stop_token_};
            clear_allowed_tokens(dst_words, word_count, tok);
        }
        if (turn_open_token_.has_value()) {
            const int32_t tok[1] = {*turn_open_token_};
            clear_allowed_tokens(dst_words, word_count, tok);
        }
        if (message_sep_token_ >= 0) {
            const int32_t tok[1] = {message_sep_token_};
            clear_allowed_tokens(dst_words, word_count, tok);
        }
    }

    bool fill_header_bitmask(xgrammar::GrammarMatcher& matcher, uint32_t* dst_words,
                             int word_count) {
        if (matcher.IsTerminated()) {
            std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
        } else {
            fill_matcher_bitmask(matcher, vocab_size_, bitmask_words_, dst_words, word_count, true);
        }
        clear_control_tokens(dst_words, word_count);
        if (matcher.IsCompleted()) {
            add_allowed_token(dst_words, word_count, message_sep_token_);
        }
        return true;
    }

    bool accept_header_token(xgrammar::GrammarMatcher& matcher, MatcherKind kind, int32_t token,
                             bool allow_thinking_target, bool allow_tool_text_target) {
        if (token == message_sep_token_) {
            if (!matcher.IsCompleted()) return false;
            history_.push_back(
                Step{phase_, header_buf_.size(), MatcherKind::none, -1, active_tool_idx_});
            if (allow_thinking_target && is_thinking_header(header_buf_)) {
                phase_ = Phase::thinking_body;
            } else if (allow_tool_text_target && is_tool_text_header(header_buf_)) {
                phase_ = Phase::commentary_body;
            } else {
                active_tool_idx_ = resolve_tool_index(extract_recipient(header_buf_));
                phase_ = Phase::tool_body;
            }
            return true;
        }
        if (is_blocked_special(token) || matcher.IsTerminated() || !matcher.AcceptToken(token)) {
            return false;
        }
        const std::size_t prev_len = header_buf_.size();
        header_buf_.append(tokenizer_->token_bytes_view(token));
        history_.push_back(Step{phase_, prev_len, kind, -1, active_tool_idx_});
        return true;
    }

    std::string_view extract_recipient(std::string_view buf) const noexcept {
        std::string_view s = lstrip_ascii_spaces_view(buf);
        if (s.starts_with("assistant") &&
            (s.size() == 9 || s[9] == ' ' ||
             (!recipient_prefix_.empty() && s.substr(9).starts_with(recipient_prefix_)))) {
            s.remove_prefix(9);
        }
        s = lstrip_ascii_spaces_view(s);
        const std::string_view bare = lstrip_ascii_spaces_view(recipient_prefix_);
        if (!bare.empty() && s.starts_with(bare)) s.remove_prefix(bare.size());
        return s;
    }

    int resolve_tool_index(std::string_view rec) const noexcept {
        for (std::size_t i = 0; i < tool_names_.size(); ++i) {
            if (tool_names_[i] == rec) return static_cast<int>(i);
        }
        constexpr std::string_view k_fn_prefix = "functions.";
        if (rec.starts_with(k_fn_prefix)) {
            const std::string_view stripped = rec.substr(k_fn_prefix.size());
            for (std::size_t i = 0; i < tool_names_.size(); ++i) {
                if (tool_names_[i] == stripped) return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool is_thinking_header(std::string_view buf) const noexcept {
        const std::string_view s = extract_recipient(buf);
        return (!thinking_channel_.empty() && s == thinking_channel_) ||
               (!thinking_channel_alt_.empty() && s == thinking_channel_alt_);
    }

    bool is_tool_text_header(std::string_view buf) const noexcept {
        const std::string_view s = extract_recipient(buf);
        return !tool_text_channel_.empty() && s == tool_text_channel_;
    }

    int save_snapshot() {
        const int idx = static_cast<int>(snapshots_.size());
        snapshots_.push_back(Snapshot{
            header_buf_,
            post_think_start_header_matcher_.Fork(),
            post_think_bare_header_matcher_.Fork(),
            post_start_header_matcher_.Fork(),
            bare_tool_header_matcher_.Fork(),
            active_tool_idx_,
            active_body_matcher().Fork(),
        });
        return idx;
    }

    void restore_snapshot(int idx) {
        SEPPIA_CHECK(idx >= 0 && idx < static_cast<int>(snapshots_.size()),
                     "grammar: invalid recipient tool rollback snapshot");
        Snapshot& snap = snapshots_[static_cast<std::size_t>(idx)];
        header_buf_ = std::move(snap.header_buf);
        post_think_start_header_matcher_ = std::move(snap.post_think_start_header_matcher);
        post_think_bare_header_matcher_ = std::move(snap.post_think_bare_header_matcher);
        post_start_header_matcher_ = std::move(snap.post_start_header_matcher);
        bare_tool_header_matcher_ = std::move(snap.bare_tool_header_matcher);
        if (snap.saved_tool_idx >= 0 &&
            snap.saved_tool_idx < static_cast<int>(per_tool_body_matchers_.size())) {
            per_tool_body_matchers_[static_cast<std::size_t>(snap.saved_tool_idx)] =
                std::move(snap.saved_body_matcher);
        } else {
            any_body_matcher_ = std::move(snap.saved_body_matcher);
        }
        snapshots_.resize(static_cast<std::size_t>(idx));
    }

    xgrammar::GrammarMatcher initial_header_matcher_;
    xgrammar::GrammarMatcher post_think_start_header_matcher_;
    xgrammar::GrammarMatcher post_think_bare_header_matcher_;
    xgrammar::GrammarMatcher post_start_header_matcher_;
    xgrammar::GrammarMatcher bare_tool_header_matcher_;
    xgrammar::GrammarMatcher any_body_matcher_;
    std::vector<xgrammar::GrammarMatcher> per_tool_body_matchers_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    const Tokenizer* tokenizer_ = nullptr;
    int32_t message_sep_token_ = -1;
    std::optional<int32_t> turn_open_token_;
    std::optional<int32_t> soft_stop_token_;
    std::vector<int32_t> hard_stop_ids_;
    std::string_view recipient_prefix_;
    std::string_view thinking_channel_;
    std::string_view thinking_channel_alt_;
    std::string_view tool_text_channel_;
    std::vector<std::string> tool_names_;
    bool enable_thinking_ = false;
    bool parallel_tool_calls_ = true;
    bool allow_bare_recipient_switch_ = false;
    Phase phase_ = Phase::initial_header;
    int active_tool_idx_ = -1;
    std::string header_buf_;
    std::vector<Step> history_;
    std::vector<Snapshot> snapshots_;
};

class ThinkingBudgetConstraint final : public TokenConstraint {
  public:
    ThinkingBudgetConstraint(int budget_tokens, int loop_ngram_tokens, int max_new_tokens,
                             int32_t think_open_token, int32_t think_close_token,
                             std::vector<int32_t> budget_force_sequence,
                             std::vector<int32_t> loop_force_sequence, Tokenizer tokenizer,
                             bool start_in_thinking, std::shared_ptr<TokenConstraint> inner)
        : vocab_size_(static_cast<int>(tokenizer.vocab_size())),
          bitmask_words_(vocab_size_ > 0 ? xgrammar::GetBitmaskSize(vocab_size_) : 0),
          budget_tokens_(budget_tokens),
          loop_ngram_tokens_(loop_ngram_tokens),
          max_new_tokens_(max_new_tokens),
          think_open_token_(think_open_token),
          think_close_token_(think_close_token),
          budget_force_sequence_(std::move(budget_force_sequence)),
          loop_force_sequence_(std::move(loop_force_sequence)),
          tokenizer_(std::move(tokenizer)),
          inner_(std::move(inner)),
          phase_(start_in_thinking ? Phase::thinking : Phase::waiting_open) {
        SEPPIA_CHECK(!budget_force_sequence_.empty() &&
                         budget_force_sequence_.back() == think_close_token_ &&
                         !loop_force_sequence_.empty() &&
                         loop_force_sequence_.back() == think_close_token_,
                     "thinking_guard: invalid force sequence");
        const std::vector<int32_t> nl_ids = tokenizer_.encode("\n", false);
        if (nl_ids.size() == 1u && nl_ids[0] != think_close_token_) {
            nl_token_ = nl_ids[0];
            nl_close_sequence_ = {nl_token_, think_close_token_};
        }
    }

    bool is_active() const noexcept override {
        if (phase_ == Phase::forcing_close || phase_ == Phase::post_close_ban) return true;
        return inner_ != nullptr && inner_->is_active();
    }

    bool may_activate_within(int tokens) const noexcept override {
        const int margin = std::max(1, tokens);
        if (phase_ == Phase::thinking) {
            if (budget_tokens_ > 0 && (budget_tokens_ - think_tokens_) <= margin) return true;
        } else if (phase_ == Phase::waiting_open) {
            if (budget_tokens_ > 0 && budget_tokens_ <= margin) return true;
        }
        return inner_ != nullptr && inner_->may_activate_within(margin);
    }

    bool may_activate_mid_round() const noexcept override { return may_activate_within(64); }

    int remaining_before_forced_close() const noexcept override {
        int rem = -1;
        if (phase_ == Phase::thinking && budget_tokens_ > 0) {
            rem = std::max(0, budget_tokens_ - think_tokens_);
        } else if (phase_ == Phase::waiting_open && budget_tokens_ > 0) {
            rem = budget_tokens_ + 1;
        }
        if (inner_ != nullptr) {
            const int inner_rem = inner_->remaining_before_forced_close();
            if (inner_rem >= 0) {
                rem = (rem >= 0) ? std::min(rem, inner_rem) : inner_rem;
            }
        }
        return rem;
    }

    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == Phase::forcing_close) {
            const std::vector<int32_t>& seq = active_force_sequence();
            if (force_pos_ < seq.size()) {
                return std::span<const int32_t>(seq.data() + force_pos_, seq.size() - force_pos_);
            }
        }
        return inner_ != nullptr ? inner_->pending_forced_tokens() : std::span<const int32_t>{};
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count > 0,
                     "thinking_guard: invalid bitmask buffer");
        if (phase_ == Phase::forcing_close) {
            const int32_t allowed[1] = {active_force_sequence()[force_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::post_close_ban) {
            SEPPIA_CHECK(word_count >= bitmask_words_, "thinking_guard: bitmask buffer too small");
            const bool inner_filled =
                inner_ != nullptr && inner_->is_active() && inner_->fill_bitmask(dst_words, word_count);
            if (!inner_filled) {
                set_all_valid_tokens(dst_words, word_count, vocab_size_);
            }
            const int32_t banned[1] = {think_open_token_};
            clear_allowed_tokens(dst_words, word_count, banned);
            return true;
        }
        if (inner_ != nullptr && inner_->is_active()) {
            return inner_->fill_bitmask(dst_words, word_count);
        }
        return false;
    }

    bool try_accept(int32_t token) override {
        const int inner_mark = inner_ != nullptr ? inner_->checkpoint() : 0;
        if (phase_ == Phase::forcing_close) {
            const std::vector<int32_t>& seq = active_force_sequence();
            if (token != seq[force_pos_]) return false;
            if (inner_ != nullptr && !inner_->try_accept(token)) return false;
            history_.push_back(
                Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_, use_nl_close_});
            ++force_pos_;
            if (force_pos_ >= seq.size()) {
                phase_ = (think_open_token_ >= 0 && vocab_size_ > 0) ? Phase::post_close_ban
                                                                     : Phase::done;
            }
            return true;
        }
        if (phase_ == Phase::post_close_ban) {
            if (token == think_open_token_) return false;
            if (inner_ != nullptr && !inner_->try_accept(token)) return false;
            history_.push_back(
                Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_, use_nl_close_});
            return true;
        }
        if (inner_ != nullptr && !inner_->try_accept(token)) return false;
        history_.push_back(
            Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_, use_nl_close_});
        if (phase_ == Phase::waiting_open) {
            if (token == think_open_token_) {
                phase_ = Phase::thinking;
                think_tokens_ = 0;
            }
        } else if (phase_ == Phase::thinking) {
            if (token == think_close_token_) {
                phase_ = Phase::done;
            } else {
                ++think_tokens_;
                const bool hit_budget = budget_tokens_ > 0 && think_tokens_ >= budget_tokens_;
                const bool hit_loop = loop_ngram_tokens_ > 0 && record_and_detect_loop(token);
                if (hit_loop) is_loop_cut_ = true;
                if (hit_budget || hit_loop) {
                    phase_ = Phase::forcing_close;
                    const std::vector<int32_t>& base_seq =
                        is_loop_cut_ ? loop_force_sequence_ : budget_force_sequence_;
                    const int remaining_tokens =
                        max_new_tokens_ - static_cast<int>(history_.size());
                    const bool fits_note =
                        max_new_tokens_ <= 0 ||
                        remaining_tokens >= static_cast<int>(base_seq.size());
                    const std::size_t base_pos = fits_note ? 0 : base_seq.size() - 1;
                    const bool bare_close_only = (base_seq.size() - base_pos) == 1u;
                    const bool fits_nl_close = max_new_tokens_ <= 0 || remaining_tokens >= 2;
                    const bool ends_with_backtick =
                        tokenizer_.token_bytes_view(token).ends_with('`');
                    if (bare_close_only && fits_nl_close && nl_token_ >= 0 && ends_with_backtick) {
                        use_nl_close_ = true;
                        force_pos_ = 0;
                    } else {
                        use_nl_close_ = false;
                        force_pos_ = base_pos;
                    }
                }
            }
        }
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "thinking_guard: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "thinking_guard: rollback mark out of range");
        if (loop_ngram_tokens_ > 0) {
            SEPPIA_CHECK(ngram_hashes_.size() == think_tokens_buf_.size(),
                         "thinking_guard: hash buffer size mismatch");
        }
        if (mark == cur) return;
        const Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.prev_phase;
        think_tokens_ = s.prev_think_tokens;
        force_pos_ = s.prev_force_pos;
        is_loop_cut_ = s.prev_is_loop_cut;
        use_nl_close_ = s.prev_use_nl_close;
        if (loop_ngram_tokens_ > 0) {
            const std::size_t target_size = static_cast<std::size_t>(think_tokens_);
            SEPPIA_CHECK(target_size <= think_tokens_buf_.size(),
                         "thinking_guard: rollback buffer size out of range");
            think_tokens_buf_.resize(target_size);
            ngram_hashes_.resize(target_size);
        }
        if (inner_ != nullptr) inner_->rollback_to(s.inner_mark);
        history_.resize(static_cast<std::size_t>(mark));
    }

    void commit() override {
        if (is_loop_cut_ && !is_loop_cut_noted_) {
            is_loop_cut_noted_ = true;
            perf::state().note("thinking_loop_cut", "repeated thinking n-gram forced close");
        }
        if (inner_ != nullptr) inner_->commit();
    }

  private:
    enum class Phase : uint8_t {
        waiting_open,
        thinking,
        forcing_close,
        post_close_ban,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::waiting_open;
        int prev_think_tokens = 0;
        std::size_t prev_force_pos = 0;
        int inner_mark = 0;
        bool prev_is_loop_cut = false;
        bool prev_use_nl_close = false;
    };

    bool record_and_detect_loop(int32_t token) {
        think_tokens_buf_.push_back(token);
        const int n = loop_ngram_tokens_;
        const int total = static_cast<int>(think_tokens_buf_.size());
        if (total < n) {
            ngram_hashes_.push_back(uint64_t{0});
            return false;
        }
        const int cur_start = total - n;
        const uint64_t cur_hash = hash_ngram(think_tokens_buf_.data() + cur_start, n);
        ngram_hashes_.push_back(cur_hash);
        const int min_start = std::max(0, cur_start - k_thinking_loop_window_tokens);
        int prior_matches = 0;
        for (int p = min_start; p < cur_start; ++p) {
            if (ngram_hashes_[static_cast<std::size_t>(p + n - 1)] != cur_hash) continue;
            if (std::equal(think_tokens_buf_.begin() + cur_start,
                           think_tokens_buf_.begin() + total,
                           think_tokens_buf_.begin() + p)) {
                if (cur_start - p <= n) return true;
                if (++prior_matches >= 2) return true;
            }
        }
        return false;
    }

    const std::vector<int32_t>& active_force_sequence() const noexcept {
        if (use_nl_close_) return nl_close_sequence_;
        return is_loop_cut_ ? loop_force_sequence_ : budget_force_sequence_;
    }

    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    int budget_tokens_ = 0;
    int loop_ngram_tokens_ = 0;
    int max_new_tokens_ = 0;
    int32_t think_open_token_ = -1;
    int32_t think_close_token_ = -1;
    std::vector<int32_t> budget_force_sequence_;
    std::vector<int32_t> loop_force_sequence_;
    Tokenizer tokenizer_;
    int32_t nl_token_ = -1;
    std::vector<int32_t> nl_close_sequence_;
    std::shared_ptr<TokenConstraint> inner_;
    Phase phase_ = Phase::waiting_open;
    int think_tokens_ = 0;
    std::size_t force_pos_ = 0;
    bool is_loop_cut_ = false;
    bool is_loop_cut_noted_ = false;
    bool use_nl_close_ = false;
    std::vector<int32_t> think_tokens_buf_;
    std::vector<uint64_t> ngram_hashes_;
    std::vector<Step> history_;
};

class RecipientThinkingBudgetConstraint final : public TokenConstraint {
  public:
    RecipientThinkingBudgetConstraint(int budget_tokens, int loop_ngram_tokens, int max_new_tokens,
                                      int32_t message_sep_token, int32_t soft_stop_token,
                                      std::optional<int32_t> turn_open_token,
                                      std::string_view recipient_prefix,
                                      std::string_view thinking_channel,
                                      std::string_view thinking_channel_alt,
                                      std::vector<int32_t> budget_force_sequence,
                                      std::size_t budget_soft_stop_index,
                                      std::vector<int32_t> loop_force_sequence,
                                      std::size_t loop_soft_stop_index, Tokenizer tokenizer,
                                      bool start_in_thinking,
                                      std::shared_ptr<TokenConstraint> inner)
        : budget_tokens_(budget_tokens),
          loop_ngram_tokens_(loop_ngram_tokens),
          max_new_tokens_(max_new_tokens),
          message_sep_token_(message_sep_token),
          soft_stop_token_(soft_stop_token),
          turn_open_token_(turn_open_token),
          recipient_prefix_(recipient_prefix),
          thinking_channel_(thinking_channel),
          thinking_channel_alt_(thinking_channel_alt),
          budget_force_sequence_(std::move(budget_force_sequence)),
          budget_soft_stop_index_(budget_soft_stop_index),
          loop_force_sequence_(std::move(loop_force_sequence)),
          loop_soft_stop_index_(loop_soft_stop_index),
          tokenizer_(std::move(tokenizer)),
          inner_(std::move(inner)),
          phase_(start_in_thinking ? Phase::thinking : Phase::waiting_header) {}

    bool is_active() const noexcept override {
        if (phase_ == Phase::forcing_close) return true;
        return inner_ != nullptr && inner_->is_active();
    }

    bool may_activate_within(int tokens) const noexcept override {
        const int margin = std::max(1, tokens);
        if (phase_ == Phase::thinking && budget_tokens_ > 0 &&
            (budget_tokens_ - think_tokens_) <= margin) {
            return true;
        }
        if (phase_ == Phase::waiting_header && budget_tokens_ > 0 && budget_tokens_ <= margin) {
            return true;
        }
        return inner_ != nullptr && inner_->may_activate_within(margin);
    }

    bool may_activate_mid_round() const noexcept override { return may_activate_within(64); }

    int remaining_before_forced_close() const noexcept override {
        int rem = -1;
        if (phase_ == Phase::thinking && budget_tokens_ > 0) {
            rem = std::max(0, budget_tokens_ - think_tokens_);
        }
        if (inner_ != nullptr) {
            const int inner_rem = inner_->remaining_before_forced_close();
            if (inner_rem >= 0) rem = (rem >= 0) ? std::min(rem, inner_rem) : inner_rem;
        }
        return rem;
    }

    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == Phase::forcing_close) {
            const auto& seq = active_force_sequence();
            if (force_pos_ < seq.size()) {
                return std::span<const int32_t>(seq.data() + force_pos_, seq.size() - force_pos_);
            }
        }
        return inner_ != nullptr ? inner_->pending_forced_tokens() : std::span<const int32_t>{};
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count > 0,
                     "thinking_guard: invalid bitmask buffer");
        if (phase_ == Phase::forcing_close) {
            const int32_t allowed[1] = {active_force_sequence()[force_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (inner_ != nullptr && inner_->is_active()) {
            return inner_->fill_bitmask(dst_words, word_count);
        }
        return false;
    }

    bool try_accept(int32_t token) override {
        const int inner_mark = inner_ != nullptr ? inner_->checkpoint() : 0;
        if (phase_ == Phase::forcing_close) {
            const auto& seq = active_force_sequence();
            if (token != seq[force_pos_]) return false;
            if (inner_ != nullptr && !inner_->try_accept(token)) return false;
            history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_,
                                    header_buf_.size(), false, {}, think_tokens_buf_.size()});
            ++force_pos_;
            if (force_pos_ >= seq.size()) phase_ = Phase::done;
            return true;
        }
        if (inner_ != nullptr && !inner_->try_accept(token)) return false;
        history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_,
                                header_buf_.size(), false, {}, think_tokens_buf_.size()});
        Step& cur_step = history_.back();
        if (phase_ == Phase::waiting_header) {
            if (token == message_sep_token_) {
                if (is_thinking_header(header_buf_)) {
                    phase_ = Phase::thinking;
                    think_tokens_ = 0;
                }
                if (!header_buf_.empty()) {
                    cur_step.has_prev_header_snapshot = true;
                    cur_step.prev_header_snapshot = std::move(header_buf_);
                    header_buf_.clear();
                }
            } else if ((turn_open_token_.has_value() && token == *turn_open_token_) ||
                       token == soft_stop_token_) {
                if (!header_buf_.empty()) {
                    cur_step.has_prev_header_snapshot = true;
                    cur_step.prev_header_snapshot = std::move(header_buf_);
                    header_buf_.clear();
                }
            } else if (!tokenizer_.is_special(token)) {
                const std::string_view tok_bytes = tokenizer_.token_bytes_view(token);
                if (header_buf_.size() + tok_bytes.size() > 256u) {
                    cur_step.has_prev_header_snapshot = true;
                    cur_step.prev_header_snapshot = header_buf_;
                }
                header_buf_.append(tok_bytes);
                if (header_buf_.size() > 256u) {
                    header_buf_.erase(0, header_buf_.size() - 256u);
                }
            }
        } else if (phase_ == Phase::thinking) {
            if (token == soft_stop_token_) {
                phase_ = Phase::done;
            } else {
                ++think_tokens_;
                const bool hit_budget = budget_tokens_ > 0 && think_tokens_ >= budget_tokens_;
                const bool hit_loop = loop_ngram_tokens_ > 0 && record_and_detect_loop(token);
                if (hit_loop) is_loop_cut_ = true;
                if (hit_budget || hit_loop) {
                    phase_ = Phase::forcing_close;
                    force_pos_ = 0;
                    if (max_new_tokens_ > 0 &&
                        static_cast<int>(active_force_sequence().size()) >
                            max_new_tokens_ - static_cast<int>(history_.size())) {
                        force_pos_ = active_soft_stop_index();
                    }
                }
            }
        }
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "thinking_guard: accepted token violates recipient thinking guard");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "thinking_guard: rollback mark out of range");
        if (mark == cur) return;
        for (int i = mark; i < cur; ++i) {
            if (history_[static_cast<std::size_t>(i)].has_prev_header_snapshot) {
                header_buf_ = std::move(history_[static_cast<std::size_t>(i)].prev_header_snapshot);
                break;
            }
        }
        const Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.prev_phase;
        think_tokens_ = s.prev_think_tokens;
        force_pos_ = s.prev_force_pos;
        is_loop_cut_ = s.prev_is_loop_cut;
        SEPPIA_CHECK(s.prev_header_len <= header_buf_.size(),
                     "thinking_guard: rollback header snapshot underflow");
        header_buf_.resize(s.prev_header_len);
        if (s.prev_think_buf_len < think_tokens_buf_.size()) {
            think_tokens_buf_.resize(s.prev_think_buf_len);
            ngram_hashes_.resize(s.prev_think_buf_len);
        }
        if (inner_ != nullptr) inner_->rollback_to(s.inner_mark);
        history_.resize(static_cast<std::size_t>(mark));
    }

    void commit() override {
        if (is_loop_cut_ && !is_loop_cut_noted_) {
            is_loop_cut_noted_ = true;
            perf::state().note("thinking_loop_cut",
                               "repeated recipient thinking n-gram forced close");
        }
        if (inner_ != nullptr) inner_->commit();
    }

  private:
    enum class Phase : uint8_t { waiting_header, thinking, forcing_close, done };

    struct Step {
        Phase prev_phase = Phase::waiting_header;
        int prev_think_tokens = 0;
        std::size_t prev_force_pos = 0;
        int inner_mark = 0;
        bool prev_is_loop_cut = false;
        std::size_t prev_header_len = 0;
        bool has_prev_header_snapshot = false;
        std::string prev_header_snapshot;
        std::size_t prev_think_buf_len = 0;
    };

    bool is_thinking_header(std::string_view hdr) const noexcept {
        if (thinking_channel_.empty() && thinking_channel_alt_.empty()) return false;
        const std::string_view bare_pfx = lstrip_ascii_spaces_view(recipient_prefix_);
        if (bare_pfx.empty()) return false;
        const std::size_t pos = hdr.rfind(bare_pfx);
        if (pos == std::string_view::npos) return false;
        std::string_view target = hdr.substr(pos + bare_pfx.size());
        const std::size_t sp = target.find_first_of(" \t\r\n");
        if (sp != std::string_view::npos) target = target.substr(0, sp);
        return (!thinking_channel_.empty() && target == thinking_channel_) ||
               (!thinking_channel_alt_.empty() && target == thinking_channel_alt_);
    }

    bool record_and_detect_loop(int32_t token) {
        think_tokens_buf_.push_back(token);
        const int n = loop_ngram_tokens_;
        const int total = static_cast<int>(think_tokens_buf_.size());
        if (total < n) {
            ngram_hashes_.push_back(0);
            return false;
        }
        const int cur_start = total - n;
        const uint64_t cur_hash = hash_ngram(think_tokens_buf_.data() + cur_start, n);
        ngram_hashes_.push_back(cur_hash);
        const int min_start = std::max(0, cur_start - k_thinking_loop_window_tokens);
        int prior_matches = 0;
        for (int p = min_start; p < cur_start; ++p) {
            if (ngram_hashes_[static_cast<std::size_t>(p + n - 1)] != cur_hash) continue;
            if (std::equal(think_tokens_buf_.begin() + cur_start,
                           think_tokens_buf_.begin() + total,
                           think_tokens_buf_.begin() + p)) {
                if (cur_start - p <= n) return true;
                if (++prior_matches >= 2) return true;
            }
        }
        return false;
    }

    const std::vector<int32_t>& active_force_sequence() const noexcept {
        return is_loop_cut_ ? loop_force_sequence_ : budget_force_sequence_;
    }

    std::size_t active_soft_stop_index() const noexcept {
        return is_loop_cut_ ? loop_soft_stop_index_ : budget_soft_stop_index_;
    }

    int budget_tokens_ = 0;
    int loop_ngram_tokens_ = 0;
    int max_new_tokens_ = 0;
    int32_t message_sep_token_ = -1;
    int32_t soft_stop_token_ = -1;
    std::optional<int32_t> turn_open_token_;
    std::string_view recipient_prefix_;
    std::string_view thinking_channel_;
    std::string_view thinking_channel_alt_;
    std::vector<int32_t> budget_force_sequence_;
    std::size_t budget_soft_stop_index_ = 0;
    std::vector<int32_t> loop_force_sequence_;
    std::size_t loop_soft_stop_index_ = 0;
    Tokenizer tokenizer_;
    std::shared_ptr<TokenConstraint> inner_;
    Phase phase_ = Phase::waiting_header;
    int think_tokens_ = 0;
    std::size_t force_pos_ = 0;
    bool is_loop_cut_ = false;
    bool is_loop_cut_noted_ = false;
    std::string header_buf_;
    std::vector<int32_t> think_tokens_buf_;
    std::vector<uint64_t> ngram_hashes_;
    std::vector<Step> history_;
};

}  // namespace

struct GrammarCache::Impl {
    struct CompilerShard {
        std::mutex mu;
        std::optional<xgrammar::GrammarCompiler> compiler;
    };

    std::once_flag init_once;
    int vocab_size = 0;
    ChatFormat::GrammarSpec spec{};
    std::optional<xgrammar::TokenizerInfo> tokenizer_info;
    std::optional<xgrammar::Grammar> leading_ws;
    std::vector<int32_t> ws_token_ids;
    std::vector<detail::BacktickToken> bt_tokens;
    std::array<CompilerShard, k_compiler_shards> shards;
};

GrammarCache::GrammarCache(ChatFormat fmt)
    : fmt_(std::move(fmt)), impl_(std::make_unique<Impl>()) {}

GrammarCache::~GrammarCache() = default;
GrammarCache::GrammarCache(GrammarCache&&) noexcept = default;
GrammarCache& GrammarCache::operator=(GrammarCache&&) noexcept = default;

void GrammarCache::ensure_initialized() {
    std::call_once(impl_->init_once, [this] {
        const Tokenizer& tok = fmt_.tokenizer();
        const int vocab_size = static_cast<int>(tok.vocab_size());
        SEPPIA_CHECK(vocab_size > 0, "grammar: empty tokenizer vocabulary");

        ChatFormat::GrammarSpec spec = fmt_.grammar_spec();
        std::vector<int32_t> xgrammar_stops = spec.hard_stop_ids;
        if (spec.soft_stop_token.has_value() &&
            !contains_token(xgrammar_stops, *spec.soft_stop_token)) {
            xgrammar_stops.push_back(*spec.soft_stop_token);
        }
        if (spec.tool_close_token.has_value() &&
            !contains_token(xgrammar_stops, *spec.tool_close_token)) {
            xgrammar_stops.push_back(*spec.tool_close_token);
        }
        std::sort(xgrammar_stops.begin(), xgrammar_stops.end());

        std::vector<std::string> encoded_vocab;
        std::vector<int32_t> local_ws_tokens;
        std::vector<detail::BacktickToken> local_bt_tokens;
        encoded_vocab.reserve(static_cast<std::size_t>(vocab_size));
        for (int32_t id = 0; id < vocab_size; ++id) {
            if ((tok.is_special(id) || tok.is_added(id)) && !contains_token(xgrammar_stops, id)) {
                encoded_vocab.emplace_back();
            } else {
                const std::string_view bytes = tok.token_bytes_view(id);
                encoded_vocab.emplace_back(bytes.data(), bytes.size());
                if (!tok.is_special(id) && !tok.is_added(id)) {
                    if (is_ascii_whitespace_only(bytes)) local_ws_tokens.push_back(id);
                    if (!bytes.empty() && bytes.front() == '`') {
                        std::size_t ticks = 0;
                        while (ticks < bytes.size() && bytes[ticks] == '`') ++ticks;
                        if (ticks <= 2u) {
                            local_bt_tokens.push_back(detail::BacktickToken{
                                id, static_cast<uint8_t>(ticks), ticks == bytes.size()});
                        }
                    }
                }
            }
        }

        xgrammar::TokenizerInfo local_tok(encoded_vocab, xgrammar::VocabType::RAW, vocab_size,
                                          xgrammar_stops, false);
        xgrammar::Grammar local_ws = xgrammar::Grammar::FromRegex(k_leading_ws_regex);
        constexpr int64_t k_shard_cache_bytes = k_grammar_cache_max_bytes / k_compiler_shards;
        const bool cache_enabled = !log::is_zdr();
        std::array<std::optional<xgrammar::GrammarCompiler>, k_compiler_shards> local_compilers;
        for (int s = 0; s < k_compiler_shards; ++s) {
            local_compilers[static_cast<std::size_t>(s)].emplace(
                local_tok, k_grammar_compiler_threads, cache_enabled, k_shard_cache_bytes, true);
        }

        impl_->vocab_size = vocab_size;
        impl_->spec = std::move(spec);
        impl_->tokenizer_info.emplace(std::move(local_tok));
        impl_->leading_ws.emplace(std::move(local_ws));
        impl_->ws_token_ids = std::move(local_ws_tokens);
        impl_->bt_tokens = std::move(local_bt_tokens);
        for (int s = 0; s < k_compiler_shards; ++s) {
            impl_->shards[static_cast<std::size_t>(s)].compiler =
                std::move(local_compilers[static_cast<std::size_t>(s)]);
        }
    });
}

std::shared_ptr<TokenConstraint> GrammarCache::create_constraint(
    const ResponseFormat& format, std::span<const int32_t> prefill_ids) {
    if (!format.is_constrained()) return nullptr;
    ensure_initialized();

    const int vocab_size = impl_->vocab_size;
    const ChatFormat::GrammarSpec& spec = impl_->spec;
    const std::string raw_schema =
        format.kind == ResponseFormatKind::json_object ? std::string(k_json_object_schema)
                                                       : format.schema_json;
    const bool strict =
        format.kind == ResponseFormatKind::json_object ? false : format.is_strict;
    const std::string schema_str = prepare_schema_json(raw_schema, strict);
    const std::size_t shard_idx =
        static_cast<std::size_t>(math::fnv1a64(schema_str.data(), schema_str.size()) %
                                 static_cast<uint64_t>(k_compiler_shards));

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    try {
        xgrammar::Grammar schema_grammar = xgrammar::Grammar::FromJSONSchema(
            schema_str, true, std::nullopt, std::nullopt, strict);
        xgrammar::Grammar full = xgrammar::Grammar::Concat({*impl_->leading_ws, schema_grammar});
        auto& shard = impl_->shards[shard_idx];
        std::lock_guard<std::mutex> lock(shard.mu);
        compiled = shard.compiler->CompileGrammar(full);
        if (log::is_zdr()) shard.compiler->ClearCache();
    } catch (const std::exception& e) {
        throw GrammarError(std::string("invalid response_format json_schema: ") + e.what());
    }

    std::vector<int> stops;
    for (const int32_t id : spec.hard_stop_ids) stops.push_back(id);
    if (spec.soft_stop_token.has_value() && !contains_token(spec.hard_stop_ids, *spec.soft_stop_token)) {
        stops.push_back(*spec.soft_stop_token);
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    if (!spec.trigger_sequence.empty()) {
        cfg.trigger_sequence = spec.trigger_sequence;
    } else if (spec.trigger_token.has_value()) {
        cfg.trigger_sequence = {*spec.trigger_token};
    }
    if (!spec.structured_trigger_sequence.empty() &&
        spec.structured_trigger_sequence != cfg.trigger_sequence) {
        cfg.alt_trigger_sequence = spec.structured_trigger_sequence;
    }
    if (cfg.trigger_sequence.empty() && cfg.alt_trigger_sequence.empty()) {
        cfg.start_active = true;
    } else {
        const auto lps = build_kmp_lps(cfg.trigger_sequence);
        const PrefillTriggerMatch primary =
            cfg.trigger_sequence.empty()
                ? PrefillTriggerMatch{false, 0}
                : scan_prefill_trigger(prefill_ids, cfg.trigger_sequence, lps);
        const auto alt_lps = build_kmp_lps(cfg.alt_trigger_sequence);
        const PrefillTriggerMatch alt =
            cfg.alt_trigger_sequence.empty()
                ? PrefillTriggerMatch{false, 0}
                : scan_prefill_trigger(prefill_ids, cfg.alt_trigger_sequence, alt_lps);
        cfg.start_active = primary.is_matched || alt.is_matched;
        cfg.initial_trigger_pos = cfg.start_active ? 0 : primary.tail_pos;
        cfg.initial_alt_trigger_pos = cfg.start_active ? 0 : alt.tail_pos;
    }
    if (spec.framing == ChatFraming::inline_tags && spec.think_open_token.has_value() &&
        spec.think_close_token.has_value() &&
        !contains_token(prefill_ids, *spec.think_open_token) &&
        !contains_token(prefill_ids, *spec.think_close_token)) {
        cfg.allow_optional_think = true;
        cfg.think_open_token = *spec.think_open_token;
    }
    cfg.soft_stop_token = spec.soft_stop_token;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.override_stop_tokens = std::move(stops);
    cfg.force_hard_stop_after_soft = true;
    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

std::shared_ptr<TokenConstraint> GrammarCache::create_tool_constraint(
    const ToolChoice& choice, const nlohmann::ordered_json& tools, bool parallel_tool_calls,
    bool enable_thinking, std::span<const int32_t> prefill_ids) {
    const bool single_call_auto = choice.kind == ToolChoiceKind::auto_mode && !parallel_tool_calls;
    if (!choice.is_constrained() && !single_call_auto) return nullptr;

    const std::vector<ToolEntry> allowed = select_allowed_tools(choice, tools);
    if (allowed.empty()) {
        throw GrammarError("tool_choice requires at least one matching function in tools");
    }

    ensure_initialized();
    const int vocab_size = impl_->vocab_size;
    const ChatFormat::GrammarSpec& spec = impl_->spec;
    const bool allow_prose =
        (choice.kind == ToolChoiceKind::allowed_tools && !choice.require_tool) || single_call_auto;

    if (spec.tool_framing == ToolFraming::control_token_json) {
        if (!spec.tool_open_token.has_value() || !spec.tool_args_sep_token.has_value()) {
            throw GrammarError(
                "control-token tool_choice enforcement requires tool_open and tool_args tokens");
        }
        xgrammar::CompiledGrammar fn_compiled{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar cid_compiled{xgrammar::NullObj{}};
        std::vector<xgrammar::CompiledGrammar> args_compiled;
        std::vector<std::string> tool_names;
        args_compiled.reserve(allowed.size());
        tool_names.reserve(allowed.size());
        try {
            const std::string fn_ebnf = build_fn_name_ebnf(allowed);
            {
                const std::size_t shard_idx =
                    static_cast<std::size_t>(math::fnv1a64(fn_ebnf.data(), fn_ebnf.size()) %
                                             static_cast<uint64_t>(k_compiler_shards));
                xgrammar::Grammar g = xgrammar::Grammar::FromEBNF(fn_ebnf);
                auto& shard = impl_->shards[shard_idx];
                std::lock_guard<std::mutex> lock(shard.mu);
                fn_compiled = shard.compiler->CompileGrammar(g);
            }
            {
                const char* cid_ebnf = spec.call_id_style == CallIdStyle::alnum9
                                           ? k_alnum9_call_id_ebnf
                                           : k_call_id_ebnf;
                xgrammar::Grammar g = xgrammar::Grammar::FromEBNF(cid_ebnf);
                auto& shard = impl_->shards[0];
                std::lock_guard<std::mutex> lock(shard.mu);
                cid_compiled = shard.compiler->CompileGrammar(g);
                if (log::is_zdr()) shard.compiler->ClearCache();
            }
            for (const ToolEntry& entry : allowed) {
                const std::string schema = build_args_only_schema(entry);
                const std::size_t shard_idx =
                    static_cast<std::size_t>(math::fnv1a64(schema.data(), schema.size()) %
                                             static_cast<uint64_t>(k_compiler_shards));
                xgrammar::Grammar g = xgrammar::Grammar::FromJSONSchema(
                    schema, true, std::nullopt, std::nullopt, false);
                auto& shard = impl_->shards[shard_idx];
                std::lock_guard<std::mutex> lock(shard.mu);
                args_compiled.push_back(shard.compiler->CompileGrammar(g));
                tool_names.push_back(entry.name);
            }
        } catch (const std::exception& e) {
            throw GrammarError(std::string("failed to compile tool_choice grammar: ") + e.what());
        }
        ControlTokenToolConstraint::Config cfg{};
        cfg.vocab_size = vocab_size;
        cfg.tokenizer = &fmt_.tokenizer();
        cfg.tool_names = std::move(tool_names);
        cfg.tool_open_token = *spec.tool_open_token;
        cfg.tool_args_token = *spec.tool_args_sep_token;
        cfg.tool_call_id_token = spec.tool_call_id_sep_token;
        cfg.hard_stop_ids = spec.hard_stop_ids;
        cfg.ws_token_ids = impl_->ws_token_ids;
        cfg.parallel_tool_calls = parallel_tool_calls;
        cfg.auto_mode = allow_prose;
        if (spec.think_open_token.has_value() && spec.think_close_token.has_value()) {
            cfg.think_open_token = *spec.think_open_token;
            cfg.think_close_token = *spec.think_close_token;
            const bool in_open_think =
                ends_inside_think(prefill_ids, *spec.think_open_token, *spec.think_close_token);
            const bool has_any_think = contains_token(prefill_ids, *spec.think_open_token) ||
                                       contains_token(prefill_ids, *spec.think_close_token);
            cfg.initial_in_think = in_open_think;
            if (!allow_prose) {
                if (in_open_think) {
                    cfg.start_dormant = true;
                } else if (enable_thinking && !has_any_think) {
                    cfg.allow_optional_think = true;
                }
            }
        }
        if (log::is_zdr()) clear_cache();
        return std::make_shared<ControlTokenToolConstraint>(
            fn_compiled, cid_compiled, args_compiled, std::move(cfg));
    }

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    const bool has_special_tags =
        spec.tool_open_token.has_value() && spec.tool_close_token.has_value();
    if (spec.framing == ChatFraming::recipient_header && spec.tool_framing == ToolFraming::inline_xml &&
        !allow_prose && spec.message_sep_token.has_value()) {
        const auto compile_ebnf = [&](const std::string& ebnf) -> xgrammar::CompiledGrammar {
            const std::size_t shard_idx =
                static_cast<std::size_t>(math::fnv1a64(ebnf.data(), ebnf.size()) %
                                         static_cast<uint64_t>(k_compiler_shards));
            xgrammar::Grammar g = xgrammar::Grammar::FromEBNF(ebnf);
            auto& shard = impl_->shards[shard_idx];
            std::lock_guard<std::mutex> lock(shard.mu);
            return shard.compiler->CompileGrammar(g);
        };
        const std::string_view tool_text_channel = fmt_.dialect().tool_text_channel;
        const bool has_tool_text = !tool_text_channel.empty();
        const bool can_think = enable_thinking &&
                               (!spec.thinking_channel.empty() ||
                                !spec.thinking_channel_alt.empty());
        xgrammar::CompiledGrammar initial_hdr{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar post_think_start_hdr{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar post_think_bare_hdr{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar post_start_hdr{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar bare_tool_hdr{xgrammar::NullObj{}};
        xgrammar::CompiledGrammar any_body_compiled{xgrammar::NullObj{}};
        std::vector<xgrammar::CompiledGrammar> per_tool_body_compiled;
        std::vector<std::string> tool_names;
        tool_names.reserve(allowed.size());
        per_tool_body_compiled.reserve(allowed.size());
        try {
            bare_tool_hdr = compile_ebnf(
                build_recipient_header_ebnf(allowed, spec, tool_text_channel, false, false, false));
            post_start_hdr = compile_ebnf(
                build_recipient_header_ebnf(allowed, spec, tool_text_channel, false, false, true));
            post_think_bare_hdr =
                has_tool_text
                    ? compile_ebnf(build_recipient_header_ebnf(allowed, spec, tool_text_channel,
                                                               false, true, false))
                    : bare_tool_hdr;
            post_think_start_hdr =
                has_tool_text
                    ? compile_ebnf(build_recipient_header_ebnf(allowed, spec, tool_text_channel,
                                                               false, true, true))
                    : post_start_hdr;
            initial_hdr =
                can_think
                    ? compile_ebnf(build_recipient_header_ebnf(allowed, spec, tool_text_channel,
                                                               true, has_tool_text, false))
                    : post_think_bare_hdr;
            any_body_compiled = compile_ebnf(
                build_tag_tool_ebnf(allowed, spec, TagWrapMode::both, parallel_tool_calls));
            if (allowed.size() == 1) {
                tool_names.push_back(allowed[0].name);
                per_tool_body_compiled.push_back(any_body_compiled);
            } else {
                for (const ToolEntry& entry : allowed) {
                    tool_names.push_back(entry.name);
                    std::vector<ToolEntry> single{entry};
                    per_tool_body_compiled.push_back(compile_ebnf(build_tag_tool_ebnf(
                        single, spec, TagWrapMode::both, parallel_tool_calls)));
                }
            }
        } catch (const GrammarError&) {
            throw;
        } catch (const std::exception& e) {
            throw GrammarError(std::string("failed to compile tool_choice grammar: ") + e.what());
        }
        RecipientToolConstraint::Config cfg{};
        cfg.vocab_size = vocab_size;
        cfg.tokenizer = &fmt_.tokenizer();
        cfg.message_sep_token = *spec.message_sep_token;
        cfg.turn_open_token = spec.turn_open_token;
        cfg.soft_stop_token = spec.soft_stop_token;
        cfg.hard_stop_ids = spec.hard_stop_ids;
        cfg.recipient_prefix = spec.recipient_prefix;
        cfg.thinking_channel = spec.thinking_channel;
        cfg.thinking_channel_alt = spec.thinking_channel_alt;
        cfg.tool_text_channel = tool_text_channel;
        cfg.tool_names = std::move(tool_names);
        cfg.enable_thinking = can_think;
        cfg.parallel_tool_calls = parallel_tool_calls;
        cfg.allow_bare_recipient_switch = spec.allow_bare_recipient_switch;
        if (log::is_zdr()) clear_cache();
        return std::make_shared<RecipientToolConstraint>(
            initial_hdr, post_think_start_hdr, post_think_bare_hdr, post_start_hdr, bare_tool_hdr,
            any_body_compiled, per_tool_body_compiled, std::move(cfg), prefill_ids);
    }
    try {
        if (spec.tool_framing == ToolFraming::inline_xml) {
            const TagWrapMode wrap_mode = has_special_tags
                                              ? TagWrapMode::none
                                              : (allow_prose ? TagWrapMode::close_only
                                                             : TagWrapMode::both);
            const std::string ebnf =
                build_tag_tool_ebnf(allowed, spec, wrap_mode, parallel_tool_calls);
            const std::size_t shard_idx =
                static_cast<std::size_t>(math::fnv1a64(ebnf.data(), ebnf.size()) %
                                         static_cast<uint64_t>(k_compiler_shards));
            xgrammar::Grammar g = xgrammar::Grammar::FromEBNF(ebnf);
            auto& shard = impl_->shards[shard_idx];
            std::lock_guard<std::mutex> lock(shard.mu);
            compiled = shard.compiler->CompileGrammar(g);
        } else {
            if (!spec.turn_open_token.has_value() || !spec.tool_json_channel_token.has_value() ||
                !spec.soft_stop_token.has_value()) {
                throw GrammarError("tool_choice enforcement is not supported by this chat dialect");
            }
            uint64_t key_hash = 0;
            std::vector<xgrammar::Grammar> branches;
            branches.reserve(allowed.size());
            for (const ToolEntry& entry : allowed) {
                const std::string schema = build_json_tool_schema(entry);
                key_hash = math::hash_combine(key_hash, math::fnv1a64(schema.data(), schema.size()));
                branches.push_back(xgrammar::Grammar::FromJSONSchema(
                    schema, true, std::nullopt, std::nullopt, false));
            }
            xgrammar::Grammar combined =
                branches.size() == 1 ? std::move(branches[0])
                                     : xgrammar::Grammar::Union(branches);
            const std::size_t shard_idx =
                static_cast<std::size_t>(key_hash % static_cast<uint64_t>(k_compiler_shards));
            auto& shard = impl_->shards[shard_idx];
            std::lock_guard<std::mutex> lock(shard.mu);
            compiled = shard.compiler->CompileGrammar(combined);
        }
    } catch (const GrammarError&) {
        throw;
    } catch (const std::exception& e) {
        throw GrammarError(std::string("failed to compile tool_choice grammar: ") + e.what());
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.bt_tokens = impl_->bt_tokens;
    cfg.tokenizer = &fmt_.tokenizer();

    if (spec.tool_framing == ToolFraming::inline_xml) {
        if (allow_prose) {
            cfg.start_active = false;
            if (spec.think_open_token.has_value() && spec.think_close_token.has_value()) {
                cfg.gate_trigger_on_think = true;
                cfg.think_open_token = *spec.think_open_token;
                cfg.think_close_token = *spec.think_close_token;
                cfg.initial_in_think =
                    ends_inside_think(prefill_ids, *spec.think_open_token, *spec.think_close_token);
            }
            if (has_special_tags) {
                cfg.trigger_sequence = {*spec.tool_open_token};
                cfg.soft_stop_token = spec.tool_close_token;
                cfg.override_stop_tokens = std::vector<int>{*spec.tool_close_token};
            } else {
                cfg.trigger_sequence = fmt_.tokenizer().encode(spec.tool_open, true);
            }
            cfg.reset_to_dormant_after_soft = parallel_tool_calls;
            cfg.force_hard_stop_after_soft = !parallel_tool_calls;
            cfg.loop_after_soft_stop = false;
        } else {
            if (spec.think_close_token.has_value()) {
                cfg.trigger_sequence = {*spec.think_close_token};
                cfg.think_close_token = *spec.think_close_token;
            }
            cfg.start_active = cfg.trigger_sequence.empty() ||
                               contains_token(prefill_ids, cfg.trigger_sequence[0]);
            cfg.mask_hard_stops_while_dormant = !cfg.start_active;
            if (has_special_tags) {
                cfg.prefix_tokens = {*spec.tool_open_token};
                cfg.allow_ws_before_prefix = true;
                cfg.soft_stop_token = spec.tool_close_token;
                cfg.override_stop_tokens = std::vector<int>{*spec.tool_close_token};
                cfg.force_hard_stop_after_soft = !parallel_tool_calls;
                cfg.loop_after_soft_stop = parallel_tool_calls;
                cfg.ws_token_ids = impl_->ws_token_ids;
            } else {
                std::vector<int> stops(spec.hard_stop_ids.begin(), spec.hard_stop_ids.end());
                if (spec.soft_stop_token.has_value() &&
                    !contains_token(spec.hard_stop_ids, *spec.soft_stop_token)) {
                    stops.push_back(*spec.soft_stop_token);
                }
                cfg.soft_stop_token = spec.soft_stop_token;
                cfg.override_stop_tokens = std::move(stops);
                cfg.force_hard_stop_after_soft = true;
                cfg.loop_after_soft_stop = false;
            }
        }
    } else if (allow_prose) {
        cfg.start_active = false;
        if (spec.think_open_token.has_value() && spec.think_close_token.has_value()) {
            cfg.gate_trigger_on_think = true;
            cfg.think_open_token = *spec.think_open_token;
            cfg.think_close_token = *spec.think_close_token;
            cfg.initial_in_think =
                ends_inside_think(prefill_ids, *spec.think_open_token, *spec.think_close_token);
        }
        cfg.trigger_sequence = {*spec.tool_json_channel_token};
        cfg.soft_stop_token = spec.soft_stop_token;
        cfg.override_stop_tokens = std::vector<int>{*spec.soft_stop_token};
        cfg.reset_to_dormant_after_soft = parallel_tool_calls;
        cfg.force_hard_stop_after_soft = !parallel_tool_calls;
        cfg.loop_after_soft_stop = false;
    } else {
        cfg.prefix_tokens = {*spec.turn_open_token, *spec.tool_json_channel_token};
        cfg.soft_stop_token = spec.soft_stop_token;
        cfg.override_stop_tokens = std::vector<int>{*spec.soft_stop_token};
        cfg.force_hard_stop_after_soft = !parallel_tool_calls;
        cfg.loop_after_soft_stop = parallel_tool_calls;
        if (enable_thinking && spec.think_open_token.has_value() &&
            spec.think_close_token.has_value()) {
            cfg.allow_think_turn = true;
            cfg.mask_hard_stops_while_dormant = true;
            cfg.turn_open_token = *spec.turn_open_token;
            cfg.think_open_token = *spec.think_open_token;
            cfg.think_close_token = *spec.think_close_token;
            cfg.tool_channel_token = *spec.tool_json_channel_token;
            cfg.trigger_sequence = {*spec.think_close_token};
        } else {
            cfg.start_active = true;
        }
    }

    if (log::is_zdr()) clear_cache();
    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

void GrammarCache::clear_cache() noexcept {
    if (!impl_) return;
    for (auto& shard : impl_->shards) {
        std::lock_guard<std::mutex> lock(shard.mu);
        if (shard.compiler.has_value()) shard.compiler->ClearCache();
    }
}

std::shared_ptr<TokenConstraint> GrammarCache::wrap_thinking_guard(
    const ThinkingGuardOptions& options, std::span<const int32_t> prefill_ids,
    std::shared_ptr<TokenConstraint> inner) {
    const int budget_tokens = options.budget_tokens > 0 ? options.budget_tokens : 0;
    const int loop_ngram_tokens = options.loop_ngram_tokens > 0 ? options.loop_ngram_tokens : 0;
    SEPPIA_CHECK(loop_ngram_tokens == 0 ||
                     (loop_ngram_tokens >= k_min_thinking_loop_ngram_tokens &&
                      loop_ngram_tokens <= k_max_thinking_loop_ngram_tokens),
                 "thinking_guard: loop_ngram_tokens must be <= 0 or in [8, 128]");
    if (budget_tokens == 0 && loop_ngram_tokens == 0) return inner;

    const ChatFormat::GrammarSpec spec = fmt_.grammar_spec();
    if (spec.framing == ChatFraming::recipient_header &&
        (!spec.thinking_channel.empty() || !spec.thinking_channel_alt.empty()) &&
        spec.message_sep_token.has_value() && spec.soft_stop_token.has_value()) {
        const int max_new_tokens = options.max_new_tokens > 0 ? options.max_new_tokens : 0;
        bool start_in_thinking = false;
        if (!prefill_ids.empty() && prefill_ids.back() == *spec.message_sep_token) {
            const std::string prefill_text =
                fmt_.tokenizer().decode_lossy(prefill_ids.subspan(0, prefill_ids.size() - 1));
            const std::string_view bare_pfx = lstrip_ascii_spaces_view(spec.recipient_prefix);
            if (!bare_pfx.empty()) {
                const std::size_t pos = prefill_text.rfind(bare_pfx);
                if (pos != std::string::npos) {
                    std::string_view target =
                        std::string_view(prefill_text).substr(pos + bare_pfx.size());
                    const std::size_t sp = target.find_first_of(" \t\r\n");
                    if (sp != std::string_view::npos) target = target.substr(0, sp);
                    start_in_thinking =
                        (!spec.thinking_channel.empty() && target == spec.thinking_channel) ||
                        (!spec.thinking_channel_alt.empty() &&
                         target == spec.thinking_channel_alt);
                }
            }
        }
        const auto build_recipient_force_seq = [&](std::string_view note) {
            std::vector<int32_t> seq;
            if (!note.empty()) {
                std::vector<int32_t> note_ids =
                    fmt_.tokenizer().encode("\n\n" + std::string(note), false);
                if (!contains_token(note_ids, *spec.soft_stop_token)) {
                    seq = std::move(note_ids);
                }
            }
            const std::size_t soft_stop_idx = seq.size();
            seq.push_back(*spec.soft_stop_token);
            if (inner == nullptr && !spec.trigger_sequence.empty()) {
                seq.insert(seq.end(), spec.trigger_sequence.begin(), spec.trigger_sequence.end());
            }
            return std::pair{std::move(seq), soft_stop_idx};
        };
        auto [budget_force_seq, budget_soft_stop_idx] =
            build_recipient_force_seq(options.close_note);
        auto [loop_force_seq, loop_soft_stop_idx] =
            options.loop_note == options.close_note
                ? std::pair{budget_force_seq, budget_soft_stop_idx}
                : build_recipient_force_seq(options.loop_note);
        return std::make_shared<RecipientThinkingBudgetConstraint>(
            budget_tokens, loop_ngram_tokens, max_new_tokens, *spec.message_sep_token,
            *spec.soft_stop_token, spec.turn_open_token, spec.recipient_prefix,
            spec.thinking_channel, spec.thinking_channel_alt, std::move(budget_force_seq),
            budget_soft_stop_idx, std::move(loop_force_seq), loop_soft_stop_idx, fmt_.tokenizer(),
            start_in_thinking, std::move(inner));
    }
    if (!spec.think_open_token.has_value() || !spec.think_close_token.has_value()) return inner;
    if (spec.trigger_token.has_value() && contains_token(prefill_ids, *spec.trigger_token)) {
        return inner;
    }
    if (!spec.trigger_sequence.empty() && contains_subsequence(prefill_ids, spec.trigger_sequence)) {
        return inner;
    }
    if (!spec.structured_trigger_sequence.empty() &&
        contains_subsequence(prefill_ids, spec.structured_trigger_sequence)) {
        return inner;
    }
    const int max_new_tokens = options.max_new_tokens > 0 ? options.max_new_tokens : 0;
    const bool start_in_thinking =
        ends_inside_think(prefill_ids, *spec.think_open_token, *spec.think_close_token);
    const auto build_force_sequence = [&](std::string_view note) {
        std::vector<int32_t> seq;
        if (!note.empty()) {
            std::vector<int32_t> note_ids =
                fmt_.tokenizer().encode("\n\n" + std::string(note), false);
            if (!contains_token(note_ids, *spec.think_close_token)) {
                seq = std::move(note_ids);
            }
        }
        seq.push_back(*spec.think_close_token);
        return seq;
    };
    std::vector<int32_t> budget_force_seq = build_force_sequence(options.close_note);
    std::vector<int32_t> loop_force_seq =
        options.loop_note == options.close_note ? budget_force_seq
                                                : build_force_sequence(options.loop_note);
    return std::make_shared<ThinkingBudgetConstraint>(
        budget_tokens, loop_ngram_tokens, max_new_tokens, *spec.think_open_token,
        *spec.think_close_token, std::move(budget_force_seq), std::move(loop_force_seq),
        fmt_.tokenizer(), start_in_thinking, std::move(inner));
}

}  // namespace seppia::text
