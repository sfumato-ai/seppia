#include "../models/muse_glimmer_chat_fixture.h"
#include "models/common/registry.h"
#include "models/deepseek/prompt.h"
#include "models/muse_glimmer/prompt.h"
#include "models/qwen35/prompt.h"
#include "models/qwen4/prompt.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
using Json = nlohmann::json;
using OJson = nlohmann::ordered_json;

constexpr std::array<std::string_view, 5> k_mg_specials = {
    "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>",
};

struct WireChunk {
    bool is_special = false;
    std::string text;
};

struct EncodedStream {
    ChatFormat fmt;
    std::vector<int32_t> ids;
};

struct StreamAudit {
    Completion accumulated;
    Completion reconstructed;
    std::vector<std::string> emitted_names;
    std::vector<std::size_t> arg_delta_counts;
    std::vector<Delta> raw_deltas;
};

std::string encode_bytelevel_piece(std::string_view raw) {
    static const std::array<std::string, 256> k_map = [] {
        std::array<std::string, 256> out{};
        std::int32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const bool visible =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            out[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        }
        return out;
    }();
    std::string sym;
    sym.reserve(raw.size() * 2u);
    for (const char c : raw) sym += k_map[static_cast<unsigned char>(c)];
    return sym;
}

EncodedStream build_chunked_stream(std::span<const std::string_view> specials,
                                   const ChatDialect& dialect,
                                   const std::vector<WireChunk>& chunks) {
    Json vocab = Json::object();
    std::unordered_map<std::string, int32_t> piece_ids;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        vocab[sym] = b;
        piece_ids[sym] = b;
    }

    Json added = Json::array();
    std::unordered_map<std::string, int32_t> special_ids;
    int32_t next_id = 256;
    for (const std::string_view sp : specials) {
        special_ids[std::string(sp)] = next_id;
        added.push_back(Json{{"id", next_id++},
                             {"content", std::string(sp)},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
    }

    std::vector<int32_t> ids;
    ids.reserve(chunks.size());
    for (const WireChunk& ch : chunks) {
        if (ch.is_special) {
            ids.push_back(special_ids.at(ch.text));
            continue;
        }
        if (ch.text.empty()) continue;
        const std::string sym = encode_bytelevel_piece(ch.text);
        auto [it, inserted] = piece_ids.emplace(sym, next_id);
        if (inserted) {
            vocab[sym] = next_id++;
        }
        ids.push_back(it->second);
    }

    const Json root = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", std::string(test::k_test_split_regex)}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", vocab},
          {"merges", Json::array()}}},
    };
    return EncodedStream{
        ChatFormat::from_parts(Tokenizer::from_json(root.dump()), "{{ messages[0].content }}",
                               dialect),
        std::move(ids),
    };
}

std::vector<WireChunk> slice_chunks(const std::vector<WireChunk>& parts, std::size_t step,
                                    uint64_t random_seed) {
    std::mt19937_64 rng(random_seed);
    std::vector<WireChunk> out;
    for (const WireChunk& p : parts) {
        if (p.is_special || step == 0u) {
            out.push_back(p);
            continue;
        }
        std::size_t pos = 0;
        while (pos < p.text.size()) {
            std::size_t take = step;
            if (random_seed != 0u) {
                take = 1u + static_cast<std::size_t>(rng() % 7u);
            }
            take = std::min(take, p.text.size() - pos);
            out.push_back({false, p.text.substr(pos, take)});
            pos += take;
        }
    }
    return out;
}

StreamAudit run_audited(const ChatFormat& fmt, std::span<const int32_t> ids, StreamOptions opts) {
    StreamParser parser = fmt.parser({}, std::move(opts));
    StreamAudit audit;
    for (const int32_t id : ids) parser.feed(id, audit.raw_deltas);
    parser.finish(audit.raw_deltas);

    for (const Delta& d : audit.raw_deltas) {
        audit.reconstructed.reasoning_content += d.reasoning_content;
        audit.reconstructed.content += d.content;
        if (!d.tool_call.has_value()) continue;
        const ToolCallDelta& tc = *d.tool_call;
        const std::size_t idx = static_cast<std::size_t>(tc.index);
        if (tc.name.has_value()) {
            audit.emitted_names.push_back(*tc.name);
            SEPPIA_TEST_EQ(idx, audit.reconstructed.tool_calls.size());
            audit.reconstructed.tool_calls.push_back(
                ToolCall{tc.id.value_or(""), *tc.name, tc.arguments});
            audit.arg_delta_counts.push_back(tc.arguments.empty() ? 0u : 1u);
        } else {
            SEPPIA_TEST_CHECK(idx < audit.reconstructed.tool_calls.size());
            audit.reconstructed.tool_calls[idx].arguments += tc.arguments;
            if (!tc.arguments.empty()) ++audit.arg_delta_counts[idx];
        }
    }

    audit.accumulated = parser.result();
    SEPPIA_TEST_EQ(audit.reconstructed.reasoning_content, audit.accumulated.reasoning_content);
    SEPPIA_TEST_EQ(audit.reconstructed.content, audit.accumulated.content);
    SEPPIA_TEST_EQ(audit.reconstructed.tool_calls.size(), audit.accumulated.tool_calls.size());
    SEPPIA_TEST_EQ(audit.emitted_names.size(), audit.accumulated.tool_calls.size());
    for (std::size_t i = 0; i < audit.accumulated.tool_calls.size(); ++i) {
        SEPPIA_TEST_EQ(audit.reconstructed.tool_calls[i].name, audit.accumulated.tool_calls[i].name);
        SEPPIA_TEST_EQ(audit.reconstructed.tool_calls[i].arguments,
                       audit.accumulated.tool_calls[i].arguments);
        SEPPIA_TEST_EQ(audit.emitted_names[i], audit.accumulated.tool_calls[i].name);
    }
    return audit;
}

std::string repeat_dotted(std::string_view unit, std::size_t count) {
    std::string out;
    out.reserve(unit.size() * count + count);
    for (std::size_t i = 0; i < count; ++i) {
        if (i > 0u) out.push_back('.');
        out.append(unit);
    }
    return out;
}

bool oracle_is_repeat(std::string_view text, std::string_view unit) noexcept {
    if (unit.empty() || text.size() < unit.size()) return false;
    std::size_t pos = 0;
    while (true) {
        if (text.substr(pos).size() < unit.size()) return false;
        if (text.substr(pos, unit.size()) != unit) return false;
        pos += unit.size();
        if (pos == text.size()) return true;
        if (text[pos] != '.') return false;
        ++pos;
    }
}

std::string oracle_collapse(const OJson& tools, std::string_view emitted) {
    if (!tools.is_array()) return std::string(emitted);
    std::vector<std::string> candidates;
    std::vector<std::string> namespace_names;

    const auto get_str_field = [](const OJson& obj, const char* key) -> std::string_view {
        if (!obj.is_object()) return {};
        const auto it = obj.find(key);
        if (it == obj.end() || !it->is_string()) return {};
        return it->get_ref<const std::string&>();
    };
    const auto fn_obj = [](const OJson& entry) -> const OJson& {
        if (entry.is_object()) {
            const auto it = entry.find("function");
            if (it != entry.end() && it->is_object()) return *it;
        }
        return entry;
    };

    for (const OJson& tool : tools) {
        if (!tool.is_object()) continue;
        const auto type_it = tool.find("type");
        const bool is_ns = type_it != tool.end() && *type_it == "namespace";
        if (!is_ns) {
            const std::string_view nm = get_str_field(fn_obj(tool), "name");
            if (!nm.empty()) candidates.emplace_back(nm);
            continue;
        }
        const std::string_view ns_name = get_str_field(tool, "name");
        if (ns_name.empty()) continue;
        namespace_names.emplace_back(ns_name);
        const auto mem_it = tool.find("tools");
        if (mem_it == tool.end() || !mem_it->is_array()) continue;
        for (const OJson& mem : *mem_it) {
            const std::string_view fn_name = get_str_field(fn_obj(mem), "name");
            if (!fn_name.empty()) {
                candidates.push_back(std::string(ns_name) + "." + std::string(fn_name));
            }
        }
    }

    std::string best;
    for (const std::string& cand : candidates) {
        if (cand.size() > best.size() && oracle_is_repeat(emitted, cand)) {
            best = cand;
        }
    }
    if (best.empty() || best == emitted) return std::string(emitted);
    const bool ambiguous = std::any_of(namespace_names.begin(), namespace_names.end(),
                                       [&](const std::string& ns) {
                                           return ns.size() >= best.size() &&
                                                  emitted.size() > ns.size() &&
                                                  emitted.starts_with(ns) &&
                                                  emitted[ns.size()] == '.';
                                       });
    if (ambiguous) return std::string(emitted);
    return best;
}

bool oracle_has_string_param(const OJson& tools, std::string_view fn_name, std::string_view param) {
    if (!tools.is_array()) return false;
    for (const OJson& tool : tools) {
        if (!tool.is_object()) continue;
        const auto type_it = tool.find("type");
        if (type_it != tool.end() && *type_it == "namespace") continue;
        const OJson* fn = &tool;
        if (const auto fit = tool.find("function"); fit != tool.end() && fit->is_object()) {
            fn = &*fit;
        }
        const auto nit = fn->find("name");
        if (nit == fn->end() || !nit->is_string() || nit->get_ref<const std::string&>() != fn_name) {
            continue;
        }
        const OJson* params = nullptr;
        if (const auto pit = fn->find("parameters"); pit != fn->end()) {
            params = &*pit;
        } else if (const auto iit = fn->find("input_schema"); iit != fn->end()) {
            params = &*iit;
        }
        if (params == nullptr || !params->is_object()) return false;
        const auto props_it = params->find("properties");
        if (props_it == params->end() || !props_it->is_object()) return false;
        const auto field_it = props_it->find(std::string(param));
        if (field_it == props_it->end() || !field_it->is_object()) return false;
        const auto ft = field_it->find("type");
        return ft != field_it->end() && ft->is_string() && ft->get_ref<const std::string&>() == "string";
    }
    return false;
}

OJson make_openai_fn(std::string_view name, OJson props) {
    return OJson{
        {"type", "function"},
        {"function",
         {{"name", name}, {"parameters", {{"type", "object"}, {"properties", std::move(props)}}}}},
    };
}

OJson make_anthropic_fn(std::string_view name, OJson props) {
    return OJson{
        {"name", name},
        {"input_schema", {{"type", "object"}, {"properties", std::move(props)}}},
    };
}

OJson make_flat_fn(std::string_view name, OJson props) {
    return OJson{
        {"type", "function"},
        {"name", name},
        {"parameters", {{"type", "object"}, {"properties", std::move(props)}}},
    };
}

std::vector<WireChunk> make_mg_invoke_turn(std::string_view recipient, std::string_view invoke_name,
                                           std::string_view param_name,
                                           std::string_view param_value) {
    return {
        {false, " to=self"},
        {true, "<|message|>"},
        {false, "Check " + std::string(invoke_name)},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=" + std::string(recipient)},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"" + std::string(invoke_name) +
                    "\">\n<atem:parameter name=\"" + std::string(param_name) + "\">" +
                    std::string(param_value) + "</atem:parameter>\n</atem:invoke>\n"
                    "</atem:function_calls>"},
        {true, "<|eot|>"},
    };
}

void test_algebraic_collapse_oracle_and_permutations() {
    const ChatFormat fmt = test::make_muse_glimmer_chat_format();
    const OJson str_prop = {{"v", {{"type", "string"}}}};

    const std::array<OJson, 3> base_tools = {
        make_openai_fn("a", str_prop),
        make_anthropic_fn("a.a", str_prop),
        make_flat_fn("a.a.a", str_prop),
    };

    std::array<std::size_t, 3> perm = {0, 1, 2};
    do {
        OJson tools = OJson::array();
        for (const std::size_t idx : perm) tools.push_back(base_tools[idx]);
        for (std::size_t k = 1; k <= 12; ++k) {
            const std::string emitted = repeat_dotted("a", k);
            const std::string expected = oracle_collapse(tools, emitted);
            const std::string raw =
                " to=self<|message|>plan<|eom|><|start|>assistant to=a<|message|>"
                "<atem:function_calls>\n<atem:invoke name=\"" + emitted +
                "\">\n<atem:parameter name=\"v\">123</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>";
            StreamOptions opts;
            opts.tools = tools;
            const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, expected);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, std::string(R"({"v":"123"})"));
        }
    } while (std::next_permutation(perm.begin(), perm.end()));

    const std::array<OJson, 4> ns_variants = {
        OJson{{"type", "namespace"}, {"name", "a"}},
        OJson{{"type", "namespace"}, {"name", "a"}, {"tools", OJson::array()}},
        OJson{{"type", "namespace"}, {"name", "a"}, {"tools", OJson::array({OJson{{"name", "b"}}})}},
        OJson{{"type", "namespace"}, {"name", "a.a"}, {"tools", OJson::array()}},
    };

    for (const OJson& ns_entry : ns_variants) {
        const std::array<OJson, 2> orders = {
            OJson::array({ns_entry, base_tools[0], base_tools[1], base_tools[2]}),
            OJson::array({base_tools[2], base_tools[1], base_tools[0], ns_entry}),
        };
        for (const OJson& tools : orders) {
            for (std::size_t k = 1; k <= 9; ++k) {
                const std::string emitted = repeat_dotted("a", k);
                const std::string expected = oracle_collapse(tools, emitted);
                const bool expect_str = oracle_has_string_param(tools, expected, "v");
                const std::string raw =
                    " to=self<|message|>plan<|eom|><|start|>assistant to=a<|message|>"
                    "<atem:function_calls>\n<atem:invoke name=\"" + emitted +
                    "\">\n<atem:parameter name=\"v\">123</atem:parameter>\n"
                    "</atem:invoke>\n</atem:function_calls><|eot|>";
                StreamOptions opts;
                opts.tools = tools;
                const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
                SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
                SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, expected);
                SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments,
                               expect_str ? std::string(R"({"v":"123"})")
                                          : std::string(R"({"v":123})"));
            }
        }
    }

    const OJson ns_with_member = {
        {"type", "namespace"},
        {"name", "search"},
        {"tools",
         OJson::array({
             make_openai_fn("search", str_prop),
             OJson{{"name", "open"}},
             make_anthropic_fn("deep.find", str_prop),
         })},
    };
    const OJson ns_tools = OJson::array({make_openai_fn("search", str_prop), ns_with_member});
    for (const auto& [emitted, expected] : std::array<std::pair<std::string_view, std::string_view>, 7>{
             std::pair{"search", "search"},
             std::pair{"search.search", "search.search"},
             std::pair{"search.search.search", "search.search.search"},
             std::pair{"search.search.search.search", "search.search"},
             std::pair{"search.open.search.open", "search.open"},
             std::pair{"search.deep.find.search.deep.find", "search.deep.find"},
             std::pair{"search.open.search", "search.open.search"},
         }) {
        SEPPIA_TEST_EQ(oracle_collapse(ns_tools, emitted), std::string(expected));
        const std::string raw =
            " to=self<|message|>plan<|eom|><|start|>assistant to=search<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"" + std::string(emitted) +
            "\">\n<atem:parameter name=\"v\">123</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = ns_tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string(expected));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments,
                       emitted == "search" ? std::string(R"({"v":"123"})")
                                           : std::string(R"({"v":123})"));
    }

    const std::array<OJson, 2> empty_name_namespaces = {
        OJson::array({OJson{{"type", "namespace"},
                            {"name", ""},
                            {"tools", OJson::array({make_openai_fn("Bash", str_prop)})}}}),
        OJson::array({OJson{{"type", "namespace"},
                            {"tools", OJson::array({make_openai_fn("Bash", str_prop)})}}}),
    };
    for (const OJson& empty_ns_tools : empty_name_namespaces) {
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\".Bash..Bash\">\n"
            "<atem:parameter name=\"v\">123</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = empty_ns_tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string(".Bash..Bash"));
    }

    for (const OJson& dotted_ns : {
             OJson{{"type", "namespace"}, {"name", "a.a"}},
             OJson{{"type", "namespace"}, {"name", "a.a"}, {"tools", OJson::array()}},
             OJson{{"type", "namespace"}, {"name", "a.a"}, {"tools", OJson::array({OJson{{"name", "b"}}})}},
         }) {
        const OJson dotted_tools = OJson::array({make_openai_fn("a", str_prop), dotted_ns});
        for (const auto& [emitted, expected, expect_str] :
             std::array<std::tuple<std::string_view, std::string_view, bool>, 4>{
                 std::tuple{"a", "a", true},
                 std::tuple{"a.a", "a", true},
                 std::tuple{"a.a.a", "a.a.a", false},
                 std::tuple{"a.a.a.a", "a.a.a.a", false},
             }) {
            SEPPIA_TEST_EQ(oracle_collapse(dotted_tools, emitted), std::string(expected));
            const std::string raw =
                " to=a<|message|><atem:function_calls>\n<atem:invoke name=\"" +
                std::string(emitted) +
                "\">\n<atem:parameter name=\"v\">123</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>";
            StreamOptions opts;
            opts.tools = dotted_tools;
            const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string(expected));
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments,
                           expect_str ? std::string(R"({"v":"123"})")
                                      : std::string(R"({"v":123})"));
        }
    }

    {
        const OJson dotted_member_tools = OJson::array({
            make_openai_fn("a", str_prop),
            OJson{{"type", "namespace"},
                  {"name", "a.a"},
                  {"tools", OJson::array({OJson{{"name", "a"}}})}},
        });
        for (const auto& [emitted, expected] : std::array<std::pair<std::string_view, std::string_view>, 3>{
                 std::pair{"a.a.a", "a.a.a"},
                 std::pair{"a.a.a.a", "a.a.a.a"},
                 std::pair{"a.a.a.a.a.a", "a.a.a"},
             }) {
            SEPPIA_TEST_EQ(oracle_collapse(dotted_member_tools, emitted), std::string(expected));
            const std::string raw =
                " to=a<|message|><atem:function_calls>\n<atem:invoke name=\"" +
                std::string(emitted) +
                "\">\n<atem:parameter name=\"v\">123</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>";
            StreamOptions opts;
            opts.tools = dotted_member_tools;
            const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string(expected));
        }
    }
}

void test_streaming_delta_purity_and_live_string_streaming() {
    const OJson rich_props = {
        {"cmd", {{"type", "string"}}},
        {"opt_str", {{"type", OJson::array({"string", "null"})}}},
        {"flag_null_str", {{"type", "string"}, {"nullable", true}}},
        {"any_str", {{"anyOf", OJson::array({OJson{{"type", "string"}}, OJson{{"type", "null"}}})}}},
        {"count", {{"type", "integer"}}},
        {"ratio", {{"type", "number"}}},
        {"enabled", {{"type", "boolean"}}},
        {"items", {{"type", "array"}}},
        {"meta", {{"type", "object"}}},
    };
    const OJson tools = OJson::array({make_openai_fn("Bash", rich_props)});

    const std::string long_payload(256u, 'x');
    const std::vector<WireChunk> live_parts = {
        {false, " to=self"},
        {true, "<|message|>"},
        {false, "running"},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash.Bash\">\n"
                "<atem:parameter name=\"cmd\">" + long_payload + "</atem:parameter>\n"
                "<atem:parameter name=\"opt_str\">123</atem:parameter>\n"
                "<atem:parameter name=\"flag_null_str\">null</atem:parameter>\n"
                "<atem:parameter name=\"any_str\">true</atem:parameter>\n"
                "<atem:parameter name=\"count\">42</atem:parameter>\n"
                "<atem:parameter name=\"ratio\">3.5</atem:parameter>\n"
                "<atem:parameter name=\"enabled\">false</atem:parameter>\n"
                "<atem:parameter name=\"items\">[1, 2, 3]</atem:parameter>\n"
                "<atem:parameter name=\"meta\">{\"ok\": true}</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>"},
        {true, "<|eot|>"},
    };

    for (const std::size_t step : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                                   std::size_t{5}, std::size_t{13}}) {
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(live_parts, step, 0u));
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));

        for (const Delta& d : got.raw_deltas) {
            if (d.tool_call.has_value() && d.tool_call->name.has_value()) {
                SEPPIA_TEST_EQ(*d.tool_call->name, std::string("Bash"));
            }
        }

        const OJson parsed = OJson::parse(got.accumulated.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(parsed.at("cmd").get<std::string>(), long_payload);
        SEPPIA_TEST_CHECK(parsed.at("opt_str").is_string());
        SEPPIA_TEST_EQ(parsed.at("opt_str").get<std::string>(), std::string("123"));
        SEPPIA_TEST_CHECK(parsed.at("flag_null_str").is_null());
        SEPPIA_TEST_CHECK(parsed.at("any_str").is_string());
        SEPPIA_TEST_EQ(parsed.at("any_str").get<std::string>(), std::string("true"));
        SEPPIA_TEST_CHECK(parsed.at("count").is_number_integer());
        SEPPIA_TEST_EQ(parsed.at("count").get<int>(), 42);
        SEPPIA_TEST_CHECK(parsed.at("ratio").is_number_float());
        SEPPIA_TEST_EQ(parsed.at("ratio").get<double>(), 3.5);
        SEPPIA_TEST_CHECK(parsed.at("enabled").is_boolean());
        SEPPIA_TEST_EQ(parsed.at("enabled").get<bool>(), false);
        SEPPIA_TEST_CHECK(parsed.at("items").is_array());
        SEPPIA_TEST_EQ(parsed.at("items").size(), std::size_t{3});
        SEPPIA_TEST_CHECK(parsed.at("meta").is_object());
        SEPPIA_TEST_EQ(parsed.at("meta").at("ok").get<bool>(), true);
    }

    const auto make_streaming_probe = [&](std::string_view invoke_name) {
        const std::vector<WireChunk> parts = {
            {false, " to=Bash"},
            {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"" + std::string(invoke_name) +
                        "\">\n<atem:parameter name=\"cmd\">" + long_payload},
        };
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(parts, 1u, 0u));
        StreamOptions opts;
        opts.tools = tools;
        StreamParser parser = enc.fmt.parser({}, std::move(opts));
        std::vector<Delta> deltas;
        for (const int32_t id : enc.ids) parser.feed(id, deltas);
        std::size_t pre_close_arg_bytes = 0;
        std::size_t pre_close_arg_chunks = 0;
        for (const Delta& d : deltas) {
            if (d.tool_call.has_value() && !d.tool_call->arguments.empty()) {
                pre_close_arg_bytes += d.tool_call->arguments.size();
                ++pre_close_arg_chunks;
            }
        }
        return std::pair{pre_close_arg_chunks, pre_close_arg_bytes};
    };

    const auto [collapsed_chunks, collapsed_bytes] = make_streaming_probe("Bash.Bash");
    const auto [unknown_chunks, unknown_bytes] = make_streaming_probe("Unknown.Unknown");
    SEPPIA_TEST_CHECK(collapsed_chunks >= 10u);
    SEPPIA_TEST_CHECK(collapsed_bytes >= 180u);
    SEPPIA_TEST_EQ(unknown_chunks, std::size_t{0});
    SEPPIA_TEST_EQ(unknown_bytes, std::size_t{0});
}

void test_literal_inner_tags_with_collapsed_names() {
    const OJson tools = OJson::array({
        make_openai_fn("Bash",
                       {{"command", {{"type", "string"}}}, {"timeout", {{"type", "integer"}}}}),
    });

    const std::string hostile_cmd =
        "cat <<'EOF'\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"bogus\">not_a_real_param</atem:parameter>\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"command\">duplicate_not_real</atem:parameter>\n"
        "<atem:invoke name=\"Bash.Bash\">\n"
        "<atem:parameter name=\"command\">nested</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n"
        "EOF";

    const std::vector<WireChunk> parts = {
        {false, " to=self"},
        {true, "<|message|>"},
        {false, "Emit literal XML via Bash.Bash"},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
                "<atem:parameter name=\"command\">" + hostile_cmd + "</atem:parameter>\n"
                "<atem:parameter name=\"timeout\">30</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>"},
        {true, "<|eot|>"},
    };

    for (const auto& [step, seed] : std::array<std::pair<std::size_t, uint64_t>, 7>{
             std::pair{std::size_t{0}, uint64_t{0}}, std::pair{std::size_t{1}, uint64_t{0}},
             std::pair{std::size_t{2}, uint64_t{0}}, std::pair{std::size_t{3}, uint64_t{0}},
             std::pair{std::size_t{5}, uint64_t{0}}, std::pair{std::size_t{7}, uint64_t{0}},
             std::pair{std::size_t{1}, uint64_t{625100u}},
         }) {
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(parts, step, seed));
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        const OJson args = OJson::parse(got.accumulated.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(args.at("command").get<std::string>(), hostile_cmd);
        SEPPIA_TEST_CHECK(args.at("timeout").is_number_integer());
        SEPPIA_TEST_EQ(args.at("timeout").get<int>(), 30);
    }

    const std::vector<WireChunk> unclosed_param = {
        {false, " to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
                "<atem:parameter name=\"command\">echo 123\n"
                "<atem:parameter name=\"timeout\">15</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>"},
        {true, "<|eot|>"},
    };
    for (const std::size_t step : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(unclosed_param, step, 0u));
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        const OJson args = OJson::parse(got.accumulated.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(args.at("command").get<std::string>(), std::string("echo 123\n"));
        SEPPIA_TEST_EQ(args.at("timeout").get<int>(), 15);
    }
}

void test_bpe_boundary_framing_and_truncation_sweep() {
    const OJson tools = OJson::array({
        make_openai_fn("Bash", {{"command", {{"type", "string"}}}}),
        make_openai_fn("Read", {{"file_path", {{"type", "string"}}}, {"limit", {{"type", "integer"}}}}),
    });

    const std::array<std::vector<WireChunk>, 5> seam_splits = {
        std::vector<WireChunk>{
            {false, " to=Bash"}, {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"Bash"},
            {false, ".Bash\">\n<atem:parameter name=\"command\">123</atem:parameter>\n"
                    "</atem:invoke>\n</atem:function_calls>"},
            {true, "<|eot|>"},
        },
        std::vector<WireChunk>{
            {false, " to=Bash"}, {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"Bash."},
            {false, "Bash\">\n<atem:parameter name=\"command\">123</atem:parameter>\n"
                    "</atem:invoke>\n</atem:function_calls>"},
            {true, "<|eot|>"},
        },
        std::vector<WireChunk>{
            {false, " to=Bash"}, {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\""},
            {false, ">\n<atem:parameter name=\"command\">123</atem:parameter>\n"
                    "</atem:invoke>\n</atem:function_calls>"},
            {true, "<|eot|>"},
        },
        std::vector<WireChunk>{
            {false, " to=Bash"}, {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"  \tBash.Bash.Bash\t  \">\n"
                    "<atem:parameter name=\"command\">123</atem:parameter>\n"
                    "</atem:invoke>\n</atem:function_calls>"},
            {true, "<|eot|>"},
        },
        std::vector<WireChunk>{
            {false, " to=Bash.Bash"}, {true, "<|message|>"},
            {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n<atem:parameter"},
            {false, " name=\"command\">123</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"},
            {true, "<|eot|>"},
        },
    };
    for (const std::vector<WireChunk>& chunks : seam_splits) {
        const EncodedStream enc =
            build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(), chunks);
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, std::string(R"({"command":"123"})"));
    }

    const std::vector<WireChunk> multi_frame = {
        {false, " to=self"},
        {true, "<|message|>"},
        {false, "Thinking about Bash.Bash and Read.Read."},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=user"},
        {true, "<|message|>"},
        {false, "Note: Bash.Bash will run now."},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
                "<atem:parameter name=\"command\">echo Bash.Bash</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>"},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=Read"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Read.Read.Read\">\n"
                "<atem:parameter name=\"file_path\">99</atem:parameter>\n"
                "<atem:parameter name=\"limit\">99</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>"},
        {true, "<|eot|>"},
    };
    for (const std::size_t step : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(multi_frame, step, 0u));
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.reasoning_content,
                       std::string("Thinking about Bash.Bash and Read.Read."));
        SEPPIA_TEST_EQ(got.accumulated.content, std::string("Note: Bash.Bash will run now."));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments,
                       std::string(R"({"command":"echo Bash.Bash"})"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[1].name, std::string("Read"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[1].arguments,
                       std::string(R"({"file_path":"99","limit":99})"));
    }

    const ChatFormat fmt = test::make_muse_glimmer_chat_format();
    for (const std::string_view empty_name : {"", "   ", "\t"}) {
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"" +
            std::string(empty_name) + "\">\n</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_CHECK(got.accumulated.tool_calls.empty());
    }
    for (const std::string_view weird :
         {".", "..", "...", ".Bash", "Bash.", ".Bash.Bash", "Bash.Bash.", "Bash..Bash"}) {
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"" + std::string(weird) +
            "\">\n</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string(weird));
    }

    const std::string raw_json_fallback =
        " to=Bash<|message|><atem:function_calls>\n"
        R"({"name":"Bash.Bash","arguments":{"command":"123"}})"
        "\n</atem:function_calls><|eot|>";
    {
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got =
            run_audited(fmt, fmt.tokenizer().encode(raw_json_fallback, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash.Bash"));
    }

    const std::string full_turn =
        " to=self<|message|>Plan.<|eom|><|start|>assistant to=Bash<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
        "<atem:parameter name=\"command\">ls -la</atem:parameter>\n</atem:invoke>\n"
        "<atem:invoke name=\"Read.Read.Read\">\n"
        "<atem:parameter name=\"file_path\">7</atem:parameter>\n"
        "<atem:parameter name=\"limit\">7</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    const std::vector<int32_t> full_ids = fmt.tokenizer().encode(full_turn, true);
    for (std::size_t cut = 0; cut <= full_ids.size(); ++cut) {
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got =
            run_audited(fmt, std::span<const int32_t>(full_ids.data(), cut), opts);
        for (const ToolCall& tc : got.accumulated.tool_calls) {
            SEPPIA_TEST_CHECK(tc.name == "Bash" || tc.name == "Read");
        }
        for (const std::string& nm : got.emitted_names) {
            SEPPIA_TEST_CHECK(nm == "Bash" || nm == "Read");
        }
    }

    const std::vector<WireChunk> multi_block_turn = {
        {false, " to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
                "<atem:parameter name=\"command\">ls -la</atem:parameter>\n</atem:invoke>\n"
                "<atem:invoke name=\"Read.Read.Read\">\n"
                "<atem:parameter name=\"file_path\">7</atem:parameter>\n"
                "<atem:parameter name=\"limit\">7</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>"},
        {true, "<|eot|>"},
    };
    for (const std::size_t step : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
        const EncodedStream enc =
            build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                 slice_chunks(multi_block_turn, step, 0u));
        StreamOptions single_opts;
        single_opts.tools = tools;
        single_opts.parallel_tool_calls = false;
        const StreamAudit single_got = run_audited(enc.fmt, enc.ids, single_opts);
        SEPPIA_TEST_EQ(single_got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(single_got.accumulated.tool_calls[0].name, std::string("Bash"));
        SEPPIA_TEST_EQ(single_got.accumulated.tool_calls[0].arguments,
                       std::string(R"({"command":"ls -la"})"));
    }

    const std::vector<WireChunk> two_blocks_turn = {
        {false, " to=Bash"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
                "<atem:parameter name=\"command\">11</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>"},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=user"},
        {true, "<|message|>"},
        {false, "Keeping Bash.Bash literal between blocks."},
        {true, "<|eom|>"},
        {true, "<|start|>"},
        {false, "assistant to=Read"},
        {true, "<|message|>"},
        {false, "<atem:function_calls>\n<atem:invoke name=\"Read.Read.Read\">\n"
                "<atem:parameter name=\"file_path\">22</atem:parameter>\n"
                "<atem:parameter name=\"limit\">22</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>"},
        {true, "<|eot|>"},
    };
    for (const std::size_t step : {std::size_t{0}, std::size_t{1}, std::size_t{4}}) {
        const EncodedStream enc =
            build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                 slice_chunks(two_blocks_turn, step, 0u));
        StreamOptions opts;
        opts.tools = tools;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.content,
                       std::string("Keeping Bash.Bash literal between blocks."));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, std::string(R"({"command":"11"})"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[1].name, std::string("Read"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[1].arguments,
                       std::string(R"({"file_path":"22","limit":22})"));
    }
}

void test_adversarial_scale_unicode_options_and_all_families() {
    const ChatFormat fmt = test::make_muse_glimmer_chat_format();
    const OJson str_prop = {{"x", {{"type", "string"}}}};

    const OJson bash_tools = OJson::array({make_openai_fn("Bash", str_prop)});
    for (const std::size_t repeat :
         {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5}, std::size_t{10},
          std::size_t{25}, std::size_t{64}, std::size_t{100}}) {
        const std::string repeated = repeat_dotted("Bash", repeat);
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"" + repeated +
            "\">\n<atem:parameter name=\"x\">42</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = bash_tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, std::string("Bash"));
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, std::string(R"({"x":"42"})"));
    }

    OJson big_catalog = OJson::array();
    for (int i = 0; i < 240; ++i) {
        big_catalog.push_back(make_openai_fn("mcp.svc" + std::to_string(i / 8) + ".op" + std::to_string(i),
                                             str_prop));
    }
    big_catalog.push_back(make_openai_fn("Bash", str_prop));
    big_catalog.push_back(make_openai_fn("Search", str_prop));
    big_catalog.push_back(make_openai_fn("Search.Search", str_prop));
    big_catalog.push_back(OJson{
        {"type", "namespace"},
        {"name", "git"},
        {"tools", OJson::array({OJson{{"name", "git"}}, OJson{{"name", "status"}}})},
    });
    big_catalog.push_back(make_openai_fn("ambig", str_prop));
    big_catalog.push_back(OJson{{"type", "namespace"}, {"name", "ambig"}, {"tools", OJson::array()}});

    const std::array<std::pair<std::string, std::string>, 16> parallel_cases = {
        std::pair{repeat_dotted("Bash", 2), "Bash"},
        std::pair{repeat_dotted("Bash", 5), "Bash"},
        std::pair{repeat_dotted("mcp.svc0.op0", 2), "mcp.svc0.op0"},
        std::pair{repeat_dotted("mcp.svc15.op123", 3), "mcp.svc15.op123"},
        std::pair{repeat_dotted("mcp.svc29.op239", 4), "mcp.svc29.op239"},
        std::pair{repeat_dotted("Search", 1), "Search"},
        std::pair{repeat_dotted("Search", 2), "Search.Search"},
        std::pair{repeat_dotted("Search", 3), "Search"},
        std::pair{repeat_dotted("Search", 4), "Search.Search"},
        std::pair{"git.git", "git.git"},
        std::pair{"git.git.git.git", "git.git"},
        std::pair{"git.status.git.status", "git.status"},
        std::pair{"ambig.ambig", "ambig.ambig"},
        std::pair{"ambig", "ambig"},
        std::pair{"Ghost.Ghost", "Ghost.Ghost"},
        std::pair{"Bash.Search", "Bash.Search"},
    };
    std::string body = "<atem:function_calls>\n";
    for (const auto& [emitted, _] : parallel_cases) {
        body += "<atem:invoke name=\"" + emitted +
                "\">\n<atem:parameter name=\"x\">7</atem:parameter>\n</atem:invoke>\n";
    }
    body += "</atem:function_calls>";

    const std::vector<WireChunk> big_turn = {
        {false, " to=Bash"},
        {true, "<|message|>"},
        {false, body},
        {true, "<|eot|>"},
    };
    for (const std::size_t step : {std::size_t{0}, std::size_t{3}, std::size_t{7}}) {
        const EncodedStream enc = build_chunked_stream(k_mg_specials, models::muse_glimmer::chat_dialect(),
                                                       slice_chunks(big_turn, step, 0u));
        StreamOptions opts;
        opts.tools = big_catalog;
        const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), parallel_cases.size());
        for (std::size_t i = 0; i < parallel_cases.size(); ++i) {
            const std::string& exp_name = parallel_cases[i].second;
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[i].name, exp_name);
            const bool expect_str = oracle_has_string_param(big_catalog, exp_name, "x");
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[i].arguments,
                           expect_str ? std::string(R"({"x":"7"})") : std::string(R"({"x":7})"));
        }
    }

    const OJson unicode_tools = OJson::array({
        make_openai_fn("\xe5\xb7\xa5\xe5\x85\xb7", str_prop),
        make_openai_fn("caf\xc3\xa9", str_prop),
        make_openai_fn("tool-v2_alpha", str_prop),
        make_openai_fn("a:b/c", str_prop),
        make_openai_fn("x", str_prop),
        make_openai_fn("Bash", str_prop),
    });
    for (const auto& [emitted, expected, expect_str] :
         std::array<std::tuple<std::string, std::string, bool>, 6>{
             std::tuple{"\xe5\xb7\xa5\xe5\x85\xb7.\xe5\xb7\xa5\xe5\x85\xb7",
                        "\xe5\xb7\xa5\xe5\x85\xb7", true},
             std::tuple{"caf\xc3\xa9.caf\xc3\xa9.caf\xc3\xa9", "caf\xc3\xa9", true},
             std::tuple{"tool-v2_alpha.tool-v2_alpha", "tool-v2_alpha", true},
             std::tuple{"a:b/c.a:b/c", "a:b/c", true},
             std::tuple{"x.x.x.x", "x", true},
             std::tuple{"bash.bash", "bash.bash", false},
         }) {
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"" + emitted +
            "\">\n<atem:parameter name=\"x\">9</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        StreamOptions opts;
        opts.tools = unicode_tools;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), opts);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, expected);
        SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments,
                       expect_str ? std::string(R"({"x":"9"})") : std::string(R"({"x":9})"));
    }

    {
        const std::string raw =
            " to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash.Bash\">\n"
            "<atem:parameter name=\"x\">9</atem:parameter>\n</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        StreamOptions no_parse;
        no_parse.tools = bash_tools;
        no_parse.parse_tool_calls = false;
        const StreamAudit got = run_audited(fmt, fmt.tokenizer().encode(raw, true), no_parse);
        SEPPIA_TEST_CHECK(got.accumulated.tool_calls.empty());
        SEPPIA_TEST_CHECK(got.accumulated.content.find("Bash.Bash") != std::string::npos);

        StreamOptions passthrough;
        passthrough.tools = bash_tools;
        passthrough.raw_passthrough = true;
        const StreamAudit raw_got =
            run_audited(fmt, fmt.tokenizer().encode(raw, true), passthrough);
        SEPPIA_TEST_CHECK(raw_got.accumulated.tool_calls.empty());
        SEPPIA_TEST_CHECK(raw_got.accumulated.content.find("Bash.Bash") != std::string::npos);
    }

    std::unordered_set<std::string> seen;
    for (const models::Family& fam : models::families()) {
        if (fam.chat_dialect == nullptr) continue;
        seen.emplace(fam.name);
        const ChatDialect& d = fam.chat_dialect();
        SEPPIA_TEST_EQ(d.tag_tools.collapse_repeated_invoke_name, fam.name == "muse_glimmer");
    }
    SEPPIA_TEST_CHECK(seen.contains("muse_glimmer"));
    SEPPIA_TEST_CHECK(seen.contains("qwen4"));
    SEPPIA_TEST_CHECK(seen.contains("qwen35"));
    SEPPIA_TEST_CHECK(seen.contains("deepseek"));
    SEPPIA_TEST_CHECK(seen.contains("nemochonk"));
    SEPPIA_TEST_CHECK(seen.contains("inkling2"));

    struct OtherTagDialect {
        const ChatDialect& dialect;
        std::array<std::string_view, 3> specials;
    };
    const std::array<OtherTagDialect, 3> others = {
        OtherTagDialect{models::qwen4::chat_dialect(),
                        {models::qwen4::k_tool_open, models::qwen4::k_tool_close,
                         models::qwen4::k_im_end}},
        OtherTagDialect{models::qwen35::chat_dialect(),
                        {models::qwen35::k_tool_open, models::qwen35::k_tool_close,
                         models::qwen35::k_im_end}},
        OtherTagDialect{models::deepseek::chat_dialect(),
                        {models::deepseek::k_dsml_calls_open, models::deepseek::k_dsml_calls_close,
                         models::deepseek::k_eos_token}},
    };
    for (const OtherTagDialect& o : others) {
        const TagToolSpec& ts = o.dialect.tag_tools;
        for (const std::size_t rep : {std::size_t{2}, std::size_t{3}, std::size_t{10}}) {
            const std::string emitted = repeat_dotted("Bash", rep);
            const std::vector<WireChunk> chunks = {
                {true, std::string(o.specials[0])},
                {false, "\n" + std::string(ts.invoke_open) + emitted +
                            std::string(ts.invoke_name_close) + "\n" + std::string(ts.param_open) +
                            "x" + std::string(ts.param_name_close) + "42" +
                            std::string(ts.param_close) + "\n" + std::string(ts.invoke_close) +
                            "\n"},
                {true, std::string(o.specials[1])},
                {true, std::string(o.specials[2])},
            };
            const EncodedStream enc =
                build_chunked_stream(o.specials, o.dialect, slice_chunks(chunks, 3u, 0u));
            StreamOptions opts;
            opts.tools = bash_tools;
            const StreamAudit got = run_audited(enc.fmt, enc.ids, opts);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, emitted);
            SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, std::string(R"({"x":42})"));
        }
    }
}

void test_deterministic_property_fuzz_10k_mt() {
    constexpr std::size_t k_threads = 4u;
    constexpr std::size_t k_cases_per_thread = 2500u;

    const ChatFormat shared_fmt = test::make_muse_glimmer_chat_format();
    const OJson str_prop = {{"arg", {{"type", "string"}}}};

    constexpr std::array<std::string_view, 12> k_atoms = {
        "a", "b", "Bash", "Read", "fs.read", "ns", "ns.ns", "search", "git", "op", "x.y", "z",
    };

    std::array<std::exception_ptr, k_threads> errors{};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (std::size_t tid = 0; tid < k_threads; ++tid) {
        workers.emplace_back([&, tid] {
            try {
                std::mt19937_64 rng(0x62500001ull + tid * 0x9e3779b97f4a7c15ull);
                for (std::size_t iter = 0; iter < k_cases_per_thread; ++iter) {
                    const std::size_t n_tools = 1u + static_cast<std::size_t>(rng() % 10u);
                    OJson tools = OJson::array();
                    std::vector<std::string> declared_pool;

                    for (std::size_t t = 0; t < n_tools; ++t) {
                        const uint64_t kind = rng() % 12u;
                        const std::string_view atom = k_atoms[rng() % k_atoms.size()];
                        if (kind < 4u) {
                            tools.push_back(make_openai_fn(atom, str_prop));
                            declared_pool.emplace_back(atom);
                        } else if (kind < 6u) {
                            tools.push_back(make_anthropic_fn(atom, str_prop));
                            declared_pool.emplace_back(atom);
                        } else if (kind < 8u) {
                            tools.push_back(make_flat_fn(atom, str_prop));
                            declared_pool.emplace_back(atom);
                        } else if (kind < 10u) {
                            OJson members = OJson::array();
                            const std::size_t n_mem = static_cast<std::size_t>(rng() % 4u);
                            for (std::size_t m = 0; m < n_mem; ++m) {
                                const std::string_view ma = k_atoms[rng() % k_atoms.size()];
                                if ((rng() & 1u) == 0u) {
                                    members.push_back(make_openai_fn(ma, str_prop));
                                } else {
                                    members.push_back(OJson{{"name", ma}});
                                }
                                declared_pool.push_back(std::string(atom) + "." + std::string(ma));
                            }
                            if (kind == 8u && n_mem == 0u) {
                                tools.push_back(OJson{{"type", "namespace"}, {"name", atom}});
                            } else {
                                tools.push_back(
                                    OJson{{"type", "namespace"}, {"name", atom}, {"tools", members}});
                            }
                        } else if (kind == 10u) {
                            tools.push_back(OJson{{"name", atom}});
                            declared_pool.emplace_back(atom);
                        } else {
                            switch (rng() % 7u) {
                                case 0u:
                                    tools.push_back(nullptr);
                                    break;
                                case 1u:
                                    tools.push_back(42);
                                    break;
                                case 2u:
                                    tools.push_back(OJson{{"name", ""}});
                                    break;
                                case 3u:
                                    tools.push_back(OJson{{"function", {{"name", nullptr}}}});
                                    break;
                                case 4u:
                                    tools.push_back(OJson{{"type", "namespace"}, {"tools", OJson::object()}});
                                    break;
                                case 5u:
                                    tools.push_back(OJson{{"type", "namespace"},
                                                          {"name", ""},
                                                          {"tools", OJson::array({OJson{{"name", atom}}})}});
                                    break;
                                default:
                                    tools.push_back(OJson{{"type", "namespace"},
                                                          {"tools", OJson::array({OJson{{"name", atom}}})}});
                                    break;
                            }
                        }
                    }

                    std::string emitted;
                    const uint64_t mode = rng() % 10u;
                    if (mode < 6u && !declared_pool.empty()) {
                        const std::string& base = declared_pool[rng() % declared_pool.size()];
                        const std::size_t k = 1u + static_cast<std::size_t>(rng() % 6u);
                        emitted = repeat_dotted(base, k);
                    } else if (mode == 6u) {
                        const std::string_view a1 = k_atoms[rng() % k_atoms.size()];
                        const std::string_view a2 = k_atoms[rng() % k_atoms.size()];
                        emitted = std::string(a1) + "." + std::string(a2);
                    } else if (mode == 7u) {
                        const std::string_view a1 = k_atoms[rng() % k_atoms.size()];
                        emitted = std::string(a1) + ".." + std::string(a1);
                    } else if (mode == 8u) {
                        const std::string_view a1 = k_atoms[rng() % k_atoms.size()];
                        emitted = (rng() & 1u) ? (std::string(a1) + ".") : ("." + std::string(a1));
                    } else {
                        const std::string_view a1 = k_atoms[rng() % k_atoms.size()];
                        emitted = std::string(a1) + std::string(a1);
                    }

                    const std::string expected = oracle_collapse(tools, emitted);
                    const bool expect_str = oracle_has_string_param(tools, expected, "arg");
                    const std::string expected_args =
                        expect_str ? std::string(R"({"arg":"123"})") : std::string(R"({"arg":123})");

                    const auto run_one = [&](const OJson& tool_list, std::string_view call_name) {
                        const std::string raw =
                            " to=self<|message|>plan<|eom|><|start|>assistant to=tool<|message|>"
                            "<atem:function_calls>\n<atem:invoke name=\"" +
                            std::string(call_name) +
                            "\">\n<atem:parameter name=\"arg\">123</atem:parameter>\n"
                            "</atem:invoke>\n</atem:function_calls><|eot|>";
                        StreamOptions opts;
                        opts.tools = tool_list;
                        return run_audited(shared_fmt, shared_fmt.tokenizer().encode(raw, true), opts);
                    };

                    const StreamAudit got = run_one(tools, emitted);
                    SEPPIA_TEST_EQ(got.accumulated.tool_calls.size(), std::size_t{1});
                    SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].name, expected);
                    SEPPIA_TEST_EQ(got.accumulated.tool_calls[0].arguments, expected_args);

                    const StreamAudit idem = run_one(tools, expected);
                    SEPPIA_TEST_EQ(idem.accumulated.tool_calls.size(), std::size_t{1});
                    SEPPIA_TEST_EQ(idem.accumulated.tool_calls[0].name, expected);
                    SEPPIA_TEST_EQ(idem.accumulated.tool_calls[0].arguments, expected_args);

                    if ((iter & 3u) == 0u && tools.size() > 1u) {
                        OJson shuffled = tools;
                        std::shuffle(shuffled.begin(), shuffled.end(), rng);
                        const StreamAudit perm_got = run_one(shuffled, emitted);
                        SEPPIA_TEST_EQ(perm_got.accumulated.tool_calls.size(), std::size_t{1});
                        SEPPIA_TEST_EQ(perm_got.accumulated.tool_calls[0].name, expected);
                    }

                    if ((iter & 31u) == 0u) {
                        const std::vector<WireChunk> parts =
                            make_mg_invoke_turn("tool", emitted, "arg", "123");
                        const EncodedStream enc = build_chunked_stream(
                            k_mg_specials, models::muse_glimmer::chat_dialect(),
                            slice_chunks(parts, 1u, 0x1000u + tid * 10000u + iter));
                        StreamOptions opts;
                        opts.tools = tools;
                        const StreamAudit chunked_got = run_audited(enc.fmt, enc.ids, opts);
                        SEPPIA_TEST_EQ(chunked_got.accumulated.tool_calls.size(), std::size_t{1});
                        SEPPIA_TEST_EQ(chunked_got.accumulated.tool_calls[0].name, expected);
                        SEPPIA_TEST_EQ(chunked_got.accumulated.tool_calls[0].arguments,
                                       expected_args);
                    }
                }
            } catch (...) {
                errors[tid] = std::current_exception();
            }
        });
    }

    for (std::thread& w : workers) w.join();
    for (const std::exception_ptr& err : errors) {
        if (err != nullptr) std::rethrow_exception(err);
    }
}

}  // namespace

int main() {
    return seppia::test::run("text_repeated_invoke_100x", [] {
        test_algebraic_collapse_oracle_and_permutations();
        test_streaming_delta_purity_and_live_string_streaming();
        test_literal_inner_tags_with_collapsed_names();
        test_bpe_boundary_framing_and_truncation_sweep();
        test_adversarial_scale_unicode_options_and_all_families();
        test_deterministic_property_fuzz_10k_mt();
    });
}
