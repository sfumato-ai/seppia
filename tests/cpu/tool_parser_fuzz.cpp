#include "inkling2_chat_fixture.h"
#include "models/deepseek/prompt.h"
#include "models/nemochonk/prompt.h"
#include "models/qwen35/prompt.h"
#include "models/qwen4/prompt.h"
#include "nemochonk_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
using Json = nlohmann::json;
using OJson = nlohmann::ordered_json;

struct AuditReport {
    int checks = 0;
    int failures = 0;
    std::map<std::string, int> bucket_fails;
    std::vector<std::string> samples;

    void check(const char* bucket, bool cond, const std::string& detail = {}) {
        ++checks;
        if (!cond) {
            ++failures;
            ++bucket_fails[bucket];
            if (samples.size() < 24) {
                samples.push_back(std::string("[A5 RED] ") + bucket +
                                  (detail.empty() ? "" : (": " + detail)));
            }
        }
    }

    void print() const {
        for (const std::string& s : samples) std::fprintf(stderr, "%s\n", s.c_str());
        for (const auto& [k, v] : bucket_fails) {
            std::fprintf(stderr, "[A5 BUCKET RED] %s = %d\n", k.c_str(), v);
        }
        std::fprintf(stderr, "[A5 SUMMARY] checks=%d failures=%d\n", checks, failures);
    }
};

struct TokenPiece {
    bool is_special = false;
    std::string bytes;
};

struct ChunkedEncoding {
    ChatFormat fmt;
    std::vector<int32_t> ids;
};

std::string byte_level_encode(std::string_view raw) {
    static const std::array<std::string, 256> k_table = [] {
        std::array<std::string, 256> t{};
        std::int32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const bool visible =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        }
        return t;
    }();
    std::string out;
    out.reserve(raw.size() * 2);
    for (const char c : raw) out += k_table[static_cast<unsigned char>(c)];
    return out;
}

ChunkedEncoding build_chunked(std::span<const std::string_view> specials,
                              std::string_view chat_template, const ChatDialect& dialect,
                              const std::vector<TokenPiece>& parts) {
    Json vocab = Json::object();
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        vocab[sym] = b;
        piece_to_id[sym] = b;
    }

    Json added = Json::array();
    std::unordered_map<std::string, int32_t> special_to_id;
    int32_t next_id = 256;
    for (const std::string_view tok : specials) {
        special_to_id[std::string(tok)] = next_id;
        added.push_back(Json{{"id", next_id++},
                             {"content", std::string(tok)},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
    }

    std::vector<int32_t> ids;
    ids.reserve(parts.size());
    for (const TokenPiece& part : parts) {
        if (part.is_special) {
            const auto it = special_to_id.find(part.bytes);
            SEPPIA_TEST_CHECK(it != special_to_id.end());
            ids.push_back(it->second);
            continue;
        }
        const std::string sym = byte_level_encode(part.bytes);
        auto it = piece_to_id.find(sym);
        if (it == piece_to_id.end()) {
            const int32_t id = next_id++;
            vocab[sym] = id;
            piece_to_id.emplace(sym, id);
            ids.push_back(id);
        } else {
            ids.push_back(it->second);
        }
    }

    Json doc = {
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
        {"added_tokens", std::move(added)},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", std::move(vocab)},
          {"merges", Json::array()}}},
    };
    Tokenizer tok = Tokenizer::from_json(doc.dump());
    return {ChatFormat::from_parts(std::move(tok), std::string(chat_template), dialect),
            std::move(ids)};
}

std::vector<TokenPiece> split_text_parts(std::string_view text, int mode, std::mt19937_64& rng) {
    std::vector<TokenPiece> out;
    if (text.empty()) return out;
    if (mode == 0) {
        out.push_back({false, std::string(text)});
        return out;
    }
    const std::size_t fixed_step =
        mode == 1 ? 1u : (mode == 2 ? 2u : (mode == 3 ? 3u : (mode == 4 ? 7u : 0u)));
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t step = fixed_step;
        if (step == 0) step = 1u + static_cast<std::size_t>(rng() % 9u);
        const std::size_t take = std::min(step, text.size() - pos);
        out.push_back({false, std::string(text.substr(pos, take))});
        pos += take;
    }
    return out;
}

std::vector<TokenPiece> make_qwen_parts(std::string_view think, std::string_view before_tool,
                                        const std::vector<std::string>& tool_bodies,
                                        std::string_view after_tool, bool include_end, int mode,
                                        std::mt19937_64& rng) {
    std::vector<TokenPiece> parts;
    auto push_text = [&](std::string_view s) {
        auto chunks = split_text_parts(s, mode, rng);
        parts.insert(parts.end(), chunks.begin(), chunks.end());
    };
    if (!think.empty()) {
        parts.push_back({true, std::string(models::qwen4::k_think_open)});
        push_text(think);
        parts.push_back({true, std::string(models::qwen4::k_think_close)});
    }
    push_text(before_tool);
    for (const std::string& body : tool_bodies) {
        parts.push_back({true, std::string(models::qwen4::k_tool_open)});
        push_text(body);
        parts.push_back({true, std::string(models::qwen4::k_tool_close)});
    }
    push_text(after_tool);
    if (include_end) parts.push_back({true, std::string(models::qwen4::k_im_end)});
    return parts;
}

struct StreamReplay {
    Completion comp;
    std::string streamed_reasoning;
    std::string streamed_content;
    std::vector<ToolCall> streamed_tools;
    std::size_t max_pending_utf8 = 0;
    std::size_t max_held_stop = 0;
    std::size_t max_pending_tag = 0;
};

StreamReplay run_stream_replay(const ChatFormat& fmt, std::span<const int32_t> ids,
                               StreamOptions opts) {
    int seq = 0;
    opts.id_factory = [&seq] { return "call_" + std::to_string(++seq); };
    StreamParser sp = fmt.parser({}, opts);
    StreamReplay rep;
    auto absorb = [&](const std::vector<Delta>& ds) {
        for (const Delta& d : ds) {
            rep.streamed_reasoning += d.reasoning_content;
            rep.streamed_content += d.content;
            if (d.tool_call.has_value()) {
                const ToolCallDelta& tc = *d.tool_call;
                while (static_cast<int>(rep.streamed_tools.size()) <= tc.index) {
                    rep.streamed_tools.emplace_back();
                }
                ToolCall& dst = rep.streamed_tools[static_cast<std::size_t>(tc.index)];
                if (tc.id.has_value()) dst.id = *tc.id;
                if (tc.name.has_value()) dst.name = *tc.name;
                dst.arguments += tc.arguments;
            }
        }
    };
    for (int32_t id : ids) {
        absorb(sp.feed(id));
        rep.max_pending_utf8 = std::max(rep.max_pending_utf8, sp.pending_utf8_bytes());
        rep.max_held_stop = std::max(rep.max_held_stop, sp.held_stop_bytes());
        rep.max_pending_tag = std::max(rep.max_pending_tag, sp.pending_tag_bytes());
        if (sp.finished()) break;
    }
    absorb(sp.finish());
    rep.comp = sp.result();
    return rep;
}

void assert_stream_equals_completion(AuditReport& rep, const char* bucket,
                                     const StreamReplay& sr) {
    rep.check(bucket, sr.streamed_reasoning == sr.comp.reasoning_content,
              "reasoning stream != completion");
    rep.check(bucket, sr.streamed_content == sr.comp.content, "content stream != completion");
    rep.check(bucket, sr.streamed_tools == sr.comp.tool_calls, "tools stream != completion");
}

void test_qwen4_466_and_xml_combinatorial(AuditReport& rep) {
    std::mt19937_64 rng(0x466A5F001ULL);
    const OJson tools = OJson::array({
        {{"type", "function"},
         {"function",
          {{"name", "write_file"},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"path", {{"type", "string"}}},
               {"content", {{"type", "string"}}},
               {"line", {{"type", "integer"}}},
               {"flag", {{"type", "boolean"}}},
               {"items", {{"type", "array"}}}}}}}}}},
    });

    struct InnerCase {
        const char* tag;
        std::string content;
    };
    const std::vector<InnerCase> k_466_cases = {
        {"literal_close_param", "before </parameter> after"},
        {"nested_param_pair", "doc <parameter=inner>val</parameter> tail"},
        {"literal_close_function", "code </function> more"},
        {"literal_close_tool_call", "xml </tool_call> still inside"},
        {"full_nested_xml", "<tool_call><function=x><parameter=a>1</parameter></function></tool_call>"},
        {"markdown_fence_xml", "```xml\n<parameter=k>v</parameter>\n</function>\n```"},
        {"attr_and_close", "<parameter name=\"x\">hello</parameter> world"},
        {"think_tags_inside", "keep <think>inner</think> verbatim </parameter> end"},
        {"double_close_param", "a </parameter> b </parameter> c"},
        {"utf8_and_close_param", "日本語 </parameter> café 🚀"},
        {"json_escapes_and_close", "{\"k\":\"v\\n</parameter>\\t\\\"q\\\"\"}"},
        {"newline_before_close", "line1\n</parameter>\nline2\n"},
    };

    const std::array<const ChatDialect*, 2> xml_dialects = {
        &models::qwen4::chat_dialect(),
        &models::qwen35::chat_dialect(),
    };

    for (const ChatDialect* dial : xml_dialects) {
        for (const InnerCase& ic : k_466_cases) {
            const std::string body =
                "\n<function=write_file>\n<parameter=path>\nsrc/doc.md\n</parameter>\n"
                "<parameter=content>\n" +
                ic.content + "\n</parameter>\n</function>\n";
            for (int mode = 0; mode <= 5; ++mode) {
                const auto parts = make_qwen_parts("checking file", "", {body}, "", true, mode, rng);
                const ChunkedEncoding enc = build_chunked(
                    test::k_qwen4_specials, dial->fallback_template, *dial, parts);
                StreamOptions opts{};
                opts.tools = tools;
                const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
                assert_stream_equals_completion(rep, "qwen_xml_stream_parity", sr);
                bool ok = (sr.comp.tool_calls.size() == 1 &&
                           sr.comp.tool_calls[0].name == "write_file");
                std::string got_content;
                if (ok) {
                    const Json args = Json::parse(sr.comp.tool_calls[0].arguments, nullptr, false);
                    ok = args.is_object() && args.value("path", "") == "src/doc.md" &&
                         args.contains("content") && args["content"].is_string();
                    if (ok) {
                        got_content = args["content"].get<std::string>();
                        ok = (got_content == ic.content);
                    }
                }
                rep.check("qwen_466_inner_close_tag", ok,
                          std::string(dial->name) + "/" + ic.tag + "/mode=" + std::to_string(mode) +
                              " got=" + got_content);
            }
        }
    }

    const std::array<std::string, 6> coerced_bodies = {
        "\n<function=write_file>\n<parameter=path>a.txt</parameter>\n<parameter=line>42</parameter>\n"
        "<parameter=flag>true</parameter>\n<parameter=items>[1, 2, 3]</parameter>\n</function>\n",
        "\n<function=write_file>\n<parameter=path>b.txt</parameter>\n<parameter=line>-7</parameter>\n"
        "<parameter=flag>false</parameter>\n<parameter=items>[\"x\",\"y\"]</parameter>\n</function>\n",
        "\n<function=write_file>\n<parameter=path>c.txt</parameter>\n<parameter=content>null</parameter>\n"
        "</function>\n",
        "\n<function=write_file>\n<parameter=path>d.txt</parameter>\n<parameter=content>{\"a\":1}</parameter>\n"
        "</function>\n",
        "\n<function=write_file>\n<parameter=path>e.txt</parameter>\n<parameter=content>True</parameter>\n"
        "</function>\n",
        "\n<function=write_file>\n<parameter=path>f.txt</parameter>\n<parameter=content>\"quoted\"</parameter>\n"
        "</function>\n",
    };

    for (std::size_t ci = 0; ci < coerced_bodies.size(); ++ci) {
        const auto whole_parts =
            make_qwen_parts("plan", "", {coerced_bodies[ci]}, "", true, 0, rng);
        const ChunkedEncoding whole_enc = build_chunked(
            test::k_qwen4_specials, models::qwen4::chat_dialect().fallback_template,
            models::qwen4::chat_dialect(), whole_parts);
        StreamOptions opts{};
        opts.tools = tools;
        const StreamReplay ref = run_stream_replay(whole_enc.fmt, whole_enc.ids, opts);
        rep.check("qwen_coercion_valid_json",
                  ref.comp.tool_calls.size() == 1 &&
                      Json::parse(ref.comp.tool_calls[0].arguments, nullptr, false).is_object());
        for (int mode = 1; mode <= 5; ++mode) {
            const auto parts =
                make_qwen_parts("plan", "", {coerced_bodies[ci]}, "", true, mode, rng);
            const ChunkedEncoding enc = build_chunked(
                test::k_qwen4_specials, models::qwen4::chat_dialect().fallback_template,
                models::qwen4::chat_dialect(), parts);
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
            assert_stream_equals_completion(rep, "qwen_coercion_stream_parity", sr);
            rep.check("qwen_coercion_split_invariance",
                      sr.comp.tool_calls == ref.comp.tool_calls &&
                          sr.comp.reasoning_content == ref.comp.reasoning_content);
        }
    }

    for (bool parallel : {true, false}) {
        const std::vector<std::string> multi = {
            "\n<function=write_file>\n<parameter=path>p1.txt</parameter>\n</function>\n",
            "\n<function=write_file>\n<parameter=path>p2.txt</parameter>\n</function>\n",
            "\n<function=write_file>\n<parameter=path>p3.txt</parameter>\n</function>\n",
        };
        for (int mode = 0; mode <= 5; ++mode) {
            const auto parts = make_qwen_parts("t", "", multi, "", true, mode, rng);
            const ChunkedEncoding enc = build_chunked(
                test::k_qwen4_specials, models::qwen4::chat_dialect().fallback_template,
                models::qwen4::chat_dialect(), parts);
            StreamOptions opts{};
            opts.tools = tools;
            opts.parallel_tool_calls = parallel;
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
            assert_stream_equals_completion(rep, "qwen_parallel_stream_parity", sr);
            const std::size_t want_n = parallel ? 3u : 1u;
            rep.check("qwen_parallel_tool_calls_flag", sr.comp.tool_calls.size() == want_n,
                      "parallel=" + std::to_string(parallel) +
                          " got=" + std::to_string(sr.comp.tool_calls.size()));
        }
    }

    const std::vector<std::string> truncated_bodies = {
        "\n<function=write_file>\n<parameter=path>trunc.txt",
        "\n<function=write_file>\n<parameter=path>trunc.txt</parameter>\n<parameter=content>partial",
        "\n<function=write_file>",
        "\n<function=",
        "",
    };
    for (const std::string& tb : truncated_bodies) {
        for (int mode = 0; mode <= 5; ++mode) {
            std::vector<TokenPiece> parts;
            parts.push_back({true, std::string(models::qwen4::k_tool_open)});
            auto chunks = split_text_parts(tb, mode, rng);
            parts.insert(parts.end(), chunks.begin(), chunks.end());
            const ChunkedEncoding enc = build_chunked(
                test::k_qwen4_specials, models::qwen4::chat_dialect().fallback_template,
                models::qwen4::chat_dialect(), parts);
            StreamOptions opts{};
            opts.tools = tools;
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
            assert_stream_equals_completion(rep, "qwen_truncated_eof_parity", sr);
        }
    }
}

void test_inkling2_and_nemochonk_and_deepseek_combinatorial(AuditReport& rep) {
    std::mt19937_64 rng(0xD1A1EC7002ULL);

    {
        const std::vector<std::string> ink_jsons = {
            R"({"name":"read_file","arguments":{"path":"src/main.cpp"}})",
            R"({"name":"write_file","arguments":{"content":"line1\n</parameter>\t\"q\"\\end"}})",
            R"({"name":"calc","arguments":{"nested":{"arr":[1,true,false,null,"🚀"]}}})",
        };
        const ChatDialect& dial = models::inkling2::chat_dialect();
        for (const std::string& payload : ink_jsons) {
            std::vector<TokenPiece> ref_parts = {
                {true, std::string(models::inkling2::k_content_thinking)},
                {false, "reasoning step"},
                {true, std::string(models::inkling2::k_content_invoke_tool_json)},
                {false, payload},
                {true, std::string(models::inkling2::k_end_message)},
            };
            const ChunkedEncoding ref_enc =
                build_chunked(test::k_inkling2_specials, "", dial, ref_parts);
            const StreamReplay ref = run_stream_replay(ref_enc.fmt, ref_enc.ids, {});
            rep.check("inkling2_tool_parsed", !ref.comp.tool_calls.empty(), payload);
            for (int mode = 1; mode <= 5; ++mode) {
                std::vector<TokenPiece> parts;
                parts.push_back({true, std::string(models::inkling2::k_content_thinking)});
                auto tchunks = split_text_parts("reasoning step", mode, rng);
                parts.insert(parts.end(), tchunks.begin(), tchunks.end());
                parts.push_back({true, std::string(models::inkling2::k_content_invoke_tool_json)});
                auto pchunks = split_text_parts(payload, mode, rng);
                parts.insert(parts.end(), pchunks.begin(), pchunks.end());
                parts.push_back({true, std::string(models::inkling2::k_end_message)});
                const ChunkedEncoding enc =
                    build_chunked(test::k_inkling2_specials, "", dial, parts);
                const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, {});
                assert_stream_equals_completion(rep, "inkling2_stream_parity", sr);
                rep.check("inkling2_split_invariance",
                          sr.comp.tool_calls == ref.comp.tool_calls &&
                              sr.comp.reasoning_content == ref.comp.reasoning_content);
            }
        }
        {
            const std::string call_a = R"({"name":"a","arguments":{"x":1}})";
            const std::string call_b = R"({"name":"b","arguments":{"y":"two"}})";
            const std::vector<TokenPiece> ref_parts = {
                {true, std::string(models::inkling2::k_content_invoke_tool_json)},
                {false, call_a},
                {true, std::string(models::inkling2::k_content_invoke_tool_json)},
                {false, call_b},
                {true, std::string(models::inkling2::k_end_message)},
            };
            const ChunkedEncoding ref_enc =
                build_chunked(test::k_inkling2_specials, "", dial, ref_parts);
            const StreamReplay ref = run_stream_replay(ref_enc.fmt, ref_enc.ids, {});
            rep.check("inkling2_multi_channel_tool_parsed", ref.comp.tool_calls.size() == 2u);
            for (int mode = 1; mode <= 5; ++mode) {
                std::vector<TokenPiece> parts;
                parts.push_back({true, std::string(models::inkling2::k_content_invoke_tool_json)});
                auto pa = split_text_parts(call_a, mode, rng);
                parts.insert(parts.end(), pa.begin(), pa.end());
                parts.push_back({true, std::string(models::inkling2::k_content_invoke_tool_json)});
                auto pb = split_text_parts(call_b, mode, rng);
                parts.insert(parts.end(), pb.begin(), pb.end());
                parts.push_back({true, std::string(models::inkling2::k_end_message)});
                const ChunkedEncoding enc =
                    build_chunked(test::k_inkling2_specials, "", dial, parts);
                const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, {});
                assert_stream_equals_completion(rep, "inkling2_stream_parity", sr);
                rep.check("inkling2_split_invariance", sr.comp.tool_calls == ref.comp.tool_calls);
            }
        }
    }

    {
        const ChatDialect& dial = models::nemochonk::chat_dialect();
        const std::vector<std::pair<std::string, std::string>> nemo_calls = {
            {"get_weather", R"({"city":"Milan","unit":"celsius"})"},
            {"write_file", R"({"path":"a.xml","content":"<parameter=x>1</parameter>\n</tool_call>"})"},
            {"search", R"({"q":"日本語 café \\ \"escaped\""})"},
        };
        for (const auto& [name, args] : nemo_calls) {
            std::vector<TokenPiece> ref_parts = {
                {true, "[THINK]"},
                {false, "ponder"},
                {true, "[/THINK]"},
                {true, "[TOOL_CALLS]"},
                {false, name},
                {true, "[ARGS]"},
                {false, args},
                {true, "</s>"},
            };
            const ChunkedEncoding ref_enc = build_chunked(
                test::k_nemochonk_specials, dial.fallback_template, dial, ref_parts);
            const StreamReplay ref = run_stream_replay(ref_enc.fmt, ref_enc.ids, {});
            rep.check("nemochonk_tool_parsed",
                      ref.comp.tool_calls.size() == 1 && ref.comp.tool_calls[0].name == name,
                      name);
            for (int mode = 1; mode <= 5; ++mode) {
                std::vector<TokenPiece> parts;
                parts.push_back({true, "[THINK]"});
                auto tc = split_text_parts("ponder", mode, rng);
                parts.insert(parts.end(), tc.begin(), tc.end());
                parts.push_back({true, "[/THINK]"});
                parts.push_back({true, "[TOOL_CALLS]"});
                auto nc = split_text_parts(name, mode, rng);
                parts.insert(parts.end(), nc.begin(), nc.end());
                parts.push_back({true, "[ARGS]"});
                auto ac = split_text_parts(args, mode, rng);
                parts.insert(parts.end(), ac.begin(), ac.end());
                parts.push_back({true, "</s>"});
                const ChunkedEncoding enc = build_chunked(
                    test::k_nemochonk_specials, dial.fallback_template, dial, parts);
                const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, {});
                assert_stream_equals_completion(rep, "nemochonk_stream_parity", sr);
                rep.check("nemochonk_split_invariance",
                          sr.comp.tool_calls == ref.comp.tool_calls &&
                              sr.comp.reasoning_content == ref.comp.reasoning_content);
            }
        }
    }

    {
        const ChatDialect& dial = models::deepseek::chat_dialect();
        const std::array<std::string_view, 8> ds_specials = {
            "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
            "<｜Assistant｜>",         "<think>",               "</think>",
            "<｜tool▁calls▁begin｜>",  "<｜tool▁calls▁end｜>",
        };
        const std::string ds_body = "plain answer with unicode 日本語 and symbols <>&";
        for (int mode = 0; mode <= 5; ++mode) {
            std::vector<TokenPiece> parts;
            parts.push_back({true, "<think>"});
            auto tc = split_text_parts("deep thought", mode, rng);
            parts.insert(parts.end(), tc.begin(), tc.end());
            parts.push_back({true, "</think>"});
            auto ac = split_text_parts(ds_body, mode, rng);
            parts.insert(parts.end(), ac.begin(), ac.end());
            parts.push_back({true, "<｜end▁of▁sentence｜>"});
            const ChunkedEncoding enc = build_chunked(ds_specials, "", dial, parts);
            StreamOptions opts{};
            opts.parse_think_tags = true;
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
            assert_stream_equals_completion(rep, "deepseek_stream_parity", sr);
            rep.check("deepseek_content_exact",
                      sr.comp.content == ds_body && sr.comp.reasoning_content == "deep thought");
        }
    }
}

void test_utf8_stop_matcher_and_1500_random_fuzz(AuditReport& rep) {
    std::mt19937_64 rng(0xF0221500ULL);
    const ChatDialect& dial = models::qwen4::chat_dialect();

    const std::vector<std::string> utf8_payloads = {
        "hello world",
        "café naïve 日本語 🚀👨‍👩‍👧‍👦 مرحبا",
        std::string("\xC0\xAF" "overlong", 10),
        std::string("\xED\xA0\x80" "surrogate", 12),
        std::string("\xF4\x90\x80\x80" "outofrange", 14),
        std::string("\xFF\xFE\x80\xBF", 4),
        std::string("pre\xE2\x82" "mid\xF0\x9F\x9A\x80post", 17),
    };
    for (const std::string& p : utf8_payloads) {
        const auto whole_parts = make_qwen_parts("", p, {}, "", true, 0, rng);
        const ChunkedEncoding whole_enc =
            build_chunked(test::k_qwen4_specials, dial.fallback_template, dial, whole_parts);
        const StreamReplay ref = run_stream_replay(whole_enc.fmt, whole_enc.ids, {});
        for (int mode = 1; mode <= 5; ++mode) {
            const auto parts = make_qwen_parts("", p, {}, "", true, mode, rng);
            const ChunkedEncoding enc =
                build_chunked(test::k_qwen4_specials, dial.fallback_template, dial, parts);
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, {});
            assert_stream_equals_completion(rep, "utf8_stream_parity", sr);
            rep.check("utf8_split_invariance", sr.comp.content == ref.comp.content);
            rep.check("utf8_pending_bounded", sr.max_pending_utf8 <= 73u,
                      "max_pending=" + std::to_string(sr.max_pending_utf8));
        }
    }

    const std::vector<std::string> stop_seqs = {"STOP_HERE", "\nObservation:", "```end"};
    for (const std::string& stop : stop_seqs) {
        const std::string text = "alpha beta " + stop + " TRAILING_SECRET";
        for (int mode = 0; mode <= 5; ++mode) {
            const auto parts = make_qwen_parts("", text, {}, "", true, mode, rng);
            const ChunkedEncoding enc =
                build_chunked(test::k_qwen4_specials, dial.fallback_template, dial, parts);
            StreamOptions opts{};
            opts.stop = {stop};
            const StreamReplay sr = run_stream_replay(enc.fmt, enc.ids, opts);
            assert_stream_equals_completion(rep, "stop_stream_parity", sr);
            rep.check("stop_no_trailing_leak",
                      sr.comp.content == "alpha beta" &&
                          sr.comp.stop_sequence == std::optional<std::string>(stop),
                      "got=" + sr.comp.content);
            rep.check("stop_hold_bounded", sr.max_held_stop <= stop.size());
        }
    }

    constexpr std::array<std::string_view, 8> k_atoms = {
        "hello ", "world\n", "<think>", "</think>", "<parameter=x>", "</parameter>",
        "日本語", "🚀",
    };
    struct FuzzTrial {
        std::array<std::vector<TokenPiece>, 6> parts_by_mode;
    };
    std::vector<FuzzTrial> trials;
    trials.reserve(300);
    Json fuzz_vocab = Json::object();
    std::unordered_map<std::string, int32_t> fuzz_sym_to_id;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        fuzz_vocab[sym] = b;
        fuzz_sym_to_id[sym] = b;
    }
    Json fuzz_added = Json::array();
    std::unordered_map<std::string, int32_t> fuzz_special_to_id;
    int32_t fuzz_next_id = 256;
    for (const std::string_view tok : test::k_qwen4_specials) {
        fuzz_special_to_id[std::string(tok)] = fuzz_next_id;
        fuzz_added.push_back(Json{{"id", fuzz_next_id++},
                                  {"content", std::string(tok)},
                                  {"single_word", false},
                                  {"lstrip", false},
                                  {"rstrip", false},
                                  {"normalized", false},
                                  {"special", true}});
    }

    for (int trial = 0; trial < 300; ++trial) {
        std::string think_s;
        std::string body_s;
        const int n_atoms = 1 + static_cast<int>(rng() % 8u);
        for (int i = 0; i < n_atoms; ++i) {
            body_s += k_atoms[rng() % k_atoms.size()];
        }
        if ((trial % 3) == 0) think_s = "step " + std::to_string(trial);
        std::vector<std::string> tools;
        if ((trial % 2) == 0) {
            tools.push_back("\n<function=f" + std::to_string(trial % 4) +
                            ">\n<parameter=k>v" + std::to_string(trial) +
                            "</parameter>\n</function>\n");
        }
        FuzzTrial ft{};
        for (int mode = 0; mode <= 5; ++mode) {
            ft.parts_by_mode[static_cast<std::size_t>(mode)] =
                make_qwen_parts(think_s, body_s, tools, "", true, mode, rng);
            for (const TokenPiece& part : ft.parts_by_mode[static_cast<std::size_t>(mode)]) {
                if (part.is_special) continue;
                const std::string sym = byte_level_encode(part.bytes);
                if (fuzz_sym_to_id.find(sym) == fuzz_sym_to_id.end()) {
                    const int32_t id = fuzz_next_id++;
                    fuzz_vocab[sym] = id;
                    fuzz_sym_to_id.emplace(sym, id);
                }
            }
        }
        trials.push_back(std::move(ft));
    }

    Json fuzz_doc = {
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
        {"added_tokens", std::move(fuzz_added)},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", std::move(fuzz_vocab)},
          {"merges", Json::array()}}},
    };
    const ChatFormat shared_fuzz_fmt = ChatFormat::from_parts(
        Tokenizer::from_json(fuzz_doc.dump()), std::string(dial.fallback_template), dial);

    auto encode_from_shared = [&](const std::vector<TokenPiece>& parts) {
        std::vector<int32_t> ids;
        ids.reserve(parts.size());
        for (const TokenPiece& part : parts) {
            if (part.is_special) {
                ids.push_back(fuzz_special_to_id.at(part.bytes));
            } else {
                ids.push_back(fuzz_sym_to_id.at(byte_level_encode(part.bytes)));
            }
        }
        return ids;
    };

    for (const FuzzTrial& ft : trials) {
        const auto whole_ids = encode_from_shared(ft.parts_by_mode[0]);
        const StreamReplay ref = run_stream_replay(shared_fuzz_fmt, whole_ids, {});
        for (int mode = 1; mode <= 5; ++mode) {
            const auto ids = encode_from_shared(ft.parts_by_mode[static_cast<std::size_t>(mode)]);
            const StreamReplay sr = run_stream_replay(shared_fuzz_fmt, ids, {});
            assert_stream_equals_completion(rep, "fuzz_stream_parity", sr);
            rep.check("fuzz_split_invariance",
                      sr.comp.content == ref.comp.content &&
                          sr.comp.reasoning_content == ref.comp.reasoning_content &&
                          sr.comp.tool_calls == ref.comp.tool_calls);
        }
    }
}

void test_100kb_unclosed_tag_linear_time_dos(AuditReport& rep) {
    const ChatFormat fmt = test::make_qwen4_chat_format();
    const std::string payload(100u * 1024u, 'x');
    const std::string full =
        "<tool_call>\n<function=write_file>\n<parameter=content>\n" + payload;
    const std::vector<int32_t> ids = fmt.tokenizer().encode(full, true);

    const auto t0 = std::chrono::steady_clock::now();
    const StreamReplay sr = run_stream_replay(fmt, ids, {});
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    assert_stream_equals_completion(rep, "dos_100kb_parity", sr);
    rep.check("dos_100kb_linear_time", elapsed_ms < 2000,
              "elapsed_ms=" + std::to_string(elapsed_ms));
}

}  // namespace

int main() {
    return seppia::test::run("tool_parser_fuzz", [] {
        AuditReport rep;
        test_qwen4_466_and_xml_combinatorial(rep);
        test_inkling2_and_nemochonk_and_deepseek_combinatorial(rep);
        test_utf8_stop_matcher_and_1500_random_fuzz(rep);
        test_100kb_unclosed_tag_linear_time_dos(rep);
        rep.print();
        SEPPIA_TEST_EQ(rep.failures, 0);
    });
}
