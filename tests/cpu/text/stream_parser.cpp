#include "serve/openai.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
using OJson = nlohmann::ordered_json;
using Json = nlohmann::json;

struct TokenPiece {
    bool is_special = false;
    std::string bytes;
};

struct EncodedStream {
    ChatFormat fmt;
    std::vector<int32_t> ids;
};

enum class SplitMode : uint8_t {
    whole = 0,
    fixed_1,
    fixed_2,
    fixed_3,
    fixed_5,
    fixed_7,
    fixed_13,
    seeded_random,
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
    for (const char ch : raw) out += k_table[static_cast<unsigned char>(ch)];
    return out;
}

EncodedStream encode_pieces(std::span<const std::string_view> specials,
                            std::string_view chat_template, const ChatDialect& dialect,
                            const std::vector<TokenPiece>& pieces) {
    Json vocab = Json::object();
    std::unordered_map<std::string, int32_t> sym_to_id;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        vocab[sym] = b;
        sym_to_id[sym] = b;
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
    ids.reserve(pieces.size());
    for (const TokenPiece& piece : pieces) {
        if (piece.is_special) {
            const auto it = special_to_id.find(piece.bytes);
            SEPPIA_TEST_CHECK(it != special_to_id.end());
            ids.push_back(it->second);
            continue;
        }
        if (piece.bytes.empty()) continue;
        const std::string sym = byte_level_encode(piece.bytes);
        auto [it, inserted] = sym_to_id.emplace(sym, next_id);
        if (inserted) {
            vocab[sym] = next_id;
            ++next_id;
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
        ChatFormat::from_parts(Tokenizer::from_json(root.dump()), std::string(chat_template),
                               dialect),
        std::move(ids),
    };
}

std::vector<TokenPiece> split_pieces(const std::vector<TokenPiece>& base, SplitMode mode,
                                     uint32_t seed = 0x5EED1234u) {
    if (mode == SplitMode::whole) return base;
    std::mt19937 rng(seed);
    std::vector<TokenPiece> out;
    for (const TokenPiece& piece : base) {
        if (piece.is_special) {
            out.push_back(piece);
            continue;
        }
        std::size_t off = 0;
        while (off < piece.bytes.size()) {
            std::size_t step = 1;
            if (mode == SplitMode::fixed_1) step = 1;
            else if (mode == SplitMode::fixed_2) step = 2;
            else if (mode == SplitMode::fixed_3) step = 3;
            else if (mode == SplitMode::fixed_5) step = 5;
            else if (mode == SplitMode::fixed_7) step = 7;
            else if (mode == SplitMode::fixed_13) step = 13;
            else step = 1u + static_cast<std::size_t>(rng() % 7u);
            const std::size_t take = std::min(step, piece.bytes.size() - off);
            out.push_back(TokenPiece{false, piece.bytes.substr(off, take)});
            off += take;
        }
    }
    return out;
}

Completion run_and_verify_accumulate_parity(const ChatFormat& fmt, std::span<const int32_t> ids,
                                            std::span<const int32_t> prefill_ids = {},
                                            StreamOptions base_opts = {},
                                            bool require_valid_utf8 = true) {
    int acc_seq = 0;
    StreamOptions acc_opts = base_opts;
    acc_opts.accumulate = true;
    acc_opts.next_call_id = [&acc_seq] { return "call_" + std::to_string(acc_seq++); };
    StreamParser p_acc = fmt.parser(prefill_ids, std::move(acc_opts));
    std::vector<Delta> acc_deltas;
    for (const int32_t id : ids) {
        if (p_acc.finished()) break;
        p_acc.feed(id, acc_deltas);
    }
    p_acc.finish(acc_deltas);

    int str_seq = 0;
    StreamOptions str_opts = std::move(base_opts);
    str_opts.accumulate = false;
    str_opts.next_call_id = [&str_seq] { return "call_" + std::to_string(str_seq++); };
    StreamParser p_str = fmt.parser(prefill_ids, std::move(str_opts));
    std::vector<Delta> str_deltas;
    for (const int32_t id : ids) {
        if (p_str.finished()) break;
        p_str.feed(id, str_deltas);
    }
    p_str.finish(str_deltas);

    if (require_valid_utf8) {
        for (const Delta& d : str_deltas) {
            SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.reasoning_content));
            SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.content));
            if (d.tool_call.has_value()) {
                SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.tool_call->arguments));
            }
        }
    }

    Completion reconstructed;
    for (const Delta& d : merge_deltas(str_deltas)) {
        reconstructed.reasoning_content += d.reasoning_content;
        reconstructed.content += d.content;
        if (d.tool_call.has_value()) {
            const ToolCallDelta& tc = *d.tool_call;
            if (tc.id.has_value()) {
                SEPPIA_TEST_EQ(tc.index, static_cast<int>(reconstructed.tool_calls.size()));
                reconstructed.tool_calls.push_back(
                    ToolCall{*tc.id, tc.name.value_or(""), tc.arguments});
            } else {
                SEPPIA_TEST_CHECK(tc.index >= 0 &&
                                  static_cast<std::size_t>(tc.index) <
                                      reconstructed.tool_calls.size());
                reconstructed.tool_calls[static_cast<std::size_t>(tc.index)].arguments +=
                    tc.arguments;
            }
        }
    }
    reconstructed.finish_reason = p_str.finish_reason();
    reconstructed.stop_sequence = p_str.stop_sequence();
    reconstructed.reasoning_tokens = p_str.reasoning_tokens();

    const Completion acc = p_acc.result();
    SEPPIA_TEST_EQ(acc.reasoning_content, reconstructed.reasoning_content);
    SEPPIA_TEST_EQ(acc.content, reconstructed.content);
    SEPPIA_TEST_CHECK(acc.tool_calls == reconstructed.tool_calls);
    SEPPIA_TEST_CHECK(acc.finish_reason == reconstructed.finish_reason);
    SEPPIA_TEST_CHECK(acc.stop_sequence == reconstructed.stop_sequence);
    SEPPIA_TEST_EQ(acc.reasoning_tokens, reconstructed.reasoning_tokens);
    SEPPIA_TEST_EQ(p_acc.pending_utf8_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(p_acc.held_stop_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(p_acc.pending_tag_bytes(), std::size_t{0});
    return acc;
}

Completion assert_chunk_invariance_oracle(std::span<const std::string_view> specials,
                                          const ChatDialect& dialect,
                                          const std::vector<TokenPiece>& base_pieces,
                                          const StreamOptions& opts = {},
                                          uint32_t seed = 0x5EED1234u,
                                          bool require_valid_utf8 = true) {
    constexpr std::string_view k_tmpl = "{{ messages[0].content }}";
    const EncodedStream whole_enc = encode_pieces(specials, k_tmpl, dialect, base_pieces);
    const Completion oracle =
        run_and_verify_accumulate_parity(whole_enc.fmt, whole_enc.ids, {}, opts, require_valid_utf8);

    for (const SplitMode mode : {SplitMode::fixed_1, SplitMode::fixed_2, SplitMode::fixed_3,
                                 SplitMode::fixed_5, SplitMode::fixed_7, SplitMode::fixed_13,
                                 SplitMode::seeded_random}) {
        const auto split = split_pieces(base_pieces, mode, seed);
        const EncodedStream enc = encode_pieces(specials, k_tmpl, dialect, split);
        const Completion got =
            run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, opts, require_valid_utf8);
        SEPPIA_TEST_EQ(got.reasoning_content, oracle.reasoning_content);
        SEPPIA_TEST_EQ(got.content, oracle.content);
        SEPPIA_TEST_CHECK(got.tool_calls == oracle.tool_calls);
        SEPPIA_TEST_CHECK(got.finish_reason == oracle.finish_reason);
        SEPPIA_TEST_CHECK(got.stop_sequence == oracle.stop_sequence);
    }
    return oracle;
}

TagToolSpec make_atem_spec() {
    return TagToolSpec{
        .invoke_open = "<atem:invoke name=\"",
        .invoke_name_close = "\">",
        .invoke_close = "</atem:invoke>",
        .param_open = "<atem:parameter name=\"",
        .param_name_close = "\">",
        .param_close = "</atem:parameter>",
        .param_string_true_attr = "\" string=\"true",
        .param_string_false_attr = "\" string=\"false",
    };
}

TagToolSpec make_fn_spec() {
    return TagToolSpec{
        .invoke_open = "<function=",
        .invoke_name_close = ">",
        .invoke_close = "</function>",
        .param_open = "<parameter=",
        .param_name_close = ">",
        .param_close = "</parameter>",
        .param_string_true_attr = {},
        .param_string_false_attr = {},
    };
}

ChatDialect make_header_dialect(ToolFraming tf) {
    ChatDialect d{};
    d.name = "hdr_test";
    d.framing = ChatFraming::structured_header;
    d.probe_token = "<|msg|>";
    d.turn_open = "<|msg|>";
    d.turn_close = "<|end|>";
    d.text_channel = "<|text|>";
    d.thinking_channel = "<|think|>";
    d.tool_json_channel = "<|tool|>";
    d.required_stops = {"<|eos|>"};
    d.tool_framing = tf;
    if (tf == ToolFraming::inline_xml) {
        d.tool_open = "<tool_call>";
        d.tool_close = "</tool_call>";
        d.tag_tools = make_fn_spec();
    } else if (tf == ToolFraming::control_token_json) {
        d.tool_call_id_sep = "[CALL_ID]";
        d.tool_args_sep = "[ARGS]";
    }
    return d;
}

ChatDialect make_tag_dialect(ToolFraming tf) {
    ChatDialect d{};
    d.name = "tag_test";
    d.framing = ChatFraming::inline_tags;
    d.probe_token = "<|eos|>";
    d.think_open = "<think>";
    d.think_close = "</think>";
    d.required_stops = {"<|eos|>"};
    d.strip_leading_newline_after_think = true;
    d.tool_framing = tf;
    if (tf == ToolFraming::structured_channel) {
        d.tool_open = "<tool_call>";
        d.tool_close = "</tool_call>";
    } else if (tf == ToolFraming::inline_xml) {
        d.tool_open = "<tool_call>";
        d.tool_close = "</tool_call>";
        d.tag_tools = make_fn_spec();
    } else {
        d.tool_open = "[TOOL_CALLS]";
        d.tool_call_id_sep = "[CALL_ID]";
        d.tool_args_sep = "[ARGS]";
    }
    return d;
}

ChatDialect make_recipient_dialect(ToolFraming tf, bool wrap_atem = true, bool trim = false) {
    ChatDialect d{};
    d.name = "recip_test";
    d.framing = ChatFraming::recipient_header;
    d.trim_stream_text = trim;
    d.probe_token = "<|eot|>";
    d.turn_close = "<|eom|>";
    d.text_channel = "user";
    d.thinking_channel = "self";
    d.tool_text_channel = "commentary";
    d.recipient_prefix = " to=";
    d.message_sep = "<|message|>";
    d.header_modifier_prefix = " constrain=";
    d.structured_output_header = "to=user constrain=json<|message|>";
    d.allow_bare_recipient_switch = true;
    d.required_stops = {"<|eot|>"};
    d.grammar_hard_stops = {"<|eot|>"};
    d.tool_framing = tf;
    if (tf == ToolFraming::inline_xml) {
        d.tag_tools = make_atem_spec();
        if (wrap_atem) {
            d.tool_open = "<atem:function_calls>";
            d.tool_close = "</atem:function_calls>";
        }
    } else if (tf == ToolFraming::control_token_json) {
        d.tool_open = "[TOOL_CALLS]";
        d.tool_call_id_sep = "[CALL_ID]";
        d.tool_args_sep = "[ARGS]";
    }
    return d;
}

constexpr std::array<std::string_view, 8> k_header_specials = {
    "<|msg|>", "<|end|>", "<|text|>", "<|think|>", "<|tool|>", "<|eos|>", "[CALL_ID]", "[ARGS]",
};

constexpr std::array<std::string_view, 8> k_tag_specials = {
    "<|eos|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "[TOOL_CALLS]", "[CALL_ID]",
    "[ARGS]",
};

constexpr std::array<std::string_view, 6> k_recipient_specials_lit_sep = {
    "<|eot|>", "<|eom|>", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]", "<|pad|>",
};

constexpr std::array<std::string_view, 7> k_recipient_specials_tok_sep = {
    "<|eot|>", "<|eom|>", "<|message|>", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]", "<|pad|>",
};

void test_3x3_chunk_invariance_oracle() {
    for (const ToolFraming tf : {ToolFraming::structured_channel, ToolFraming::inline_xml,
                                 ToolFraming::control_token_json}) {
        {
            const ChatDialect d = make_header_dialect(tf);
            std::vector<TokenPiece> seq = {
                {true, "<|msg|>"},
                {true, "<|think|>"},
                {false, "plan alpha"},
                {true, "<|end|>"},
                {true, "<|msg|>"},
                {true, "<|text|>"},
                {false, "Calling tool."},
                {true, "<|end|>"},
                {true, "<|msg|>"},
                {false, "lookup"},
                {true, "<|tool|>"},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, R"({"name":"lookup","args":{"k":"v","n":7}})"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({false, "<function=lookup>\n<parameter=k>\nv\n</parameter>\n"
                                      "<parameter=n>\n7\n</parameter>\n</function>"});
            } else {
                seq.push_back({false, "lookup"});
                seq.push_back({true, "[CALL_ID]"});
                seq.push_back({false, "cid_h1"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"k":"v","n":7})"});
            }
            seq.push_back({true, "<|end|>"});
            seq.push_back({true, "<|eos|>"});

            const Completion c = assert_chunk_invariance_oracle(k_header_specials, d, seq);
            SEPPIA_TEST_EQ(c.reasoning_content, "plan alpha");
            SEPPIA_TEST_EQ(c.content, "Calling tool.");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "lookup");
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("n").get<int>(), 7);
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
        }

        {
            const ChatDialect d = make_tag_dialect(tf);
            std::vector<TokenPiece> seq = {
                {true, "<think>"},
                {false, "tag reason"},
                {true, "</think>"},
                {false, "\nTag intro."},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, "<tool_call>"});
                seq.push_back({false, R"({"name":"lookup","args":{"k":"v","n":8}})"});
                seq.push_back({false, "</tool_call>"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({false, "<tool_call><function=lookup>\n<parameter=k>\nv\n"
                                      "</parameter>\n<parameter=n>\n8\n</parameter>\n"
                                      "</function></tool_call>"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "lookup"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"k":"v","n":8})"});
            }
            seq.push_back({true, "<|eos|>"});

            const Completion c = assert_chunk_invariance_oracle(k_tag_specials, d, seq);
            SEPPIA_TEST_EQ(c.reasoning_content, "tag reason");
            SEPPIA_TEST_EQ(c.content, "Tag intro.");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "lookup");
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("n").get<int>(), 8);
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
        }

        {
            const ChatDialect d = make_recipient_dialect(tf, true, false);
            std::vector<TokenPiece> seq = {
                {false, "to=self<|message|>recip think to=tools<|message|>"},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, R"({"name":"lookup","args":{"k":"v","n":9}})"});
                seq.push_back({false, " to=user<|message|>Done."});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back(
                    {false, "<atem:function_calls>\n"
                            "<atem:invoke name=\"lookup\">\n"
                            "<atem:parameter name=\"k\" string=\"true\">v</atem:parameter>\n"
                            "<atem:parameter name=\"n\" string=\"false\">9</atem:parameter>\n"
                            "</atem:invoke>\n"
                            "</atem:function_calls> to=user<|message|>Done."});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "lookup"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"k":"v","n":9})"});
                seq.push_back({false, " to=user<|message|>Done."});
            }
            seq.push_back({true, "<|eom|>"});
            seq.push_back({true, "<|eot|>"});

            const Completion c =
                assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq);
            SEPPIA_TEST_EQ(c.reasoning_content, "recip think");
            SEPPIA_TEST_EQ(c.content, "Done.");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "lookup");
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("n").get<int>(), 9);
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
        }
    }
}

void test_cjk_unicode_and_adversarial_bytes_matrix() {
    const std::string utf8_bom = "\xEF\xBB\xBF";
    const std::string zwsp = "\xE2\x80\x8B";
    const std::string combining_e = "e\xCC\x81";
    const std::string zwj_family = "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D"
                                   "\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6";
    const std::string cjk_mix =
        utf8_bom + "中文测试：你好世界 日本語テスト 한국어테스트 🚀🧪 " + zwj_family + " " +
        combining_e + " مرحبا بالعالم " + zwsp;
    const std::string with_nul = std::string("前缀") + '\0' + "后缀🚀";

    for (const ToolFraming tf : {ToolFraming::structured_channel, ToolFraming::inline_xml,
                                 ToolFraming::control_token_json}) {
        {
            const ChatDialect d = make_header_dialect(tf);
            std::vector<TokenPiece> seq = {
                {true, "<|msg|>"},
                {true, "<|think|>"},
                {false, cjk_mix},
                {true, "<|end|>"},
                {true, "<|msg|>"},
                {true, "<|text|>"},
                {false, with_nul},
                {true, "<|end|>"},
                {true, "<|msg|>"},
                {false, "translate"},
                {true, "<|tool|>"},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, std::string(R"({"name":"translate","args":{"text":")") +
                                          cjk_mix + R"(","esc":"\u4e2d\u6587\uD83D\uDE80"}})"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({false, "<function=translate>\n<parameter=中文键>\n" + cjk_mix +
                                          "\n</parameter>\n</function>"});
            } else {
                seq.push_back({false, "translate"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, std::string(R"({"text":")") + cjk_mix +
                                          R"(","esc":"\u4e2d\u6587\uD83D\uDE80"})"});
            }
            seq.push_back({true, "<|end|>"});
            seq.push_back({true, "<|eos|>"});

            const Completion c =
                assert_chunk_invariance_oracle(k_header_specials, d, seq, {}, 0xC1C2C3C4u);
            SEPPIA_TEST_EQ(c.reasoning_content, cjk_mix);
            SEPPIA_TEST_EQ(c.content, with_nul);
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            if (tf == ToolFraming::inline_xml) {
                SEPPIA_TEST_EQ(args.at("中文键").get<std::string>(), cjk_mix);
            } else {
                SEPPIA_TEST_EQ(args.at("text").get<std::string>(), cjk_mix);
                SEPPIA_TEST_EQ(args.at("esc").get<std::string>(), "中文🚀");
            }
        }

        {
            const ChatDialect d = make_tag_dialect(tf);
            std::vector<TokenPiece> seq = {
                {true, "<think>"},
                {false, cjk_mix},
                {true, "</think>"},
                {false, "\n"},
                {false, with_nul},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, "<tool_call>"});
                seq.push_back({false, std::string(R"({"name":"translate","args":{"text":")") +
                                          cjk_mix + R"(","esc":"\u4e2d\u6587\uD83D\uDE80"}})"});
                seq.push_back({false, "</tool_call>"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({false, "<tool_call><function=translate>\n<parameter=中文键>\n" +
                                          cjk_mix + "\n</parameter>\n</function></tool_call>"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "translate"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, std::string(R"({"text":")") + cjk_mix +
                                          R"(","esc":"\u4e2d\u6587\uD83D\uDE80"})"});
            }
            seq.push_back({true, "<|eos|>"});

            const Completion c =
                assert_chunk_invariance_oracle(k_tag_specials, d, seq, {}, 0xC1C2C3C4u);
            SEPPIA_TEST_EQ(c.reasoning_content, cjk_mix);
            SEPPIA_TEST_EQ(c.content, with_nul);
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            if (tf == ToolFraming::inline_xml) {
                SEPPIA_TEST_EQ(args.at("中文键").get<std::string>(), cjk_mix);
            } else {
                SEPPIA_TEST_EQ(args.at("text").get<std::string>(), cjk_mix);
                SEPPIA_TEST_EQ(args.at("esc").get<std::string>(), "中文🚀");
            }
        }

        {
            const ChatDialect d = make_recipient_dialect(tf, true, false);
            std::vector<TokenPiece> seq = {
                {false, "to=self<|message|>" + cjk_mix + " to=tools<|message|>"},
            };
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, std::string(R"({"name":"translate","args":{"text":")") +
                                          cjk_mix + R"(","esc":"\u4e2d\u6587\uD83D\uDE80"}})"});
                seq.push_back({false, " to=user<|message|>" + with_nul});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({false, "<atem:function_calls><atem:invoke name=\"translate\">"
                                      "<atem:parameter name=\"中文键\" string=\"true\">" +
                                          cjk_mix +
                                          "</atem:parameter></atem:invoke></atem:function_calls>"
                                          " to=user<|message|>" +
                                          with_nul});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "translate"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, std::string(R"({"text":")") + cjk_mix +
                                          R"(","esc":"\u4e2d\u6587\uD83D\uDE80"})"});
                seq.push_back({false, " to=user<|message|>" + with_nul});
            }
            seq.push_back({true, "<|eom|>"});
            seq.push_back({true, "<|eot|>"});

            const Completion c = assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d,
                                                                seq, {}, 0xC1C2C3C4u);
            SEPPIA_TEST_EQ(c.reasoning_content, cjk_mix);
            SEPPIA_TEST_EQ(c.content, with_nul);
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            if (tf == ToolFraming::inline_xml) {
                SEPPIA_TEST_EQ(args.at("中文键").get<std::string>(), cjk_mix);
            } else {
                SEPPIA_TEST_EQ(args.at("text").get<std::string>(), cjk_mix);
                SEPPIA_TEST_EQ(args.at("esc").get<std::string>(), "中文🚀");
            }
        }
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        StreamOptions stop_opts;
        stop_opts.stop = {"停止"};

        const std::vector<TokenPiece> stop_seq = {
            {false, "to=self<|message|>思考中包含停止不会中断"
                    " to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"echo\">"
                    "<atem:parameter name=\"msg\" string=\"true\">工具参数里的停止也不会中断</atem:parameter>"
                    "</atem:invoke></atem:function_calls>"
                    " to=user<|message|>正文输出在这里停止后面的内容应被截断"},
            {true, "<|eot|>"},
        };
        const Completion c = assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d,
                                                            stop_seq, stop_opts, 0xABCD1234u);
        SEPPIA_TEST_EQ(c.reasoning_content, "思考中包含停止不会中断");
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("msg").get<std::string>(),
                       "工具参数里的停止也不会中断");
        SEPPIA_TEST_EQ(c.content, "正文输出在这里");
        SEPPIA_TEST_CHECK(c.stop_sequence.has_value());
        SEPPIA_TEST_EQ(*c.stop_sequence, "停止");
        SEPPIA_TEST_EQ(*c.finish_reason, "stop");
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const std::vector<TokenPiece> cjk_no_split = {
            {false, "to=self<|message|>中文to=user<|message|>仍是思考"},
            {true, "<|eot|>"},
        };
        const Completion c1 =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, cjk_no_split);
        SEPPIA_TEST_EQ(c1.reasoning_content, "中文to=user<|message|>仍是思考");
        SEPPIA_TEST_EQ(c1.content, "");

        const std::vector<TokenPiece> cjk_space_split = {
            {false, "to=self<|message|>中文 to=user<|message|>切换正文"},
            {true, "<|eot|>"},
        };
        const Completion c2 =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, cjk_space_split);
        SEPPIA_TEST_EQ(c2.reasoning_content, "中文");
        SEPPIA_TEST_EQ(c2.content, "切换正文");

        const std::vector<TokenPiece> cjk_nl_split = {
            {false, "to=self<|message|>中文\nto=user<|message|>换行切换"},
            {true, "<|eot|>"},
        };
        const Completion c3 =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, cjk_nl_split);
        SEPPIA_TEST_EQ(c3.reasoning_content, "中文\n");
        SEPPIA_TEST_EQ(c3.content, "换行切换");

        const std::vector<TokenPiece> latin_no_split = {
            {false, "to=self<|message|>caféto=user<|message|>literal"},
            {true, "<|eot|>"},
        };
        const Completion c4 =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, latin_no_split);
        SEPPIA_TEST_EQ(c4.reasoning_content, "caféto=user<|message|>literal");
        SEPPIA_TEST_EQ(c4.content, "");

        const std::vector<TokenPiece> emdash_split = {
            {false, "to=self<|message|>thought\xE2\x80\x94to=user<|message|>after_dash"},
            {true, "<|eot|>"},
        };
        const Completion c5 =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, emdash_split);
        SEPPIA_TEST_EQ(c5.reasoning_content, "thought\xE2\x80\x94");
        SEPPIA_TEST_EQ(c5.content, "after_dash");
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::structured_channel, false, false);
        const std::string bad_bytes =
            std::string("A") + "\xC0\xAF" + "B" + "\xE0\x80\xAF" + "C" + "\xED\xA0\x80" + "D" +
            "\x80\xBF" + "E" + "\xF0\x9F";
        const std::vector<TokenPiece> seq = {
            {false, "to=user<|message|>"},
            {false, bad_bytes},
            {true, "<|eot|>"},
        };
        const auto enc = encode_pieces(k_recipient_specials_lit_sep, "{{ messages[0].content }}", d,
                                       split_pieces(seq, SplitMode::fixed_1));
        const Completion c = run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, {}, true);
        SEPPIA_TEST_CHECK(unicode::is_valid_utf8(c.content));
        SEPPIA_TEST_CHECK(c.content.find("\xEF\xBF\xBD") != std::string::npos);
        SEPPIA_TEST_CHECK(c.content.front() == 'A');
    }
}

void test_recipient_framer_torture_and_multiturn_isolation() {
    const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);

    {
        const std::string full =
            "to=self<|message|>inner thought"
            " to=commentary<|message|>side note"
            " to=user constrain=json<|message|>{\"ok\":true}";
        const EncodedStream base = encode_pieces(k_recipient_specials_lit_sep,
                                                 "{{ messages[0].content }}", d,
                                                 {{false, full}, {true, "<|eot|>"}});
        const Completion oracle = run_and_verify_accumulate_parity(base.fmt, base.ids);
        SEPPIA_TEST_EQ(oracle.reasoning_content, "inner thought");
        SEPPIA_TEST_EQ(oracle.content, "side note{\"ok\":true}");

        for (std::size_t cut = 1; cut < full.size(); ++cut) {
            const std::vector<TokenPiece> two_chunks = {
                {false, full.substr(0, cut)},
                {false, full.substr(cut)},
                {true, "<|eot|>"},
            };
            const EncodedStream enc = encode_pieces(k_recipient_specials_lit_sep,
                                                    "{{ messages[0].content }}", d, two_chunks);
            const Completion got = run_and_verify_accumulate_parity(enc.fmt, enc.ids);
            SEPPIA_TEST_EQ(got.reasoning_content, oracle.reasoning_content);
            SEPPIA_TEST_EQ(got.content, oracle.content);
        }
    }

    {
        const std::vector<TokenPiece> special_sep_seq = {
            {false, "to=self"},
            {true, "<|message|>"},
            {false, "think"},
            {false, " to=user constrain=json"},
            {true, "<|message|>"},
            {false, "{\"a\":1}"},
            {true, "<|eot|>"},
        };
        const Completion c_tok =
            assert_chunk_invariance_oracle(k_recipient_specials_tok_sep, d, special_sep_seq);
        SEPPIA_TEST_EQ(c_tok.reasoning_content, "think");
        SEPPIA_TEST_EQ(c_tok.content, "{\"a\":1}");
        SEPPIA_TEST_EQ(c_tok.reasoning_tokens, 1);
    }

    {
        const std::vector<TokenPiece> quoted_reasoning = {
            {false, "to=self<|message|>Check `to=user<|message|>` and ` to=commentary<|message|>`\n"
                    "```\nto=user<|message|>fenced\n```\ndone to=commentary<|message|>visible note"
                    " to=user<|message|>final"},
            {true, "<|eot|>"},
        };
        const Completion c_bt =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, quoted_reasoning);
        SEPPIA_TEST_EQ(
            c_bt.reasoning_content,
            "Check `to=user<|message|>` and ` to=commentary<|message|>`\n"
            "```\nto=user<|message|>fenced\n```\ndone");
        SEPPIA_TEST_EQ(c_bt.content, "visible notefinal");

        const std::vector<TokenPiece> multi_tok_header = {
            {false, "to=self<|message|>"},
            {false, "r1"},
            {false, "r2"},
            {false, " to"},
            {false, "=user"},
            {false, "<|message|>"},
            {false, "ans"},
            {true, "<|eot|>"},
        };
        const EncodedStream enc_hdr = encode_pieces(
            k_recipient_specials_lit_sep, "{{ messages[0].content }}", d, multi_tok_header);
        const Completion c_hdr = run_and_verify_accumulate_parity(enc_hdr.fmt, enc_hdr.ids);
        SEPPIA_TEST_EQ(c_hdr.reasoning_content, "r1r2");
        SEPPIA_TEST_EQ(c_hdr.content, "ans");
        SEPPIA_TEST_EQ(c_hdr.reasoning_tokens, 2);

        const std::vector<TokenPiece> rejected_cand = {
            {false, "to=self<|message|>"},
            {false, "go"},
            {false, " to"},
            {false, "day"},
            {false, " to"},
            {false, "=user"},
            {true, "<|message|>"},
            {false, "ok"},
            {true, "<|eot|>"},
        };
        const EncodedStream enc_rej = encode_pieces(
            k_recipient_specials_tok_sep, "{{ messages[0].content }}", d, rejected_cand);
        const Completion c_rej = run_and_verify_accumulate_parity(enc_rej.fmt, enc_rej.ids);
        SEPPIA_TEST_EQ(c_rej.reasoning_content, "go today");
        SEPPIA_TEST_EQ(c_rej.content, "ok");
        SEPPIA_TEST_EQ(c_rej.reasoning_tokens, 3);
    }

    {
        for (const std::string_view blocked : {"xto=user<|message|>no", "9to=user<|message|>no",
                                               "_to=user<|message|>no", "goto=user<|message|>no"}) {
            const std::vector<TokenPiece> seq = {
                {false, "to=self<|message|>" + std::string(blocked)},
                {true, "<|eot|>"},
            };
            const Completion c =
                assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq);
            SEPPIA_TEST_EQ(c.reasoning_content, blocked);
            SEPPIA_TEST_EQ(c.content, "");
        }

        for (const std::string_view delim : {"\n", " ", ".", ")", ">", "\""}) {
            const std::vector<TokenPiece> seq = {
                {false, "to=self<|message|>body" + std::string(delim) + "to=user<|message|>yes"},
                {true, "<|eot|>"},
            };
            const Completion c =
                assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq);
            SEPPIA_TEST_EQ(c.content, "yes");
        }
    }

    {
        const std::vector<TokenPiece> overlap = {
            {false, "to=user to=self<|message|>Reason"},
            {true, "<|eot|>"},
        };
        const Completion c_ov =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, overlap);
        SEPPIA_TEST_EQ(c_ov.content, "to=user");
        SEPPIA_TEST_EQ(c_ov.reasoning_content, "Reason");

        const std::vector<TokenPiece> double_space = {
            {false, "  to=user<|message|>Hi"},
            {true, "<|eot|>"},
        };
        const Completion c_ds =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, double_space);
        SEPPIA_TEST_EQ(c_ds.content, " Hi");

        const std::vector<TokenPiece> bad_mod = {
            {false, "to=user constrain=json garbage"},
        };
        const Completion c_bm =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, bad_mod);
        SEPPIA_TEST_EQ(c_bm.content, "to=user constrain=json garbage");
        SEPPIA_TEST_EQ(*c_bm.finish_reason, "length");
    }

    {
        const std::vector<TokenPiece> inside_vs_after_lit = {
            {false, "to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"write\">"
                    "<atem:parameter name=\"body\" string=\"true\">"
                    "literal to=user<|message|> inside param</atem:parameter>"
                    "</atem:invoke></atem:function_calls>"
                    " to=user<|message|>After tool."},
            {true, "<|eot|>"},
        };
        const Completion c_lit =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, inside_vs_after_lit);
        SEPPIA_TEST_EQ(c_lit.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(c_lit.tool_calls[0].arguments).at("body").get<std::string>(),
                       "literal to=user<|message|> inside param");
        SEPPIA_TEST_EQ(c_lit.content, "After tool.");

        const std::vector<TokenPiece> inside_vs_after_tok = {
            {false, "to=tools"},
            {true, "<|message|>"},
            {false, "<atem:function_calls><atem:invoke name=\"write\">"
                    "<atem:parameter name=\"body\" string=\"true\">literal to=user"},
            {true, "<|message|>"},
            {false, " inside</atem:parameter></atem:invoke></atem:function_calls>\nto=user"},
            {true, "<|message|>"},
            {false, "After newline."},
            {true, "<|eot|>"},
        };
        const Completion c_tok =
            assert_chunk_invariance_oracle(k_recipient_specials_tok_sep, d, inside_vs_after_tok);
        SEPPIA_TEST_EQ(c_tok.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(c_tok.tool_calls[0].arguments).at("body").get<std::string>(),
                       "literal to=user<|message|> inside");
        SEPPIA_TEST_EQ(c_tok.content, "After newline.");
    }

    {
        const ChatDialect d_unwrap = make_recipient_dialect(ToolFraming::inline_xml, false, false);
        const std::vector<TokenPiece> seq = {
            {false, "to=tools<|message|>"
                    "<atem:invoke name=\"f1\"><atem:parameter name=\"a\" string=\"false\">1</atem:parameter></atem:invoke>\n"
                    "<atem:invoke name=\"f2\"><atem:parameter name=\"b\" string=\"true\">two</atem:parameter></atem:invoke>\n"
                    "to=user<|message|>Unwrapped done."},
            {true, "<|eot|>"},
        };
        const Completion c =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d_unwrap, seq);
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(c.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(c.tool_calls[0].arguments, R"({"a":1})");
        SEPPIA_TEST_EQ(c.tool_calls[1].name, "f2");
        SEPPIA_TEST_EQ(c.tool_calls[1].arguments, R"({"b":"two"})");
        SEPPIA_TEST_EQ(c.content, "Unwrapped done.");

        const std::vector<TokenPiece> unwrap_raw_param_close = {
            {false, "to=tools<|message|>raw </atem:parameter> text"},
            {true, "<|eot|>"},
        };
        const Completion c_raw = assert_chunk_invariance_oracle(
            k_recipient_specials_lit_sep, d_unwrap, unwrap_raw_param_close);
        SEPPIA_TEST_CHECK(c_raw.tool_calls.empty());
        SEPPIA_TEST_EQ(c_raw.content, "raw </atem:parameter> text");
    }

    {
        const std::vector<TokenPiece> trailing_ws_eof = {
            {false, "to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"ping\"></atem:invoke></atem:function_calls>\n\n"},
            {true, "<|eot|>"},
        };
        const Completion c_ws =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, trailing_ws_eof);
        SEPPIA_TEST_EQ(c_ws.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c_ws.content, "");

        const std::vector<TokenPiece> multi_space_switch = {
            {false, "to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"ping\"></atem:invoke></atem:function_calls>\n\n  "
                    "to=user<|message|>Hi"},
            {true, "<|eot|>"},
        };
        const Completion c_ms =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, multi_space_switch);
        SEPPIA_TEST_EQ(c_ms.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c_ms.content, "Hi");
    }

    {
        const ChatDialect d_hdr = make_header_dialect(ToolFraming::structured_channel);
        const std::vector<TokenPiece> unterminated_hdr_json = {
            {true, "<|msg|>"},
            {false, "write"},
            {true, "<|tool|>"},
            {false, R"({"name":"write","args":{"body":"unterminated)"},
            {true, "<|end|>"},
            {true, "<|msg|>"},
            {true, "<|text|>"},
            {false, "Recovered."},
            {true, "<|end|>"},
            {true, "<|eos|>"},
        };
        const Completion ch =
            assert_chunk_invariance_oracle(k_header_specials, d_hdr, unterminated_hdr_json);
        SEPPIA_TEST_EQ(ch.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ch.tool_calls[0].name, "write");
        SEPPIA_TEST_EQ(ch.content, "Recovered.");

        const ChatDialect d_rec_json =
            make_recipient_dialect(ToolFraming::structured_channel, false, false);
        const std::vector<TokenPiece> unterminated_rec_json = {
            {false, R"(to=tools<|message|>{"name":"write","args":{"body":"cut)"},
            {true, "<|eom|>"},
            {false, "to=user<|message|>Recovered."},
            {true, "<|eot|>"},
        };
        const Completion cr = assert_chunk_invariance_oracle(
            k_recipient_specials_lit_sep, d_rec_json, unterminated_rec_json);
        SEPPIA_TEST_EQ(cr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cr.tool_calls[0].name, "write");
        SEPPIA_TEST_EQ(cr.content, "Recovered.");

        const ChatDialect d_rec_tok =
            make_recipient_dialect(ToolFraming::control_token_json, false, false);
        const std::vector<TokenPiece> rec_tok_parallel = {
            {false, "to=tools<|message|>"},
            {true, "[TOOL_CALLS]"},
            {false, "f1"},
            {true, "[ARGS]"},
            {false, R"({"a":1})"},
            {true, "[TOOL_CALLS]"},
            {false, "f2"},
            {true, "[ARGS]"},
            {false, R"({"b":2})"},
            {true, "<|eot|>"},
        };
        const Completion c_par = assert_chunk_invariance_oracle(
            k_recipient_specials_lit_sep, d_rec_tok, rec_tok_parallel);
        SEPPIA_TEST_EQ(c_par.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(c_par.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(c_par.tool_calls[1].name, "f2");

        StreamOptions single;
        single.parallel_tool_calls = false;
        const Completion c_one = assert_chunk_invariance_oracle(
            k_recipient_specials_lit_sep, d_rec_tok, rec_tok_parallel, single);
        SEPPIA_TEST_EQ(c_one.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c_one.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(*c_one.finish_reason, "tool_calls");
    }

    {
        const ChatDialect d_trim = make_recipient_dialect(ToolFraming::inline_xml, true, true);
        const std::vector<TokenPiece> multi_turn = {
            {false, "to=self<|message|>  turn1 think  "},
            {true, "<|eom|>"},
            {false, "to=tools<|message|><atem:function_calls>broken_xml"},
            {true, "<|eom|>"},
            {false, "to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"ok_fn\">"
                    "<atem:parameter name=\"x\" string=\"false\">42</atem:parameter>"
                    "</atem:invoke></atem:function_calls>"},
            {true, "<|eom|>"},
            {false, "to=user constrain=json<|message|>  {\"step\":1}  "},
            {true, "<|eom|>"},
            {false, "to=user<|message|>  plain2  "},
            {true, "<|eom|>"},
            {false, "to=self<|message|>  think2  "},
            {false, " to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"fn2\"></atem:invoke></atem:function_calls>"
                    " to=user<|message|>  final  "},
            {true, "<|eot|>"},
        };
        const Completion c =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d_trim, multi_turn);
        SEPPIA_TEST_EQ(c.reasoning_content, "turn1 thinkthink2");
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(c.tool_calls[0].name, "ok_fn");
        SEPPIA_TEST_EQ(c.tool_calls[0].arguments, R"({"x":42})");
        SEPPIA_TEST_EQ(c.tool_calls[1].name, "fn2");
        SEPPIA_TEST_EQ(c.tool_calls[1].arguments, "{}");
        SEPPIA_TEST_CHECK(c.content.find("broken_xml") != std::string::npos);
        SEPPIA_TEST_CHECK(c.content.find("{\"step\":1}") != std::string::npos);
        SEPPIA_TEST_CHECK(c.content.find("plain2") != std::string::npos);
        SEPPIA_TEST_CHECK(c.content.find("final") != std::string::npos);
    }

    {
        const ChatFormat fmt =
            test::make_chat_format(k_recipient_specials_lit_sep, "{{ messages[0].content }}", d);
        const auto prefill_think = fmt.tokenizer().encode("to=self<|message|>", true);
        StreamParser p = fmt.parser(prefill_think);
        SEPPIA_TEST_EQ(p.num_tokens(), 0);
        SEPPIA_TEST_EQ(p.reasoning_tokens(), 0);
        std::vector<Delta> deltas;
        for (const int32_t id : fmt.tokenizer().encode("abc to=user<|message|>hi<|eot|>", true)) {
            p.feed(id, deltas);
        }
        p.finish(deltas);
        SEPPIA_TEST_EQ(p.result().reasoning_content, "abc");
        SEPPIA_TEST_EQ(p.result().content, "hi");
        SEPPIA_TEST_CHECK(p.reasoning_tokens() >= 3);

        const auto prefill_partial = fmt.tokenizer().encode("to=us", false);
        StreamParser pp = fmt.parser(prefill_partial);
        SEPPIA_TEST_EQ(pp.num_tokens(), 0);
        SEPPIA_TEST_EQ(pp.reasoning_tokens(), 0);
        deltas.clear();
        for (const int32_t id : fmt.tokenizer().encode("er<|message|>seeded<|eot|>", true)) {
            pp.feed(id, deltas);
        }
        pp.finish(deltas);
        SEPPIA_TEST_EQ(pp.result().content, "seeded");
    }

    {
        for (const std::string_view partial :
             {" to", " to=", " to=u", " to=user", " to=user ", " to=user constrain=",
              " to=user constrain=j", " to=user<|mess", " to=user constrain=json<|mess"}) {
            const std::vector<TokenPiece> seq = {
                {false, "to=user<|message|>prefix" + std::string(partial)},
            };
            const Completion c =
                assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq);
            SEPPIA_TEST_EQ(c.content, "prefix" + std::string(partial));
            SEPPIA_TEST_EQ(*c.finish_reason, "length");
        }
    }
}

void test_tool_parsers_atem_parallel_limits_and_fallbacks() {
    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const OJson tools = OJson::parse(R"([{
            "type": "function",
            "function": {
                "name": "probe",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "s_num": {"type": "string"},
                        "py_t": {"type": "boolean"},
                        "py_f": {"type": "boolean"},
                        "py_n": {"type": ["integer", "null"]},
                        "nan_v": {"type": "number"},
                        "inf_v": {"type": "number"}
                    }
                }
            }
        }])");
        StreamOptions opts;
        opts.tools = tools;
        const std::vector<TokenPiece> seq = {
            {false, "to=tools<|message|><atem:function_calls>"
                    "<atem:invoke name=\"probe\">"
                    "<atem:parameter name=\"s_num\" string=\"true\">123</atem:parameter>"
                    "<atem:parameter name=\"s_bool\" string=\"true\">true</atem:parameter>"
                    "<atem:parameter name=\"s_null\" string=\"true\">null</atem:parameter>"
                    "<atem:parameter name=\"s_arr\" string=\"true\">[1,2]</atem:parameter>"
                    "<atem:parameter name=\"f_num\" string=\"false\">123</atem:parameter>"
                    "<atem:parameter name=\"f_arr\" string=\"false\">[1,2]</atem:parameter>"
                    "<atem:parameter name=\"f_obj\" string=\"false\">{\"a\":1}</atem:parameter>"
                    "<atem:parameter name=\"f_bad\" string=\"false\">not_json</atem:parameter>"
                    "<atem:parameter name=\"f_broken\" string=\"false\">{broken</atem:parameter>"
                    "<atem:parameter name=\"py_t\">True</atem:parameter>"
                    "<atem:parameter name=\"py_f\">False</atem:parameter>"
                    "<atem:parameter name=\"py_n\">None</atem:parameter>"
                    "<atem:parameter name=\"nan_v\">NaN</atem:parameter>"
                    "<atem:parameter name=\"inf_v\">Infinity</atem:parameter>"
                    "</atem:invoke>"
                    "<atem:invoke name=\"second\">"
                    "<atem:parameter name=\"ok\" string=\"false\">true</atem:parameter>"
                    "</atem:invoke>"
                    "</atem:function_calls>"},
            {true, "<|eot|>"},
        };
        const Completion c =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq, opts);
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
        const OJson a0 = OJson::parse(c.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(a0.at("s_num").get<std::string>(), "123");
        SEPPIA_TEST_EQ(a0.at("s_bool").get<std::string>(), "true");
        SEPPIA_TEST_EQ(a0.at("s_null").get<std::string>(), "null");
        SEPPIA_TEST_EQ(a0.at("s_arr").get<std::string>(), "[1,2]");
        SEPPIA_TEST_EQ(a0.at("f_num").get<int>(), 123);
        SEPPIA_TEST_EQ(a0.at("f_arr").size(), std::size_t{2});
        SEPPIA_TEST_EQ(a0.at("f_obj").at("a").get<int>(), 1);
        SEPPIA_TEST_EQ(a0.at("f_bad").get<std::string>(), "not_json");
        SEPPIA_TEST_EQ(a0.at("f_broken").get<std::string>(), "{broken");
        SEPPIA_TEST_EQ(a0.at("py_t").get<bool>(), true);
        SEPPIA_TEST_EQ(a0.at("py_f").get<bool>(), false);
        SEPPIA_TEST_CHECK(a0.at("py_n").is_null());
        SEPPIA_TEST_EQ(a0.at("nan_v").get<std::string>(), "NaN");
        SEPPIA_TEST_EQ(a0.at("inf_v").get<std::string>(), "Infinity");
        SEPPIA_TEST_EQ(c.tool_calls[1].name, "second");
        SEPPIA_TEST_EQ(c.tool_calls[1].arguments, R"({"ok":true})");

        StreamOptions single_opts = opts;
        single_opts.parallel_tool_calls = false;
        const Completion cs =
            assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d, seq, single_opts);
        SEPPIA_TEST_EQ(cs.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cs.tool_calls[0].name, "probe");
        SEPPIA_TEST_EQ(*cs.finish_reason, "tool_calls");
    }

    {
        StreamOptions single;
        single.parallel_tool_calls = false;

        const ChatDialect d_json = make_header_dialect(ToolFraming::structured_channel);
        const std::vector<TokenPiece> json_two = {
            {true, "<|msg|>"},
            {false, "f1"},
            {true, "<|tool|>"},
            {false, R"({"name":"f1","args":{"a":1}})"},
            {true, "<|end|>"},
            {true, "<|msg|>"},
            {false, "f2"},
            {true, "<|tool|>"},
            {false, R"({"name":"f2","args":{"b":2}})"},
            {true, "<|end|>"},
            {true, "<|eos|>"},
        };
        const Completion cj =
            assert_chunk_invariance_oracle(k_header_specials, d_json, json_two, single);
        SEPPIA_TEST_EQ(cj.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(cj.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(*cj.finish_reason, "tool_calls");

        const ChatDialect d_tag = make_tag_dialect(ToolFraming::inline_xml);
        const std::vector<TokenPiece> tag_two = {
            {false, "<tool_call><function=f1><parameter=a>1</parameter></function>"
                    "<function=f2><parameter=b>2</parameter></function></tool_call>"},
            {true, "<|eos|>"},
        };
        const Completion ct =
            assert_chunk_invariance_oracle(k_tag_specials, d_tag, tag_two, single);
        SEPPIA_TEST_EQ(ct.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ct.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(*ct.finish_reason, "tool_calls");

        const ChatDialect d_tok = make_tag_dialect(ToolFraming::control_token_json);
        const std::vector<TokenPiece> tok_two = {
            {true, "[TOOL_CALLS]"},
            {false, "f1"},
            {true, "[ARGS]"},
            {false, R"({"a":1})"},
            {true, "[TOOL_CALLS]"},
            {false, "f2"},
            {true, "[ARGS]"},
            {false, R"({"b":2})"},
            {true, "<|eos|>"},
        };
        const Completion ck =
            assert_chunk_invariance_oracle(k_tag_specials, d_tok, tok_two, single);
        SEPPIA_TEST_EQ(ck.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ck.tool_calls[0].name, "f1");
        SEPPIA_TEST_EQ(*ck.finish_reason, "tool_calls");
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const ChatFormat fmt =
            test::make_chat_format(k_recipient_specials_lit_sep, "{{ messages[0].content }}", d);
        StreamParser empty = fmt.parser({});
        const auto d1 = empty.finish();
        SEPPIA_TEST_CHECK(d1.empty());
        SEPPIA_TEST_CHECK(empty.finished());
        SEPPIA_TEST_EQ(*empty.finish_reason(), "length");
        const auto d2 = empty.finish();
        SEPPIA_TEST_CHECK(d2.empty());
        const auto d3 = empty.feed(fmt.tokenizer().encode("ignored", false)[0]);
        SEPPIA_TEST_CHECK(d3.empty());
        SEPPIA_TEST_EQ(empty.num_tokens(), 0);
    }
}

void test_pimpl_move_accessors_and_hard_caps() {
    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const ChatFormat fmt =
            test::make_chat_format(k_recipient_specials_lit_sep, "{{ messages[0].content }}", d);

        StreamOptions opts;
        opts.stop = {"STOP_HERE"};
        StreamParser p1 = fmt.parser({}, opts);
        std::vector<Delta> deltas;

        for (const int32_t id : fmt.tokenizer().encode("to=user<|message|>hello ", false)) {
            p1.feed(id, deltas);
        }
        p1.feed(0xF0, deltas);
        p1.feed(0x9F, deltas);
        SEPPIA_TEST_CHECK(p1.pending_utf8_bytes() > 0);
        SEPPIA_TEST_CHECK(p1.held_stop_bytes() > 0);

        StreamParser p2(std::move(p1));
        SEPPIA_TEST_CHECK(p1.finished());
        SEPPIA_TEST_EQ(p1.num_tokens(), 0);
        SEPPIA_TEST_EQ(p1.reasoning_tokens(), 0);
        SEPPIA_TEST_CHECK(!p1.finish_reason().has_value());
        SEPPIA_TEST_CHECK(!p1.stop_sequence().has_value());
        SEPPIA_TEST_EQ(p1.pending_utf8_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(p1.held_stop_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(p1.pending_tag_bytes(), std::size_t{0});

        p2.feed(0x9A, deltas);
        p2.feed(0x80, deltas);
        SEPPIA_TEST_EQ(p2.pending_utf8_bytes(), std::size_t{0});

        for (const int32_t id : fmt.tokenizer().encode(" to=us", false)) p2.feed(id, deltas);
        SEPPIA_TEST_CHECK(p2.pending_tag_bytes() > 0);

        StreamParser p3 = fmt.parser({});
        p3 = std::move(p2);
        SEPPIA_TEST_CHECK(p2.finished());

        for (const int32_t id : fmt.tokenizer().encode("er<|message|>done<|eot|>", true)) {
            p3.feed(id, deltas);
        }
        p3.finish(deltas);
        SEPPIA_TEST_EQ(p3.result().content, "hello 🚀done");
        SEPPIA_TEST_EQ(p3.pending_utf8_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(p3.held_stop_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(p3.pending_tag_bytes(), std::size_t{0});
    }

    {
        const ChatDialect d = make_tag_dialect(ToolFraming::inline_xml);
        const ChatFormat fmt =
            test::make_chat_format(k_tag_specials, "{{ messages[0].content }}", d);
        StreamOptions opts;
        opts.parse_think_tags = true;
        StreamParser p = fmt.parser({}, opts);
        std::vector<Delta> deltas;
        for (const int32_t id : fmt.tokenizer().encode("<tool_ca", false)) p.feed(id, deltas);
        SEPPIA_TEST_CHECK(p.pending_tag_bytes() > 0);
        p.finish(deltas);
        SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(p.result().content, "<tool_ca");
    }

    {
        const ChatDialect dh = make_header_dialect(ToolFraming::structured_channel);
        const ChatFormat fh =
            test::make_chat_format(k_header_specials, "{{ messages[0].content }}", dh);
        StreamParser ph = fh.parser({});
        std::vector<Delta> deltas;
        ph.feed(*fh.tokenizer().token_id("<|msg|>"), deltas);
        const int32_t tok_a = fh.tokenizer().encode("a", false)[0];
        for (int i = 0; i < 2048; ++i) ph.feed(tok_a, deltas);
        ph.feed(*fh.tokenizer().token_id("<|text|>"), deltas);
        ph.feed(tok_a, deltas);
        ph.feed(*fh.tokenizer().token_id("<|eos|>"), deltas);
        ph.finish(deltas);
        SEPPIA_TEST_EQ(ph.result().content, "a");
    }

    {
        const ChatDialect dr = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const ChatFormat fr =
            test::make_chat_format(k_recipient_specials_lit_sep, "{{ messages[0].content }}", dr);
        StreamParser pr = fr.parser({});
        std::vector<Delta> deltas;
        const std::string flood = "to=" + std::string(4096, 'a');
        for (const char ch : flood) {
            pr.feed(static_cast<unsigned char>(ch), deltas);
            SEPPIA_TEST_CHECK(pr.pending_tag_bytes() <= 256);
        }
        pr.finish(deltas);
        SEPPIA_TEST_EQ(pr.result().content, flood);
        SEPPIA_TEST_EQ(pr.pending_tag_bytes(), std::size_t{0});

        StreamParser pr_mod = fr.parser({});
        deltas.clear();
        const std::string mod_flood = "to=user constrain=" + std::string(4096, 'z');
        for (const char ch : mod_flood) {
            pr_mod.feed(static_cast<unsigned char>(ch), deltas);
            SEPPIA_TEST_CHECK(pr_mod.pending_tag_bytes() <= 256);
        }
        pr_mod.finish(deltas);
        SEPPIA_TEST_EQ(pr_mod.result().content, mod_flood);
        SEPPIA_TEST_EQ(pr_mod.pending_tag_bytes(), std::size_t{0});

        StreamParser pr_utf = fr.parser({});
        for (int i = 0; i < 10000; ++i) {
            deltas.clear();
            pr_utf.feed(0xFF, deltas);
            SEPPIA_TEST_CHECK(pr_utf.pending_utf8_bytes() <= 64);
        }
        deltas.clear();
        pr_utf.finish(deltas);
        SEPPIA_TEST_EQ(pr_utf.pending_utf8_bytes(), std::size_t{0});
    }
}

void test_unmatched_role_tool_and_schema_passthrough() {
    constexpr std::string_view k_tmpl =
        "{%- if json_schema is defined and json_schema is not none -%}"
        "SCHEMA_OBJ={{ json_schema | tojson }}\n"
        "{%- endif -%}"
        "{%- for m in messages -%}"
        "[{{ m.role }}{%- if m.role == 'tool' -%}:{{ m.name }}{%- endif -%}]={{ m.content }}\n"
        "{%- endfor -%}";

    ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
    d.inject_json_schema_in_system = true;
    const ChatFormat fmt_inject = test::make_chat_format(k_recipient_specials_lit_sep, k_tmpl, d);

    ChatDialect d_no_inject = d;
    d_no_inject.inject_json_schema_in_system = false;
    const ChatFormat fmt_plain =
        test::make_chat_format(k_recipient_specials_lit_sep, k_tmpl, d_no_inject);

    {
        const OJson msgs = OJson::parse(R"([
            {"role": "tool", "content": "leading orphan"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "matched"},
            {"role": "tool", "tool_call_id": "c_missing", "content": "unmatched"},
            {"role": "tool", "tool_call_id": "c_missing", "name": "explicit_fn", "content": "kept"},
            {"role": "tool", "content": "no_id"}
        ])");
        const RenderedPrompt r = fmt_plain.render(msgs, nullptr, ChatOptions{});
        SEPPIA_TEST_CHECK(r.text.find("[tool:unknown]=leading orphan") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("[tool:search]=matched") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("[tool:unknown]=unmatched") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("[tool:explicit_fn]=kept") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("[tool:unknown]=no_id") != std::string::npos);
    }

    {
        const Sampling defaults{};
        const serve::ImageOptions img_opts{};
        const serve::ParseOptions parse_on{.structured_outputs = true};
        const serve::ParseOptions parse_off{.structured_outputs = false};

        const OJson req_schema = OJson::parse(R"({
            "model": "test",
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
                }
            }
        })");

        const serve::ChatRequest r_inj =
            serve::parse_request(req_schema, fmt_inject, 4096, defaults, img_opts, parse_on);
        const std::string dec_inj = fmt_inject.decode(r_inj.prompt_ids);
        SEPPIA_TEST_CHECK(dec_inj.find("SCHEMA_OBJ={\"type\": \"object\"") != std::string::npos);
        SEPPIA_TEST_CHECK(dec_inj.find("[system]=Respond with a valid JSON object matching this JSON Schema:") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(dec_inj.ends_with("to=user constrain=json<|message|>"));
        SEPPIA_TEST_CHECK(!r_inj.prefill_ids.empty());

        const serve::ChatRequest r_plain =
            serve::parse_request(req_schema, fmt_plain, 4096, defaults, img_opts, parse_on);
        const std::string dec_plain = fmt_plain.decode(r_plain.prompt_ids);
        SEPPIA_TEST_CHECK(dec_plain.find("SCHEMA_OBJ={\"type\": \"object\"") != std::string::npos);
        SEPPIA_TEST_CHECK(dec_plain.find("Respond with a valid JSON object") == std::string::npos);

        const OJson req_text = OJson::parse(R"({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "text"}
        })");
        const serve::ChatRequest r_txt =
            serve::parse_request(req_text, fmt_inject, 4096, defaults, img_opts, parse_on);
        const std::string dec_txt = fmt_inject.decode(r_txt.prompt_ids);
        SEPPIA_TEST_CHECK(dec_txt.find("SCHEMA_OBJ=") == std::string::npos);
        SEPPIA_TEST_CHECK(dec_txt.find("Respond with a valid JSON object") == std::string::npos);

        const OJson req_obj = OJson::parse(R"({
            "model": "test",
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "json_object"}
        })");
        const serve::ChatRequest r_obj =
            serve::parse_request(req_obj, fmt_inject, 4096, defaults, img_opts, parse_on);
        const std::string dec_obj = fmt_inject.decode(r_obj.prompt_ids);
        SEPPIA_TEST_CHECK(dec_obj.find("SCHEMA_OBJ=") == std::string::npos);
        SEPPIA_TEST_CHECK(dec_obj.find("Respond with a valid JSON object") == std::string::npos);
        SEPPIA_TEST_CHECK(dec_obj.ends_with("to=user constrain=json<|message|>"));

        SEPPIA_TEST_THROWS(
            (void)serve::parse_request(req_schema, fmt_inject, 4096, defaults, img_opts, parse_off),
            serve::BadRequest);

        ChatOptions bad_opts;
        bad_opts.response_json_schema = "{not valid json";
        SEPPIA_TEST_THROWS(
            (void)fmt_inject.render(OJson::array({{{"role", "user"}, {"content", "hi"}}}), nullptr,
                                    bad_opts),
            ChatError);
    }
}

std::size_t count_json_escaped_raw_bytes(std::string_view escaped, bool& pending_bs,
                                         int& pending_u_digits) {
    std::size_t raw = 0;
    for (const char ch : escaped) {
        if (pending_u_digits > 0) {
            --pending_u_digits;
            if (pending_u_digits == 0) ++raw;
            continue;
        }
        if (pending_bs) {
            pending_bs = false;
            if (ch == 'u') {
                pending_u_digits = 4;
            } else {
                ++raw;
            }
            continue;
        }
        if (ch == '\\') {
            pending_bs = true;
            continue;
        }
        ++raw;
    }
    return raw;
}

void test_tag_tool_incremental_string_streaming() {
    std::string payload;
    payload.reserve(9000);
    for (int i = 0; i < 120; ++i) {
        payload += "line_" + std::to_string(i) + ": 中文测试🚀 \"quoted\" \\path\\to\\file\t";
        payload += "fake </paramet_not_close> </functio_not_close> </atem:paramet_not_close> ";
        payload += "ctrl=\x01\x1f\r\n";
    }
    payload += "EOF_MARKER";
    SEPPIA_TEST_CHECK(payload.size() > 8192u);

    const OJson tools = OJson::parse(R"([{
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "count": {"type": "integer"},
                    "note": {"type": ["string", "null"]},
                    "empty_nl": {"type": "string"}
                }
            }
        }
    }])");

    auto verify_incremental = [&](std::span<const std::string_view> specials,
                                  const ChatDialect& dialect, const std::string& prefix_markup,
                                  const std::string& raw_body, const std::string& suffix_markup,
                                  const std::string& expected_arg_prefix,
                                  const StreamOptions& opts) {
        const std::vector<TokenPiece> base = {
            {false, prefix_markup + raw_body + suffix_markup},
            {true, std::string(dialect.required_stops[0])},
        };
        const Completion oracle = assert_chunk_invariance_oracle(specials, dialect, base, opts);
        SEPPIA_TEST_EQ(oracle.tool_calls.size(), std::size_t{1});
        const OJson parsed = OJson::parse(oracle.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(parsed.at("content").get<std::string>(), payload);
        SEPPIA_TEST_EQ(parsed.at("count").get<int>(), 42);
        SEPPIA_TEST_EQ(parsed.at("note").get<std::string>(), "");
        SEPPIA_TEST_EQ(parsed.at("empty_nl").get<std::string>(), "\n");

        for (const SplitMode mode : {SplitMode::fixed_1, SplitMode::seeded_random}) {
            std::vector<TokenPiece> pieces;
            pieces.push_back({false, prefix_markup});
            const std::size_t body_start_idx = pieces.size();
            const std::vector<TokenPiece> body_splits =
                split_pieces({TokenPiece{false, raw_body}}, mode, 0xCAFEBABEu);
            pieces.insert(pieces.end(), body_splits.begin(), body_splits.end());
            const std::size_t body_end_idx = pieces.size();
            pieces.push_back({false, suffix_markup});
            pieces.push_back({true, std::string(dialect.required_stops[0])});

            constexpr std::string_view k_tmpl = "{{ messages[0].content }}";
            const EncodedStream enc = encode_pieces(specials, k_tmpl, dialect, pieces);
            StreamOptions run_opts = opts;
            run_opts.accumulate = false;
            run_opts.next_call_id = [] { return std::string("call_0"); };
            StreamParser parser = enc.fmt.parser({}, std::move(run_opts));

            std::string all_args;
            std::size_t value_deltas = 0;
            std::size_t fed_body_bytes = 0;
            std::size_t emitted_value_raw_bytes = 0;
            std::size_t max_buffered_bytes = 0;
            bool prefix_stripped = false;
            bool pending_bs = false;
            int pending_u = 0;

            for (std::size_t idx = 0; idx < enc.ids.size(); ++idx) {
                const bool in_body = idx >= body_start_idx && idx < body_end_idx;
                if (in_body) fed_body_bytes += pieces[idx].bytes.size();

                std::vector<Delta> step_deltas;
                parser.feed(enc.ids[idx], step_deltas);
                for (const Delta& d : step_deltas) {
                    if (!d.tool_call.has_value()) continue;
                    SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.tool_call->arguments));
                    all_args += d.tool_call->arguments;
                    if (!in_body || d.tool_call->arguments.empty()) continue;

                    std::string_view chunk = d.tool_call->arguments;
                    if (!prefix_stripped) {
                        if (all_args.size() >= expected_arg_prefix.size()) {
                            SEPPIA_TEST_CHECK(all_args.starts_with(expected_arg_prefix));
                            const std::size_t already = all_args.size() - chunk.size();
                            const std::size_t skip = expected_arg_prefix.size() - already;
                            chunk.remove_prefix(std::min(skip, chunk.size()));
                            prefix_stripped = true;
                        } else {
                            chunk = {};
                        }
                    }
                    if (!chunk.empty()) {
                        ++value_deltas;
                        emitted_value_raw_bytes +=
                            count_json_escaped_raw_bytes(chunk, pending_bs, pending_u);
                    }
                }
                if (in_body) {
                    const std::size_t raw_content_fed =
                        fed_body_bytes > 0 && raw_body.starts_with('\n') ? fed_body_bytes - 1u
                                                                         : fed_body_bytes;
                    const std::size_t buffered = raw_content_fed > emitted_value_raw_bytes
                                                     ? raw_content_fed - emitted_value_raw_bytes
                                                     : 0u;
                    max_buffered_bytes = std::max(max_buffered_bytes, buffered);
                }
            }
            std::vector<Delta> tail;
            parser.finish(tail);
            for (const Delta& d : tail) {
                if (d.tool_call.has_value()) {
                    SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.tool_call->arguments));
                    all_args += d.tool_call->arguments;
                }
            }

            SEPPIA_TEST_EQ(all_args, oracle.tool_calls[0].arguments);
            SEPPIA_TEST_CHECK(value_deltas >= std::size_t{50});
            SEPPIA_TEST_CHECK(max_buffered_bytes <= std::size_t{64});
        }
    };

    {
        StreamOptions opts;
        opts.tools = tools;
        const ChatDialect d = make_tag_dialect(ToolFraming::inline_xml);
        const std::string prefix = "<tool_call><function=write_file>\n<parameter=content>";
        const std::string raw_body = "\n" + payload + "\n";
        const std::string suffix =
            "</parameter>\n<parameter=count>\n42\n</parameter>\n"
            "<parameter=note>\n\n</parameter>\n"
            "<parameter=empty_nl>\n\n\n</parameter>\n</function></tool_call>";
        verify_incremental(k_tag_specials, d, prefix, raw_body, suffix, R"({"content":")", opts);

        const std::vector<TokenPiece> truncated = {
            {false, "<tool_call><function=write_file>\n<parameter=content>\n" +
                        payload.substr(0, 512) + "\n</param"},
        };
        const Completion trunc_c =
            assert_chunk_invariance_oracle(k_tag_specials, d, truncated, opts);
        SEPPIA_TEST_EQ(trunc_c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(*trunc_c.finish_reason, "length");
        SEPPIA_TEST_CHECK(!OJson::accept(trunc_c.tool_calls[0].arguments));
        const std::vector<TokenPiece> eos_recovered = {
            {false, "<tool_call><function=write_file>\n<parameter=content>\n" +
                        payload.substr(0, 512) + "\n</param"},
            {true, "<|eos|>"},
        };
        const Completion eos_c =
            assert_chunk_invariance_oracle(k_tag_specials, d, eos_recovered, opts);
        SEPPIA_TEST_EQ(eos_c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(*eos_c.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(OJson::parse(eos_c.tool_calls[0].arguments).at("content").get<std::string>(),
                       payload.substr(0, 512));
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        const std::string prefix =
            "to=tools<|message|><atem:function_calls><atem:invoke name=\"write_file\">"
            "<atem:parameter name=\"content\" string=\"true\">";
        const std::string raw_body = payload;
        const std::string suffix =
            "</atem:parameter>"
            "<atem:parameter name=\"count\" string=\"false\">42</atem:parameter>"
            "<atem:parameter name=\"note\" string=\"true\">\n</atem:parameter>"
            "<atem:parameter name=\"empty_nl\" string=\"true\">\n\n\n</atem:parameter>"
            "</atem:invoke></atem:function_calls><|eom|>";
        verify_incremental(k_recipient_specials_lit_sep, d, prefix, raw_body, suffix,
                           R"({"content":")", StreamOptions{});
    }
}

void test_tag_tool_streaming_adversarial_torture() {
    const OJson tools = OJson::parse(R"([{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                    "overwrite": {"type": "boolean"},
                    "tags": {"type": "array"},
                    "meta": {"type": "object"},
                    "summary": {"type": "string"},
                    "empty": {"type": "string"}
                }
            }
        }
    },{
        "type": "function",
        "function": {
            "name": "audit",
            "description": "Audit",
            "parameters": {
                "type": "object",
                "properties": {
                    "body": {"type": ["string", "null"]},
                    "level": {"enum": ["low", "high"]},
                    "count": {"type": "integer"}
                }
            }
        }
    }])");

    const ChatDialect qwen_d = make_tag_dialect(ToolFraming::inline_xml);
    const ChatDialect atem_d = make_recipient_dialect(ToolFraming::inline_xml, true, false);
    StreamOptions qwen_opts;
    qwen_opts.tools = tools;

    const std::array<SplitMode, 7> exhaustive_modes = {
        SplitMode::fixed_1, SplitMode::fixed_2,  SplitMode::fixed_3, SplitMode::fixed_5,
        SplitMode::fixed_7, SplitMode::fixed_13, SplitMode::seeded_random,
    };

    auto check_all_chunkings = [&](std::span<const std::string_view> specials,
                                   const ChatDialect& dialect,
                                   const std::vector<TokenPiece>& base_pieces,
                                   const StreamOptions& opts,
                                   bool require_valid_utf8 = true) -> Completion {
        constexpr std::string_view k_tmpl = "{{ messages[0].content }}";
        const EncodedStream whole_enc = encode_pieces(specials, k_tmpl, dialect, base_pieces);
        const Completion oracle = run_and_verify_accumulate_parity(whole_enc.fmt, whole_enc.ids, {},
                                                                   opts, require_valid_utf8);
        for (const SplitMode mode : exhaustive_modes) {
            const auto split = split_pieces(base_pieces, mode, 0xA11CE555u);
            const EncodedStream enc = encode_pieces(specials, k_tmpl, dialect, split);
            const Completion got =
                run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, opts, require_valid_utf8);
            SEPPIA_TEST_EQ(got.reasoning_content, oracle.reasoning_content);
            SEPPIA_TEST_EQ(got.content, oracle.content);
            SEPPIA_TEST_EQ(got.tool_calls.size(), oracle.tool_calls.size());
            SEPPIA_TEST_EQ(got.tool_calls[0].arguments, oracle.tool_calls[0].arguments);
            SEPPIA_TEST_CHECK(got.tool_calls == oracle.tool_calls);
            SEPPIA_TEST_CHECK(got.finish_reason == oracle.finish_reason);
        }
        for (const uint32_t seed : {0x11112222u, 0x33334444u, 0x9999AAAAu}) {
            const auto split = split_pieces(base_pieces, SplitMode::seeded_random, seed);
            const EncodedStream enc = encode_pieces(specials, k_tmpl, dialect, split);
            const Completion got =
                run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, opts, require_valid_utf8);
            SEPPIA_TEST_EQ(got.tool_calls.size(), oracle.tool_calls.size());
            SEPPIA_TEST_EQ(got.tool_calls[0].arguments, oracle.tool_calls[0].arguments);
            SEPPIA_TEST_CHECK(got.tool_calls == oracle.tool_calls);
        }
        return oracle;
    };

    {
        const std::string lookalike_body =
            "xml: </para </parameter </parameterx> </parameter > </parameter\n> <parameter> "
            "</func </functionx> </tool_cal </tool_callx> "
            "</atem:param </atem:parameterx> </｜DSML｜param </｜DSML｜parameterx> "
            "cpp: std::vector<std::map<std::string, int>> v; if (a < b && c > d) x<<1; "
            "html: <div class=\"x\"><p>hi</p><span>🚀中文</span></div> <!-- </para> -->";

        struct NewlineCase {
            std::string raw;
            std::string expected;
        };
        const std::vector<NewlineCase> nl_cases = {
            {"", ""},
            {"\n", ""},
            {"\n\n", ""},
            {"\n\n\n", "\n"},
            {"\n\n\n\n", "\n\n"},
            {"\r\n", "\r"},
            {"\nhello\r\n", "hello\r"},
            {"\nline1\n\nline2\n\n", "line1\n\nline2\n"},
            {"no_leading_nl\n", "no_leading_nl"},
            {"\nno_trailing_nl", "no_trailing_nl"},
            {"bare_no_newlines", "bare_no_newlines"},
            {"\n" + lookalike_body + "\n", lookalike_body},
            {"\n" + lookalike_body + "\n\n", lookalike_body + "\n"},
            {"\n" + lookalike_body + "\r\n", lookalike_body + "\r"},
            {"\n" + std::string(1200, 'A') + "🚀\n", std::string(1200, 'A') + "🚀"},
            {"\n" + std::string(1200, 'B') + "\n\n", std::string(1200, 'B') + "\n"},
            {"\n" + std::string(1200, 'C') + "\r\n", std::string(1200, 'C') + "\r"},
        };
        for (const NewlineCase& nc : nl_cases) {
            const std::vector<TokenPiece> q_seq = {
                {false, "<tool_call><function=write_file>\n<parameter=content>" + nc.raw +
                            "</parameter>\n</function></tool_call>"},
                {true, "<|eos|>"},
            };
            const Completion q_c = check_all_chunkings(k_tag_specials, qwen_d, q_seq, qwen_opts);
            SEPPIA_TEST_EQ(q_c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(q_c.tool_calls[0].arguments).at("content").get<std::string>(),
                           nc.expected);

            const std::vector<TokenPiece> a_seq = {
                {false, "to=tools<|message|><atem:function_calls><atem:invoke name=\"write_file\">"
                        "<atem:parameter name=\"content\" string=\"true\">" +
                            nc.raw + "</atem:parameter></atem:invoke></atem:function_calls><|eom|>"},
                {true, "<|eot|>"},
            };
            const Completion a_c =
                check_all_chunkings(k_recipient_specials_lit_sep, atem_d, a_seq, StreamOptions{});
            SEPPIA_TEST_EQ(a_c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(a_c.tool_calls[0].arguments).at("content").get<std::string>(),
                           nc.expected);
        }
    }

    {
        std::string large_str;
        large_str.reserve(2400);
        for (int i = 0; i < 36; ++i) {
            large_str += "seg_" + std::to_string(i) + ": std::vector<int> \"</parameterx>\" \\ "
                         "中文🚀 </｜DSML｜param </para\n";
        }
        const std::string second_str = "summary </parameterx> 日本語🧪 <b>ok</b>";

        const std::vector<TokenPiece> mixed_parallel = {
            {false, "<tool_call><function=write_file>\n"
                    "<parameter=content>\n" +
                        large_str +
                        "\n</parameter>\n"
                        "<parameter=line>\n42\n</parameter>\n"
                        "<parameter=overwrite>\ntrue\n</parameter>\n"
                        "<parameter=tags>\n[\"a\", 1, null]\n</parameter>\n"
                        "<parameter=meta>\n{\"k\":\"v\",\"n\":3}\n</parameter>\n"
                        "<parameter=summary>\n" +
                        second_str +
                        "\n</parameter>\n"
                        "<parameter=empty>\n\n</parameter>\n"
                        "</function>\n"
                        "<function=audit>\n"
                        "<parameter=body>\nnullable_stream_🚀_中文_</para\n</parameter>\n"
                        "<parameter=level>\nhigh\n</parameter>\n"
                        "<parameter=count>\n7\n</parameter>\n"
                        "</function>\n"
                        "<function=write_file>\n"
                        "<parameter=content>\nthird_call_body\n</parameter>\n"
                        "</function></tool_call>"},
            {true, "<|eos|>"},
        };
        const Completion mp = check_all_chunkings(k_tag_specials, qwen_d, mixed_parallel, qwen_opts);
        SEPPIA_TEST_EQ(mp.tool_calls.size(), std::size_t{3});
        const OJson a0 = OJson::parse(mp.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(a0.at("content").get<std::string>(), large_str);
        SEPPIA_TEST_EQ(a0.at("line").get<int>(), 42);
        SEPPIA_TEST_EQ(a0.at("overwrite").get<bool>(), true);
        SEPPIA_TEST_EQ(a0.at("tags").dump(), R"(["a",1,null])");
        SEPPIA_TEST_EQ(a0.at("meta").at("n").get<int>(), 3);
        SEPPIA_TEST_EQ(a0.at("summary").get<std::string>(), second_str);
        SEPPIA_TEST_EQ(a0.at("empty").get<std::string>(), "");
        const OJson a1 = OJson::parse(mp.tool_calls[1].arguments);
        SEPPIA_TEST_EQ(a1.at("body").get<std::string>(), "nullable_stream_🚀_中文_</para");
        SEPPIA_TEST_EQ(a1.at("level").get<std::string>(), "high");
        SEPPIA_TEST_EQ(a1.at("count").get<int>(), 7);
        const OJson a2 = OJson::parse(mp.tool_calls[2].arguments);
        SEPPIA_TEST_EQ(a2.at("content").get<std::string>(), "third_call_body");

        StreamOptions single_opts = qwen_opts;
        single_opts.parallel_tool_calls = false;
        const Completion single_c =
            check_all_chunkings(k_tag_specials, qwen_d, mixed_parallel, single_opts);
        SEPPIA_TEST_EQ(single_c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(single_c.tool_calls[0].arguments, mp.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(*single_c.finish_reason, "tool_calls");

        const std::string body_prefix = "<tool_call><function=write_file>\n<parameter=content>";
        const std::string raw_body = "\n" + large_str + "\n";
        const std::string body_suffix = "</parameter>\n</function></tool_call>";
        std::vector<TokenPiece> byte_pieces;
        byte_pieces.push_back({false, body_prefix});
        const std::size_t b_start = byte_pieces.size();
        for (const char ch : raw_body) byte_pieces.push_back({false, std::string(1, ch)});
        const std::size_t b_end = byte_pieces.size();
        byte_pieces.push_back({false, body_suffix});
        byte_pieces.push_back({true, "<|eos|>"});

        const EncodedStream enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d, byte_pieces);
        StreamOptions s_opts = qwen_opts;
        s_opts.accumulate = false;
        s_opts.next_call_id = [] { return std::string("call_0"); };
        StreamParser sp = enc.fmt.parser({}, std::move(s_opts));
        std::string streamed_json;
        std::size_t body_deltas = 0;
        std::size_t fed_raw = 0;
        std::size_t emitted_raw = 0;
        std::size_t max_buf = 0;
        bool stripped = false;
        bool pending_bs = false;
        int pending_u = 0;
        const std::string expected_prefix = R"({"content":")";
        for (std::size_t i = 0; i < enc.ids.size(); ++i) {
            const bool in_body = i >= b_start && i < b_end;
            if (in_body) fed_raw += byte_pieces[i].bytes.size();
            std::vector<Delta> ds;
            sp.feed(enc.ids[i], ds);
            for (const Delta& d : ds) {
                if (!d.tool_call.has_value()) continue;
                SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.tool_call->arguments));
                streamed_json += d.tool_call->arguments;
                if (!in_body || d.tool_call->arguments.empty()) continue;
                std::string_view ch = d.tool_call->arguments;
                if (!stripped) {
                    if (streamed_json.size() >= expected_prefix.size()) {
                        const std::size_t already = streamed_json.size() - ch.size();
                        ch.remove_prefix(std::min(expected_prefix.size() - already, ch.size()));
                        stripped = true;
                    } else {
                        ch = {};
                    }
                }
                if (!ch.empty()) {
                    ++body_deltas;
                    emitted_raw += count_json_escaped_raw_bytes(ch, pending_bs, pending_u);
                }
            }
            if (in_body) {
                const std::size_t eff_fed = fed_raw > 0 ? fed_raw - 1u : 0u;
                const std::size_t buf = eff_fed > emitted_raw ? eff_fed - emitted_raw : 0u;
                max_buf = std::max(max_buf, buf);
            }
        }
        std::vector<Delta> fin;
        sp.finish(fin);
        for (const Delta& d : fin) {
            if (d.tool_call.has_value()) {
                SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.tool_call->arguments));
                streamed_json += d.tool_call->arguments;
            }
        }
        SEPPIA_TEST_EQ(OJson::parse(streamed_json).at("content").get<std::string>(), large_str);
        SEPPIA_TEST_CHECK(body_deltas >= std::size_t{50});
        SEPPIA_TEST_CHECK(max_buf <= std::size_t{20});
    }

    {
        const std::string target =
            "<tool_call><function=write_file>\n<parameter=content>\n" + std::string(30, 'z') +
            "中🚀\n</parameter>\n</function></tool_call>";
        const EncodedStream base_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d,
                          {{false, target}, {true, "<|eos|>"}});
        const Completion oracle =
            run_and_verify_accumulate_parity(base_enc.fmt, base_enc.ids, {}, qwen_opts);
        for (std::size_t cut = 1; cut < target.size(); ++cut) {
            const std::vector<TokenPiece> two = {
                {false, target.substr(0, cut)},
                {false, target.substr(cut)},
                {true, "<|eos|>"},
            };
            const EncodedStream enc =
                encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d, two);
            const Completion got =
                run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, qwen_opts);
            SEPPIA_TEST_EQ(got.tool_calls.size(), oracle.tool_calls.size());
            SEPPIA_TEST_EQ(got.tool_calls[0].arguments, oracle.tool_calls[0].arguments);
            SEPPIA_TEST_CHECK(got.tool_calls == oracle.tool_calls);
        }
    }

    {
        std::string ctrl_and_edge;
        for (int b = 0; b < 0x20; ++b) ctrl_and_edge.push_back(static_cast<char>(b));
        ctrl_and_edge += R"("'\'\/)";
        ctrl_and_edge += "\xED\x9F\xBF\xEE\x80\x80\xEF\xBF\xBF\xF0\x90\x80\x80\xF4\x8F\xBF\xBF";
        const std::vector<TokenPiece> ctrl_seq = {
            {false, "<tool_call><function=write_file>\n<parameter=content>\n" + ctrl_and_edge +
                        "\n</parameter>\n</function></tool_call>"},
            {true, "<|eos|>"},
        };
        const Completion ctrl_c = check_all_chunkings(k_tag_specials, qwen_d, ctrl_seq, qwen_opts);
        SEPPIA_TEST_EQ(ctrl_c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(
            OJson::parse(ctrl_c.tool_calls[0].arguments).at("content").get<std::string>(),
            ctrl_and_edge);
    }

    {
        const std::string bad_utf8 =
            std::string("pre_") + "\xC0\xAF" + "_" + "\xE0\x80\xAF" + "_" + "\xED\xA0\x80" + "_" +
            "\x80\x80\x80\x80\x80" + "_" + "\xF0\x9F" + "_post";
        const std::vector<TokenPiece> bad_seq = {
            {false, "<tool_call><function=write_file>\n<parameter=content>\n" + bad_utf8 +
                        "\n</parameter>\n</function></tool_call>"},
            {true, "<|eos|>"},
        };
        const auto split = split_pieces(bad_seq, SplitMode::fixed_1);
        const EncodedStream enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d, split);
        const Completion c =
            run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, qwen_opts, true);
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
        const std::string val =
            OJson::parse(c.tool_calls[0].arguments).at("content").get<std::string>();
        SEPPIA_TEST_CHECK(unicode::is_valid_utf8(val));
        SEPPIA_TEST_CHECK(val.starts_with("pre_"));
        SEPPIA_TEST_CHECK(val.ends_with("_post"));
        SEPPIA_TEST_CHECK(val.find("\xEF\xBF\xBD") != std::string::npos);
    }

    {
        const std::vector<std::string> eof_cases = {
            "<tool_call><func",
            "<tool_call><function=write_",
            "<tool_call><function=write_file><parameter=con",
            "<tool_call><function=write_file><parameter=content>",
            "<tool_call><function=write_file><parameter=content>\n",
            "<tool_call><function=write_file><parameter=content>\npartial_body\\",
            "<tool_call><function=write_file><parameter=content>\n" + std::string(80, 'k') +
                "\xF0\x9F",
            "<tool_call><function=write_file><parameter=content>\n" + std::string(80, 'm') +
                "\n</",
            "<tool_call><function=write_file><parameter=content>\n" + std::string(80, 'm') +
                "\n</parameter",
        };
        for (const std::string& raw : eof_cases) {
            const auto split = split_pieces({{false, raw}}, SplitMode::fixed_1);
            const EncodedStream enc =
                encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d, split);
            const Completion c =
                run_and_verify_accumulate_parity(enc.fmt, enc.ids, {}, qwen_opts, true);
            SEPPIA_TEST_EQ(*c.finish_reason, "length");
            for (const ToolCall& tc : c.tool_calls) {
                SEPPIA_TEST_CHECK(unicode::is_valid_utf8(tc.arguments));
                SEPPIA_TEST_CHECK(!OJson::accept(tc.arguments));
            }
            auto split_eos = split_pieces({{false, raw}, {true, "<|eos|>"}}, SplitMode::fixed_1);
            const EncodedStream enc_eos =
                encode_pieces(k_tag_specials, "{{ messages[0].content }}", qwen_d, split_eos);
            const Completion c_eos =
                run_and_verify_accumulate_parity(enc_eos.fmt, enc_eos.ids, {}, qwen_opts, true);
            for (const ToolCall& tc : c_eos.tool_calls) {
                const OJson parsed = OJson::parse(tc.arguments);
                SEPPIA_TEST_CHECK(parsed.is_object());
            }
        }
    }
}

void test_shared_chat_format_and_grammar_16_thread_tsan() {
    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}{{ m.role }}:{{ m.content }}\n{%- endfor -%}";
    const ChatFormat fmt_hdr = test::make_chat_format(
        k_header_specials, k_tmpl, make_header_dialect(ToolFraming::structured_channel));
    const ChatFormat fmt_tag =
        test::make_chat_format(k_tag_specials, k_tmpl, make_tag_dialect(ToolFraming::inline_xml));
    const ChatFormat fmt_rec = test::make_chat_format(
        k_recipient_specials_lit_sep, k_tmpl,
        make_recipient_dialect(ToolFraming::inline_xml, true, false));

    GrammarCache engine(fmt_rec);

    const std::vector<int32_t> hdr_ids = fmt_hdr.tokenizer().encode(
        "<|msg|><|think|>t<|end|><|msg|><|text|>中文🚀<|end|><|msg|>f<|tool|>"
        "{\"name\":\"f\",\"args\":{\"k\":1}}<|end|><|eos|>",
        true);
    const std::vector<int32_t> tag_ids = fmt_tag.tokenizer().encode(
        "<think>t</think>\n中文🚀<tool_call><function=f><parameter=k>1</parameter></function>"
        "</tool_call><|eos|>",
        true);
    const OJson stream_tools = OJson::parse(
        R"([{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"content":{"type":"string"},"n":{"type":"integer"}}}}}])");
    const std::string stream_body =
        "line0 </parameterx> std::vector<int> 中文🚀\nline1 \"quoted\" \\\\ </para";
    const std::vector<int32_t> tag_stream_ids = fmt_tag.tokenizer().encode(
        "<tool_call><function=write_file>\n<parameter=content>\n" + stream_body +
            "\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function></tool_call><|eos|>",
        true);
    const std::vector<int32_t> atem_stream_ids = fmt_rec.tokenizer().encode(
        "to=tools<|message|><atem:function_calls><atem:invoke name=\"write_file\">"
        "<atem:parameter name=\"content\" string=\"true\">" +
            stream_body +
            "</atem:parameter><atem:parameter name=\"n\" string=\"false\">7</atem:parameter>"
            "</atem:invoke></atem:function_calls><|eom|><|eot|>",
        true);
    const std::vector<int32_t> rec_ids = fmt_rec.tokenizer().encode(
        "to=self<|message|>思考 to=tools<|message|><atem:function_calls>"
        "<atem:invoke name=\"f\"><atem:parameter name=\"k\" string=\"false\">1</atem:parameter>"
        "</atem:invoke></atem:function_calls> to=user<|message|>中文🚀<|eot|>",
        true);

    const std::array<ResponseFormat, 2> schemas = {
        ResponseFormat{ResponseFormatKind::json_schema,
                       R"({"type":"object","properties":{"id":{"type":"integer"},"meta":{"type":"object","properties":{}}},"required":["id","meta"]})",
                       true},
        ResponseFormat{ResponseFormatKind::json_object, "", false},
    };

    constexpr int k_threads = 16;
    constexpr int k_iters = 16;
    std::barrier sync_gate(k_threads);
    std::atomic<int> failures{0};

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int tid = 0; tid < k_threads; ++tid) {
        workers.emplace_back([&, tid] {
            bool arrived = false;
            try {
                sync_gate.arrive_and_wait();
                arrived = true;
                for (int i = 0; i < k_iters; ++i) {
                    const int slot = (tid + i) % 3;
                    const OJson msgs = OJson::array(
                        {{{"role", "user"}, {"content", "q_" + std::to_string((tid + i) % 4)}}});
                    if (slot == 0) {
                        const auto r = fmt_hdr.render(msgs, nullptr, ChatOptions{});
                        if (r.ids.empty()) failures.fetch_add(1, std::memory_order_relaxed);
                        const auto spec = fmt_hdr.grammar_spec();
                        const auto stops = fmt_hdr.stop_ids();
                        if (stops.empty() || spec.framing != ChatFraming::structured_header) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        const Completion c = fmt_hdr.parse(hdr_ids);
                        if (c.content != "中文🚀" || c.tool_calls.size() != 1) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (slot == 1) {
                        const auto r = fmt_tag.render(msgs, nullptr, ChatOptions{});
                        if (r.ids.empty()) failures.fetch_add(1, std::memory_order_relaxed);
                        const Completion c = fmt_tag.parse(tag_ids);
                        if (c.content != "中文🚀" || c.tool_calls.size() != 1) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        StreamOptions s_opts;
                        s_opts.tools = stream_tools;
                        StreamParser sp = fmt_tag.parser({}, std::move(s_opts));
                        std::vector<Delta> s_deltas;
                        for (const int32_t id : tag_stream_ids) sp.feed(id, s_deltas);
                        sp.finish(s_deltas);
                        const Completion sc = sp.result();
                        if (sc.tool_calls.size() != 1 ||
                            OJson::parse(sc.tool_calls[0].arguments).at("content").get<std::string>() !=
                                stream_body) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        StreamParser ap = fmt_rec.parser({}, StreamOptions{});
                        std::vector<Delta> a_deltas;
                        for (const int32_t id : atem_stream_ids) ap.feed(id, a_deltas);
                        ap.finish(a_deltas);
                        const Completion ac = ap.result();
                        if (ac.tool_calls.size() != 1 ||
                            OJson::parse(ac.tool_calls[0].arguments).at("content").get<std::string>() !=
                                stream_body) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        const auto r = fmt_rec.render(msgs, nullptr, ChatOptions{});
                        if (r.ids.empty()) failures.fetch_add(1, std::memory_order_relaxed);
                        StreamOptions opts;
                        if ((i & 1) == 0) opts.next_call_id = {};
                        StreamParser p = fmt_rec.parser({}, std::move(opts));
                        std::vector<Delta> deltas;
                        for (const int32_t id : rec_ids) p.feed(id, deltas);
                        p.finish(deltas);
                        const Completion c = p.result();
                        if (c.content != "中文🚀" || c.tool_calls.size() != 1 ||
                            c.tool_calls[0].id.empty()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }

                        auto gc = engine.create_constraint(schemas[static_cast<std::size_t>(i & 1)],
                                                           {});
                        if (!gc || gc->is_active()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            const int mark = gc->checkpoint();
                            for (const int32_t id :
                                 fmt_rec.tokenizer().encode("to=self<|message|>plan to=user<|message|>",
                                                            true)) {
                                if (!gc->try_accept(id)) {
                                    failures.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (!gc->is_active()) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                            }
                            const std::string payload =
                                (i & 1) == 0 ? R"({"id":1,"meta":{"k":"v"}}<|eom|><|eot|>)"
                                             : R"({"k":"v"}<|eom|><|eot|>)";
                            for (const int32_t id : fmt_rec.tokenizer().encode(payload, true)) {
                                if (!gc->try_accept(id)) {
                                    failures.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            gc->rollback_to(mark);
                            if (gc->is_active()) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            } catch (const std::exception&) {
                if (!arrived) sync_gate.arrive_and_drop();
                failures.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                if (!arrived) sync_gate.arrive_and_drop();
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : workers) th.join();
    SEPPIA_TEST_EQ(failures.load(), 0);
}

void test_lock1_synthetic_inline_xml_special_tokens_all_schemas() {
    const auto make_tools_for_schema = [](int schema_kind) -> OJson {
        if (schema_kind == 3) return OJson();
        OJson param_type;
        if (schema_kind == 0) {
            param_type = OJson{{"type", "string"}};
        } else if (schema_kind == 1) {
            param_type = OJson{{"type", "object"}};
        } else {
            param_type = OJson{{"type", OJson::array({"string", "integer"})}};
        }
        return OJson::array({
            OJson{{"type", "function"},
                  {"function",
                   {{"name", "emit"},
                    {"parameters",
                     {{"type", "object"},
                      {"properties", {{"payload", std::move(param_type)}}}}}}}},
            OJson{{"type", "function"},
                  {"function",
                   {{"name", "bash"},
                    {"parameters",
                     {{"type", "object"}, {"properties", {{"cmd", {{"type", "string"}}}}}}}}}},
        });
    };

    constexpr std::array<std::string_view, 9> k_hdr_xml_specials = {
        "<|msg|>", "<|end|>", "<|text|>", "<|think|>", "<|tool|>",
        "<|eos|>", "[CALL_ID]", "[ARGS]", "<|im_start|>",
    };
    constexpr std::array<std::string_view, 10> k_tag_xml_specials = {
        "<|eos|>", "<|end|>", "<|im_start|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    };
    constexpr std::array<std::string_view, 9> k_rec_xml_specials = {
        "<|eot|>", "<|eom|>", "<|message|>", "<atem:function_calls>", "</atem:function_calls>",
        "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]", "<|im_start|>",
    };

    const ChatDialect d_hdr = make_header_dialect(ToolFraming::inline_xml);
    ChatDialect d_tag = make_tag_dialect(ToolFraming::inline_xml);
    d_tag.turn_close = "<|end|>";
    const ChatDialect d_rec = make_recipient_dialect(ToolFraming::inline_xml, true, false);

    for (int schema_kind = 0; schema_kind < 4; ++schema_kind) {
        StreamOptions opts;
        opts.tools = make_tools_for_schema(schema_kind);

        {
            std::vector<TokenPiece> seq = {
                {true, "<|msg|>"},
                {false, "emit"},
                {true, "<|tool|>"},
                {false, "<function=emit>\n<parameter=payload>\n"},
            };
            if (schema_kind == 1) {
                seq.push_back({false, R"({"s":"a\\b \"<tool_call> is a tag </tool_call> )"});
                seq.push_back({true, "<|im_start|>"});
                seq.push_back({false, R"( \\ end\"","n":1})"});
            } else {
                seq.push_back({false, "pre <tool_call> is a tag </tool_call> "});
                seq.push_back({true, "<|im_start|>"});
                seq.push_back({false, " post"});
            }
            seq.push_back({false, "\n</parameter>\n</function>"});
            seq.push_back({true, "<|end|>"});
            seq.push_back({true, "<|eos|>"});

            const Completion c = assert_chunk_invariance_oracle(
                k_hdr_xml_specials, d_hdr, seq, opts, 0x101u + static_cast<uint32_t>(schema_kind));
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "emit");
            SEPPIA_TEST_CHECK(c.tool_calls[0].arguments.find("<|im_start|>") == std::string::npos);
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            if (schema_kind == 1) {
                SEPPIA_TEST_CHECK(args.at("payload").at("s").get<std::string>().find(
                                      "<tool_call> is a tag </tool_call>") != std::string::npos);
            } else {
                SEPPIA_TEST_EQ(args.at("payload").get<std::string>(),
                               "pre <tool_call> is a tag </tool_call>  post");
            }

            for (const std::vector<TokenPiece>& boundary_seq : std::array<std::vector<TokenPiece>, 3>{
                     std::vector<TokenPiece>{
                         {true, "<|msg|>"},
                         {false, "emit"},
                         {true, "<|tool|>"},
                         {false, "<function=emit>\n<parameter=payload>\n"},
                         {false, schema_kind == 1 ? R"({"a":1})" : "cut"},
                         {true, "<|text|>"},
                         {false, "Direct channel ok"},
                         {true, "<|end|>"},
                         {true, "<|eos|>"},
                     },
                     std::vector<TokenPiece>{
                         {true, "<|msg|>"},
                         {false, "emit"},
                         {true, "<|tool|>"},
                         {false, "<function=emit>\n<parameter=payload>\n"},
                         {false, schema_kind == 1 ? R"({"a":1})" : "cut"},
                         {true, "<|msg|>"},
                         {true, "<|text|>"},
                         {false, "Turn open ok"},
                         {true, "<|end|>"},
                         {true, "<|eos|>"},
                     },
                     std::vector<TokenPiece>{
                         {true, "<|msg|>"},
                         {false, "emit"},
                         {true, "<|tool|>"},
                         {false, "<function=emit>\n<parameter=payload>\n"},
                         {false, schema_kind == 1 ? R"({"a":1})" : "cut"},
                         {true, "<|end|>"},
                         {true, "<|msg|>"},
                         {true, "<|text|>"},
                         {false, "Turn close ok"},
                         {true, "<|end|>"},
                         {true, "<|eos|>"},
                     },
                 }) {
                const Completion cb = assert_chunk_invariance_oracle(
                    k_hdr_xml_specials, d_hdr, boundary_seq, opts,
                    0x150u + static_cast<uint32_t>(schema_kind));
                SEPPIA_TEST_EQ(cb.tool_calls.size(), std::size_t{1});
                SEPPIA_TEST_EQ(cb.tool_calls[0].name, "emit");
                SEPPIA_TEST_CHECK(cb.content.ends_with("ok"));
            }
        }

        {
            const std::vector<TokenPiece> tag_literal = {
                {true, "<tool_call>"},
                {false, "<function=emit>\n<parameter=payload>\n"},
                {false, schema_kind == 1 ? R"({"s":"a\\b )" : "pre "},
                {true, "<tool_call>"},
                {false, " is a tag "},
                {true, "</tool_call>"},
                {false, " kept "},
                {true, "<tool_call>"},
                {false, "<function=   > "},
                {true, "<think>"},
                {false, "x"},
                {true, "</think>"},
                {true, "<|im_start|>"},
                {false, schema_kind == 1 ? R"( \\ end"})" : " post"},
                {false, "\n</parameter>\n</function>\n"},
                {true, "</tool_call>"},
                {true, "<|eos|>"},
            };
            const Completion c = assert_chunk_invariance_oracle(
                k_tag_xml_specials, d_tag, tag_literal, opts,
                0x201u + static_cast<uint32_t>(schema_kind));
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "emit");
            SEPPIA_TEST_CHECK(c.tool_calls[0].arguments.find("<|im_start|>") == std::string::npos);
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            const std::string expect_sub =
                "<tool_call> is a tag </tool_call> kept <tool_call><function=   > <think>x</think>";
            if (schema_kind == 1) {
                SEPPIA_TEST_CHECK(args.at("payload").at("s").get<std::string>().find(expect_sub) !=
                                  std::string::npos);
            } else {
                SEPPIA_TEST_EQ(args.at("payload").get<std::string>(),
                               "pre " + expect_sub + " post");
            }

            const std::vector<TokenPiece> tag_recover = {
                {true, "<tool_call>"},
                {false, "<function=emit>\n<parameter=payload>\n"},
                {false, schema_kind == 1 ? R"({"a":1})" : "partial"},
                {true, "<tool_call>"},
                {false, "<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n"},
                {true, "</tool_call>"},
                {true, "<|eos|>"},
            };
            const Completion cr = assert_chunk_invariance_oracle(
                k_tag_xml_specials, d_tag, tag_recover, opts,
                0x301u + static_cast<uint32_t>(schema_kind));
            SEPPIA_TEST_EQ(cr.tool_calls.size(), std::size_t{2});
            SEPPIA_TEST_EQ(cr.tool_calls[0].name, "emit");
            SEPPIA_TEST_EQ(cr.tool_calls[1].name, "bash");
            SEPPIA_TEST_EQ(OJson::parse(cr.tool_calls[1].arguments).at("cmd").get<std::string>(),
                           "ls");
        }

        {
            std::string param_open = "<atem:parameter name=\"payload\"";
            if (schema_kind == 0) param_open += " string=\"true\"";
            else if (schema_kind == 1) param_open += " string=\"false\"";
            param_open += ">";
            std::vector<TokenPiece> rec_seq = {
                {false, "to=tools"},
                {true, "<|message|>"},
                {true, "<atem:function_calls>"},
                {false, "<atem:invoke name=\"emit\">" + param_open},
                {false, schema_kind == 1 ? R"({"s":"a\\b )" : "pre "},
                {true, "<atem:function_calls>"},
                {false, " is a tag "},
                {true, "</atem:function_calls>"},
                {false, " kept "},
                {true, "<|message|>"},
                {true, "<|im_start|>"},
                {false, schema_kind == 1 ? R"( \\ end"})" : " post"},
                {false, "</atem:parameter></atem:invoke>"},
                {true, "</atem:function_calls>"},
                {true, "<|eom|>"},
                {true, "<|eot|>"},
            };
            const Completion c = assert_chunk_invariance_oracle(
                k_rec_xml_specials, d_rec, rec_seq, opts,
                0x401u + static_cast<uint32_t>(schema_kind));
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "emit");
            SEPPIA_TEST_CHECK(c.tool_calls[0].arguments.find("<|im_start|>") == std::string::npos);
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            const std::string expect_sub =
                "<atem:function_calls> is a tag </atem:function_calls> kept <|message|>";
            if (schema_kind == 1) {
                SEPPIA_TEST_CHECK(args.at("payload").at("s").get<std::string>().find(expect_sub) !=
                                  std::string::npos);
            } else {
                SEPPIA_TEST_EQ(args.at("payload").get<std::string>(),
                               "pre " + expect_sub + " post");
            }

            const std::vector<TokenPiece> rec_trunc = {
                {false, "to=tools"},
                {true, "<|message|>"},
                {true, "<atem:function_calls>"},
                {false, "<atem:invoke name=\"emit\">" + param_open +
                            (schema_kind == 1 ? R"({"ok":true})" : "trunc")},
                {true, "</atem:function_calls>"},
                {true, "<|eom|>"},
                {false, "to=user"},
                {true, "<|message|>"},
                {false, "After trunc"},
                {true, "<|eom|>"},
                {true, "<|eot|>"},
            };
            const Completion crt = assert_chunk_invariance_oracle(
                k_rec_xml_specials, d_rec, rec_trunc, opts,
                0x451u + static_cast<uint32_t>(schema_kind));
            SEPPIA_TEST_EQ(crt.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(crt.tool_calls[0].name, "emit");
            SEPPIA_TEST_EQ(crt.content, "After trunc");
            const OJson trunc_args = OJson::parse(crt.tool_calls[0].arguments);
            if (schema_kind == 1) {
                SEPPIA_TEST_EQ(trunc_args.at("payload").at("ok").get<bool>(), true);
            } else {
                SEPPIA_TEST_EQ(trunc_args.at("payload").get<std::string>(), "trunc");
            }
        }
    }

    {
        const ChatDialect d_tag_tok = make_tag_dialect(ToolFraming::control_token_json);
        const std::vector<TokenPiece> tok_embedded = {
            {true, "[TOOL_CALLS]"},
            {false, "write"},
            {true, "[ARGS]"},
            {false, R"({"body":"a )"},
            {true, "[TOOL_CALLS]"},
            {false, " "},
            {true, "<think>"},
            {false, " "},
            {true, "</think>"},
            {false, " "},
            {true, "[ARGS]"},
            {false, " "},
            {true, "[CALL_ID]"},
            {false, R"( b"})"},
            {true, "<|eos|>"},
        };
        const Completion ct = assert_chunk_invariance_oracle(
            k_tag_specials, d_tag_tok, tok_embedded, {}, 0x499u);
        SEPPIA_TEST_EQ(ct.content, "");
        SEPPIA_TEST_EQ(ct.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ct.tool_calls[0].name, "write");
        SEPPIA_TEST_EQ(OJson::parse(ct.tool_calls[0].arguments).at("body").get<std::string>(),
                       "a [TOOL_CALLS] <think> </think> [ARGS] [CALL_ID] b");
    }
}

void test_lock2_unterminated_tool_recovery_3x3_matrix() {
    constexpr std::string_view k_recovered_reply = R"(Recovered "}, ", ": "] ok)";
    constexpr std::array<std::string_view, 9> k_tag_turn_specials = {
        "<|eos|>", "<|end|>", "<think>", "</think>", "<tool_call>",
        "</tool_call>", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    };

    for (const ToolFraming tf : {ToolFraming::structured_channel, ToolFraming::inline_xml,
                                 ToolFraming::control_token_json}) {
        {
            const ChatDialect d = make_header_dialect(tf);
            const auto build_header_seq = [&](bool include_end_before_msg) {
                std::vector<TokenPiece> seq = {
                    {true, "<|msg|>"},
                    {false, "write"},
                    {true, "<|tool|>"},
                };
                if (tf == ToolFraming::structured_channel) {
                    seq.push_back({false, R"({"name":"write","args":{"body":"unterminated)"});
                } else if (tf == ToolFraming::inline_xml) {
                    seq.push_back({false, "<function=write>\n<parameter=body>\nunterminated"});
                } else {
                    seq.push_back({false, "write"});
                    seq.push_back({true, "[ARGS]"});
                    seq.push_back({false, R"({"body":"unterminated)"});
                }
                if (include_end_before_msg) seq.push_back({true, "<|end|>"});
                seq.push_back({true, "<|msg|>"});
                seq.push_back({true, "<|text|>"});
                seq.push_back({false, std::string(k_recovered_reply)});
                seq.push_back({true, "<|end|>"});
                seq.push_back({true, "<|msg|>"});
                seq.push_back({true, "<|think|>"});
                seq.push_back({false, "next thought"});
                seq.push_back({true, "<|end|>"});
                seq.push_back({true, "<|msg|>"});
                seq.push_back({false, "ping"});
                seq.push_back({true, "<|tool|>"});
                if (tf == ToolFraming::structured_channel) {
                    seq.push_back({false, R"({"name":"ping","args":{"ok":true}})"});
                } else if (tf == ToolFraming::inline_xml) {
                    seq.push_back({false, "<function=ping><parameter=ok>true</parameter></function>"});
                } else {
                    seq.push_back({false, "ping"});
                    seq.push_back({true, "[ARGS]"});
                    seq.push_back({false, R"({"ok":true})"});
                }
                seq.push_back({true, "<|end|>"});
                seq.push_back({true, "<|eos|>"});
                return seq;
            };

            for (const bool with_end : {true, false}) {
                const Completion c = assert_chunk_invariance_oracle(
                    k_header_specials, d, build_header_seq(with_end), {},
                    0x2201u + static_cast<uint32_t>(tf) * 2u + (with_end ? 1u : 0u));
                SEPPIA_TEST_EQ(c.content, k_recovered_reply);
                SEPPIA_TEST_EQ(c.reasoning_content, "next thought");
                SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
                SEPPIA_TEST_EQ(c.tool_calls[0].name, "write");
                SEPPIA_TEST_EQ(c.tool_calls[1].name, "ping");
                SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[1].arguments).at("ok").get<bool>(), true);
                SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
            }

            if (tf == ToolFraming::inline_xml) {
                const std::vector<TokenPiece> direct_switch = {
                    {true, "<|msg|>"},
                    {false, "write"},
                    {true, "<|tool|>"},
                    {false, "<function=write>\n<parameter=body>\nmid_param_cut"},
                    {true, "<|text|>"},
                    {false, std::string(k_recovered_reply)},
                    {true, "<|end|>"},
                    {true, "<|eos|>"},
                };
                const Completion cd =
                    assert_chunk_invariance_oracle(k_header_specials, d, direct_switch, {}, 0x2299u);
                SEPPIA_TEST_EQ(cd.content, k_recovered_reply);
                SEPPIA_TEST_EQ(cd.tool_calls.size(), std::size_t{1});
                SEPPIA_TEST_EQ(cd.tool_calls[0].name, "write");
            }
        }

        {
            ChatDialect d = make_tag_dialect(tf);
            d.turn_close = "<|end|>";
            std::vector<TokenPiece> seq;
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({true, "<tool_call>"});
                seq.push_back({false, R"({"name":"write","args":{"body":"unterminated)"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({true, "<tool_call>"});
                seq.push_back({false, "<function=write>\n<parameter=body>\nunterminated"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "write"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"body":"unterminated)"});
            }
            seq.push_back({true, "<|end|>"});
            seq.push_back({false, std::string(k_recovered_reply)});
            seq.push_back({true, "<think>"});
            seq.push_back({false, "after thought"});
            seq.push_back({true, "</think>"});
            seq.push_back({false, "\n"});
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({true, "<tool_call>"});
                seq.push_back({false, R"({"name":"ping","args":{"ok":true}})"});
                seq.push_back({true, "</tool_call>"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back({true, "<tool_call>"});
                seq.push_back({false, "<function=ping><parameter=ok>true</parameter></function>"});
                seq.push_back({true, "</tool_call>"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "ping"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"ok":true})"});
            }
            seq.push_back({true, "<|eos|>"});

            const Completion c = assert_chunk_invariance_oracle(
                k_tag_turn_specials, d, seq, {}, 0x2301u + static_cast<uint32_t>(tf));
            SEPPIA_TEST_EQ(c.content, k_recovered_reply);
            SEPPIA_TEST_EQ(c.reasoning_content, "after thought");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "write");
            SEPPIA_TEST_EQ(c.tool_calls[1].name, "ping");
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[1].arguments).at("ok").get<bool>(), true);
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
        }

        {
            const ChatDialect d = make_recipient_dialect(tf, true, false);
            std::vector<TokenPiece> seq = {{false, "to=tools<|message|>"}};
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, R"({"name":"write","args":{"body":"unterminated)"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back(
                    {false, "<atem:function_calls><atem:invoke name=\"write\">"
                            "<atem:parameter name=\"body\" string=\"true\">unterminated"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "write"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"body":"unterminated)"});
            }
            seq.push_back({true, "<|eom|>"});
            seq.push_back({false, "to=user<|message|>" + std::string(k_recovered_reply)});
            seq.push_back({true, "<|eom|>"});
            seq.push_back({false, "to=self<|message|>recip thought"});
            seq.push_back({true, "<|eom|>"});
            seq.push_back({false, "to=tools<|message|>"});
            if (tf == ToolFraming::structured_channel) {
                seq.push_back({false, R"({"name":"ping","args":{"ok":true}})"});
            } else if (tf == ToolFraming::inline_xml) {
                seq.push_back(
                    {false, "<atem:function_calls><atem:invoke name=\"ping\">"
                            "<atem:parameter name=\"ok\" string=\"false\">true</atem:parameter>"
                            "</atem:invoke></atem:function_calls>"});
            } else {
                seq.push_back({true, "[TOOL_CALLS]"});
                seq.push_back({false, "ping"});
                seq.push_back({true, "[ARGS]"});
                seq.push_back({false, R"({"ok":true})"});
            }
            seq.push_back({true, "<|eom|>"});
            seq.push_back({true, "<|eot|>"});

            const Completion c = assert_chunk_invariance_oracle(
                k_recipient_specials_lit_sep, d, seq, {}, 0x2401u + static_cast<uint32_t>(tf));
            SEPPIA_TEST_EQ(c.content, k_recovered_reply);
            SEPPIA_TEST_EQ(c.reasoning_content, "recip thought");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "write");
            SEPPIA_TEST_EQ(c.tool_calls[1].name, "ping");
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[1].arguments).at("ok").get<bool>(), true);
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
        }
    }
}

void test_lock3_bounded_streaming_lag_and_lookahead_cap() {
    const auto delta_bytes = [](const std::vector<Delta>& deltas) -> std::size_t {
        std::size_t total = 0;
        for (const Delta& d : deltas) {
            total += d.content.size() + d.reasoning_content.size();
            if (d.tool_call.has_value()) total += d.tool_call->arguments.size();
        }
        return total;
    };

    const OJson tools = OJson::parse(
        R"([{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"content":{"type":"string"}}}}}])");

    {
        ChatDialect d = make_tag_dialect(ToolFraming::inline_xml);
        d.turn_close = "<|end|>";
        constexpr std::array<std::string_view, 9> k_specials = {
            "<|eos|>", "<|end|>", "<think>", "</think>", "<tool_call>",
            "</tool_call>", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
        };

        std::vector<TokenPiece> pieces = {
            {true, "<tool_call>"},
            {false, "<function=write_file>\n<parameter=content>\n"},
        };
        std::string expected_body;
        expected_body.reserve(60000u);
        for (int i = 0; i < 650; ++i) {
            const std::string line =
                "line_" + std::to_string(i) + "_payload_0123456789_abcdef_literal_<|end|>_";
            pieces.push_back({false, line});
            expected_body += line;
            if ((i & 3) == 0) {
                pieces.push_back({true, "<tool_call>"});
                pieces.push_back({false, " is text "});
                expected_body += "<tool_call> is text ";
            } else if ((i & 3) == 1) {
                pieces.push_back({true, "</tool_call>"});
                pieces.push_back({false, " kept\n"});
                expected_body += "</tool_call> kept\n";
            } else if ((i & 3) == 2) {
                pieces.push_back({true, "<tool_call>"});
                pieces.push_back({false, "<function=   > ok\n"});
                expected_body += "<tool_call><function=   > ok\n";
            } else {
                const std::string lit = "<tool_call> plain </tool_call> <think>x</think>\n";
                pieces.push_back({false, lit});
                expected_body += lit;
            }
        }
        SEPPIA_TEST_CHECK(expected_body.size() > std::size_t{48000});
        pieces.push_back({false, "\n</parameter>\n</function>\n"});
        pieces.push_back({true, "</tool_call>"});
        pieces.push_back({true, "<|eos|>"});

        const auto split = split_pieces(pieces, SplitMode::fixed_7, 0x3301u);
        const EncodedStream enc = encode_pieces(k_specials, "{{ messages[0].content }}", d, split);

        StreamOptions opts;
        opts.tools = tools;
        StreamParser p = enc.fmt.parser({}, opts);
        std::size_t emitted_total = 0;
        std::size_t prev_emitted = 0;
        int tokens_since_emit = 0;
        int max_stall_tokens = 0;
        bool seen_first_arg_emit = false;
        std::vector<Delta> step;
        for (const int32_t id : enc.ids) {
            step.clear();
            p.feed(id, step);
            SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= std::size_t{256});
            const std::size_t step_bytes = delta_bytes(step);
            emitted_total += step_bytes;
            SEPPIA_TEST_CHECK(emitted_total >= prev_emitted);
            prev_emitted = emitted_total;
            if (step_bytes > 0) {
                seen_first_arg_emit = true;
                tokens_since_emit = 0;
            } else if (seen_first_arg_emit && !enc.fmt.tokenizer().is_special(id)) {
                ++tokens_since_emit;
                max_stall_tokens = std::max(max_stall_tokens, tokens_since_emit);
            }
        }
        step.clear();
        p.finish(step);
        SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(seen_first_arg_emit);
        SEPPIA_TEST_CHECK(max_stall_tokens <= 64);
        const Completion r = p.result();
        SEPPIA_TEST_EQ(r.content, "");
        SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(r.tool_calls[0].arguments).at("content").get<std::string>(),
                       expected_body);
    }

    {
        const ChatDialect d = make_recipient_dialect(ToolFraming::structured_channel, false, false);
        std::string long_reply;
        long_reply.reserve(8192u);
        for (int i = 0; i < 120; ++i) {
            long_reply +=
                R"(chunk_)" + std::to_string(i) + R"( "}, ", ": "] to=not_a_header plain text\n)";
        }
        const std::vector<TokenPiece> seq = {
            {false, R"(to=tools<|message|>{"name":"write_file","args":{"content":"cut)"},
            {true, "<|eom|>"},
            {false, "to=user<|message|>" + long_reply},
            {true, "<|eom|>"},
            {true, "<|eot|>"},
        };
        const auto split = split_pieces(seq, SplitMode::fixed_5, 0x3302u);
        const EncodedStream enc =
            encode_pieces(k_recipient_specials_lit_sep, "{{ messages[0].content }}", d, split);

        StreamParser p = enc.fmt.parser({});
        std::size_t content_emitted = 0;
        int content_stall_tokens = 0;
        int max_content_stall = 0;
        bool in_reply = false;
        std::vector<Delta> step;
        for (const int32_t id : enc.ids) {
            step.clear();
            p.feed(id, step);
            SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= std::size_t{256});
            std::size_t c_bytes = 0;
            for (const Delta& delta : step) c_bytes += delta.content.size();
            if (c_bytes > 0) {
                in_reply = true;
                content_emitted += c_bytes;
                content_stall_tokens = 0;
            } else if (in_reply && !enc.fmt.tokenizer().is_special(id)) {
                ++content_stall_tokens;
                max_content_stall = std::max(max_content_stall, content_stall_tokens);
            }
        }
        step.clear();
        p.finish(step);
        SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(in_reply);
        SEPPIA_TEST_CHECK(content_emitted > std::size_t{4000});
        SEPPIA_TEST_CHECK(max_content_stall <= 64);
        SEPPIA_TEST_EQ(p.result().content, long_reply);
        SEPPIA_TEST_EQ(p.result().tool_calls.size(), std::size_t{1});
    }
}

void test_lock4_iterative_10k_stress_and_reasoning_tokens_parity() {
    const ChatDialect d = make_tag_dialect(ToolFraming::inline_xml);
    const OJson tools = OJson::parse(
        R"([{"type":"function","function":{"name":"emit","parameters":{"type":"object","properties":{"payload":{"type":"string"}}}}}])");

    {
        std::string repeated_markers;
        repeated_markers.reserve(250000u);
        for (int i = 0; i < 10000; ++i) {
            repeated_markers += (i & 1) == 0 ? "<tool_call><function= " : "<tool_call> ";
        }

        for (const bool with_schema : {true, false}) {
            StreamOptions opts;
            if (with_schema) opts.tools = tools;
            const std::vector<TokenPiece> single_chunk_seq = {
                {true, "<tool_call>"},
                {false, "<function=emit>\n<parameter=payload>\n"},
                {false, repeated_markers},
                {false, "\n</parameter>\n</function>\n"},
                {true, "</tool_call>"},
                {true, "<|eos|>"},
            };
            const EncodedStream enc = encode_pieces(
                k_tag_specials, "{{ messages[0].content }}", d, single_chunk_seq);
            StreamParser p = enc.fmt.parser({}, opts);
            std::vector<Delta> deltas;
            for (const int32_t id : enc.ids) {
                p.feed(id, deltas);
                SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= std::size_t{256});
            }
            p.finish(deltas);
            SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
            const Completion c = p.result();
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(
                OJson::parse(c.tool_calls[0].arguments).at("payload").get<std::string>(),
                repeated_markers);
        }

        std::vector<TokenPiece> special_storm;
        special_storm.reserve(20010u);
        special_storm.push_back({true, "<tool_call>"});
        special_storm.push_back({false, "<function=emit>\n<parameter=payload>\n"});
        std::string expected_storm;
        expected_storm.reserve(230000u);
        for (int i = 0; i < 10000; ++i) {
            special_storm.push_back({true, "<tool_call>"});
            special_storm.push_back({false, "<function=\n"});
            expected_storm += "<tool_call><function=\n";
        }
        special_storm.push_back({false, "\n</parameter>\n</function>\n"});
        special_storm.push_back({true, "</tool_call>"});
        special_storm.push_back({true, "<|eos|>"});

        const EncodedStream storm_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, special_storm);
        StreamOptions storm_opts;
        storm_opts.tools = tools;
        StreamParser sp = storm_enc.fmt.parser({}, storm_opts);
        std::vector<Delta> s_deltas;
        for (const int32_t id : storm_enc.ids) {
            sp.feed(id, s_deltas);
            SEPPIA_TEST_CHECK(sp.pending_tag_bytes() <= std::size_t{256});
        }
        sp.finish(s_deltas);
        SEPPIA_TEST_EQ(sp.pending_tag_bytes(), std::size_t{0});
        const Completion sc = sp.result();
        SEPPIA_TEST_EQ(sc.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(sc.tool_calls[0].arguments).at("payload").get<std::string>(),
                       expected_storm);
    }

    {
        const std::vector<TokenPiece> shared_reasoning = {
            {true, "<think>"},
            {false, "plan_shared "},
            {false, "\xE4"},
            {false, "\xB8"},
            {false, "\xAD"},
            {false, "\xF0"},
            {false, "\x9F"},
            {false, "\x9A"},
            {false, "\x80"},
            {false, " tail_"},
            {false, "\xF0"},
            {false, "\x9F"},
        };
        constexpr int k_expected_reasoning_tokens = 11;

        std::vector<TokenPiece> baseline_seq = shared_reasoning;
        baseline_seq.push_back({true, "</think>"});
        baseline_seq.push_back({false, "\nDone."});
        baseline_seq.push_back({true, "<|eos|>"});

        std::vector<TokenPiece> tool_after_think = shared_reasoning;
        tool_after_think.push_back({true, "</think>"});
        tool_after_think.push_back({true, "<tool_call>"});
        tool_after_think.push_back({false, "<function=emit>\n<parameter=payload>\na "});
        tool_after_think.push_back({true, "<tool_call>"});
        tool_after_think.push_back({false, " is a tag "});
        tool_after_think.push_back({true, "</tool_call>"});
        tool_after_think.push_back({false, " b\n</parameter>\n</function>\n"});
        tool_after_think.push_back({true, "</tool_call>"});
        tool_after_think.push_back({true, "<|eos|>"});

        std::vector<TokenPiece> tool_from_think_probe = shared_reasoning;
        tool_from_think_probe.push_back({true, "<tool_call>"});
        tool_from_think_probe.push_back({false, "\n"});
        tool_from_think_probe.push_back({false, "<function="});
        tool_from_think_probe.push_back({false, "emit>\n<parameter=payload>\nok\n</parameter>\n</function>\n"});
        tool_from_think_probe.push_back({true, "</tool_call>"});
        tool_from_think_probe.push_back({true, "<|eos|>"});

        StreamOptions opts;
        opts.tools = tools;

        const EncodedStream base_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, baseline_seq);
        const Completion base =
            run_and_verify_accumulate_parity(base_enc.fmt, base_enc.ids, {}, opts, true);
        SEPPIA_TEST_EQ(base.reasoning_tokens, k_expected_reasoning_tokens);
        SEPPIA_TEST_EQ(base.reasoning_content, "plan_shared 中🚀 tail_\xEF\xBF\xBD");

        const EncodedStream after_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, tool_after_think);
        const Completion after =
            run_and_verify_accumulate_parity(after_enc.fmt, after_enc.ids, {}, opts, true);
        SEPPIA_TEST_EQ(after.reasoning_tokens, base.reasoning_tokens);
        SEPPIA_TEST_EQ(after.reasoning_content, base.reasoning_content);
        SEPPIA_TEST_EQ(after.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(after.tool_calls[0].arguments).at("payload").get<std::string>(),
                       "a <tool_call> is a tag </tool_call> b");

        const EncodedStream probe_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, tool_from_think_probe);
        const Completion probed =
            run_and_verify_accumulate_parity(probe_enc.fmt, probe_enc.ids, {}, opts, true);
        SEPPIA_TEST_EQ(probed.reasoning_tokens, base.reasoning_tokens);
        SEPPIA_TEST_EQ(probed.reasoning_content, base.reasoning_content);
        SEPPIA_TEST_EQ(probed.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(probed.tool_calls[0].arguments).at("payload").get<std::string>(),
                       "ok");
    }
}

void test_lock5_inner_delimiter_matrix_bounded_lag_and_10k_storm() {
    const OJson tools = OJson::parse(R"([
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "path": {"type": "string"}
                    },
                    "required": ["content"]
                }
            }
        }
    ])");

    const std::string json_tricky =
        "a}\"b\\\"c\\\\d]e[f)g,h'i\"j</tool_call><think></think>"
        "{\"name\":\"fake\",\"arguments\":{}}end\\";
    const std::string json_escaped = OJson(json_tricky).dump();

    {
        const ChatDialect d_hdr = make_header_dialect(ToolFraming::structured_channel);
        const std::vector<TokenPiece> hdr_seq = {
            {true, "<|msg|>"},
            {false, "write"},
            {true, "<|tool|>"},
            {false, std::string(R"({"name":"write","args":{"content":)") + json_escaped + R"(}})"},
            {true, "<|end|>"},
            {true, "<|eos|>"},
        };
        const Completion ch = assert_chunk_invariance_oracle(k_header_specials, d_hdr, hdr_seq, {}, 0x5101u);
        SEPPIA_TEST_EQ(ch.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(ch.tool_calls[0].arguments).at("content").get<std::string>(),
                       json_tricky);

        const ChatDialect d_tag = make_tag_dialect(ToolFraming::structured_channel);
        const std::vector<TokenPiece> tag_seq = {
            {false, std::string(R"(<tool_call>{"name":"write","arguments":{"content":)") +
                        json_escaped + R"(}}</tool_call>)"},
            {true, "<|eos|>"},
        };
        const Completion ct = assert_chunk_invariance_oracle(k_tag_specials, d_tag, tag_seq, {}, 0x5102u);
        SEPPIA_TEST_EQ(ct.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(ct.tool_calls[0].arguments).at("content").get<std::string>(),
                       json_tricky);

        const ChatDialect d_rec = make_recipient_dialect(ToolFraming::structured_channel, false, false);
        const std::vector<TokenPiece> rec_seq = {
            {false, std::string(R"(to=tools<|message|>{"name":"write","args":{"content":)") +
                        json_escaped + R"(}} to=user<|message|>Done.)"},
            {true, "<|eot|>"},
        };
        const Completion cr = assert_chunk_invariance_oracle(k_recipient_specials_lit_sep, d_rec,
                                                             rec_seq, {}, 0x5103u);
        SEPPIA_TEST_EQ(cr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(cr.tool_calls[0].arguments).at("content").get<std::string>(),
                       json_tricky);
        SEPPIA_TEST_EQ(cr.content, "Done.");

        const ChatDialect d_tok = make_tag_dialect(ToolFraming::control_token_json);
        const std::vector<TokenPiece> tok_seq = {
            {true, "[TOOL_CALLS]"},
            {false, "write"},
            {true, "[ARGS]"},
            {false, std::string(R"({"content":)") + json_escaped + R"(})"},
            {true, "<|eos|>"},
        };
        const Completion ck = assert_chunk_invariance_oracle(k_tag_specials, d_tok, tok_seq, {}, 0x5104u);
        SEPPIA_TEST_EQ(ck.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(ck.tool_calls[0].arguments).at("content").get<std::string>(),
                       json_tricky);
    }

    {
        const ChatDialect d_hdr_xml = make_header_dialect(ToolFraming::inline_xml);
        const ChatDialect d_rec_xml = make_recipient_dialect(ToolFraming::inline_xml, true, false);
        for (const bool with_schema : {true, false}) {
            StreamOptions opts;
            if (with_schema) opts.tools = tools;
            const std::string hdr_body =
                "A</parameter>B\n<parameter=x>v</parameter>END\nC</function>D\n"
                "E</parameter>\n</function>F\nfoo</parameter>\n<parameter=fake>bar</parameter>END";
            const std::vector<TokenPiece> hdr_xml_seq = {
                {true, "<|msg|>"},
                {false, "write"},
                {true, "<|tool|>"},
                {false, "<function=write>\n<parameter=content>\n" + hdr_body +
                            "\n</parameter>\n</function>"},
                {true, "<|end|>"},
                {true, "<|eos|>"},
            };
            const Completion ch = assert_chunk_invariance_oracle(
                k_header_specials, d_hdr_xml, hdr_xml_seq, opts, 0x5201u);
            SEPPIA_TEST_EQ(ch.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(ch.tool_calls[0].arguments).at("content").get<std::string>(),
                           hdr_body);

            const std::string rec_body =
                "A</atem:parameter>B\n"
                "C</atem:invoke>D\n"
                "E</atem:parameter>\n</atem:invoke>F\n"
                "<atem:function_calls><atem:invoke name=\"bash\">"
                "<atem:parameter name=\"cmd\" string=\"true\">ls</atem:parameter>"
                "</atem:invoke></atem:function_calls>\nEND";
            const std::vector<TokenPiece> rec_xml_seq = {
                {false, "to=tools<|message|><atem:function_calls>"
                        "<atem:invoke name=\"write\">"
                        "<atem:parameter name=\"content\" string=\"true\">" +
                            rec_body +
                            "</atem:parameter></atem:invoke></atem:function_calls>"
                            " to=user<|message|>After."},
                {true, "<|eot|>"},
            };
            const Completion cr = assert_chunk_invariance_oracle(
                k_recipient_specials_lit_sep, d_rec_xml, rec_xml_seq, opts, 0x5202u);
            SEPPIA_TEST_EQ(cr.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(cr.tool_calls[0].arguments).at("content").get<std::string>(),
                           rec_body);
            SEPPIA_TEST_EQ(cr.content, "After.");

            const std::vector<TokenPiece> rec_prose_between = {
                {false, "to=tools<|message|><atem:function_calls>"
                        "<atem:invoke name=\"write\">"
                        "<atem:parameter name=\"content\" string=\"true\">1</atem:parameter>"
                        "</atem:invoke></atem:function_calls>"
                        " to=user<|message|>Next: "
                        "to=tools<|message|><atem:function_calls>"
                        "<atem:invoke name=\"write\">"
                        "<atem:parameter name=\"path\" string=\"true\">2</atem:parameter>"
                        "</atem:invoke></atem:function_calls>"},
                {true, "<|eot|>"},
            };
            const Completion cr2 = assert_chunk_invariance_oracle(
                k_recipient_specials_lit_sep, d_rec_xml, rec_prose_between, opts, 0x5203u);
            SEPPIA_TEST_EQ(cr2.tool_calls.size(), std::size_t{2});
            SEPPIA_TEST_EQ(OJson::parse(cr2.tool_calls[0].arguments).at("content").get<std::string>(),
                           "1");
            SEPPIA_TEST_EQ(OJson::parse(cr2.tool_calls[1].arguments).at("path").get<std::string>(),
                           "2");
            SEPPIA_TEST_EQ(cr2.content, "Next:");
        }
    }

    {
        const ChatDialect d = make_tag_dialect(ToolFraming::inline_xml);
        StreamOptions opts;
        opts.tools = tools;
        const std::string prefix = "<tool_call><function=write>\n<parameter=content>\n";
        const std::string suffix = "\n</parameter>\n</function>\n</tool_call>";

        const auto check_bounded_streaming_lag = [&](const std::string& payload,
                                                     std::size_t max_allowed_lag_bytes,
                                                     uint32_t seed) -> Completion {
            std::vector<TokenPiece> pieces;
            pieces.push_back({false, prefix});
            const std::size_t body_start = pieces.size();
            const auto split_body =
                split_pieces({TokenPiece{false, payload}}, SplitMode::fixed_7, seed);
            pieces.insert(pieces.end(), split_body.begin(), split_body.end());
            const std::size_t body_end = pieces.size();
            pieces.push_back({false, suffix});
            pieces.push_back({true, "<|eos|>"});

            const EncodedStream enc =
                encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, pieces);
            int id_counter = 0;
            StreamOptions lag_opts = opts;
            lag_opts.next_call_id = [&id_counter] { return "call_" + std::to_string(id_counter++); };
            StreamParser p = enc.fmt.parser({}, std::move(lag_opts));
            std::string all_args;
            std::size_t fed_raw_bytes = 0;
            std::size_t emitted_raw_bytes = 0;
            std::size_t max_lag_bytes = 0;
            const std::string expected_prefix = R"({"content":")";
            bool prefix_stripped = false;
            bool pending_bs = false;
            int pending_u = 0;
            std::vector<Delta> step;
            for (std::size_t i = 0; i < enc.ids.size(); ++i) {
                const bool in_body = i >= body_start && i < body_end;
                if (in_body) fed_raw_bytes += pieces[i].bytes.size();
                step.clear();
                p.feed(enc.ids[i], step);
                SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= std::size_t{256});
                for (const Delta& delta : step) {
                    if (!delta.tool_call.has_value()) continue;
                    all_args += delta.tool_call->arguments;
                    if (!in_body || delta.tool_call->arguments.empty()) continue;
                    std::string_view chunk = delta.tool_call->arguments;
                    if (!prefix_stripped) {
                        if (all_args.size() >= expected_prefix.size()) {
                            const std::size_t already = all_args.size() - chunk.size();
                            const std::size_t skip = expected_prefix.size() - already;
                            chunk.remove_prefix(std::min(skip, chunk.size()));
                            prefix_stripped = true;
                        } else {
                            chunk = {};
                        }
                    }
                    if (!chunk.empty()) {
                        emitted_raw_bytes +=
                            count_json_escaped_raw_bytes(chunk, pending_bs, pending_u);
                    }
                }
                if (in_body) {
                    const std::size_t lag =
                        fed_raw_bytes > emitted_raw_bytes ? fed_raw_bytes - emitted_raw_bytes : 0u;
                    max_lag_bytes = std::max(max_lag_bytes, lag);
                }
            }
            step.clear();
            p.finish(step);
            SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
            SEPPIA_TEST_CHECK(max_lag_bytes <= max_allowed_lag_bytes);
            return p.result();
        };

        std::string large_payload;
        large_payload.reserve(60000u);
        for (int i = 0; i < 600; ++i) {
            large_payload += "row_" + std::to_string(i) + "_A</parameter>B_";
            large_payload += "C</function>D_E</parameter>\n</function>F_";
            large_payload += "foo</parameter>\n<parameter=fake>bar</parameter>END\n";
        }
        SEPPIA_TEST_CHECK(large_payload.size() > std::size_t{48000});

        const Completion r = check_bounded_streaming_lag(large_payload, 256u, 0x5301u);
        SEPPIA_TEST_EQ(r.content, "");
        SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(OJson::parse(r.tool_calls[0].arguments).at("content").get<std::string>(),
                       large_payload);

        std::string storm;
        storm.reserve(300000u);
        for (int i = 0; i < 10000; ++i) {
            if ((i % 3) == 0) storm += "</parameter>x";
            else if ((i % 3) == 1) storm += "</function>y";
            else storm += "</parameter>\n</function>z";
        }
        const std::vector<TokenPiece> storm_seq = {
            {true, "<tool_call>"},
            {false, "<function=write>\n<parameter=content>\n"},
            {false, storm},
            {false, "\n</parameter>\n</function>\n"},
            {true, "</tool_call>"},
            {true, "<|eos|>"},
        };
        const EncodedStream enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, storm_seq);
        for (const bool with_schema : {true, false}) {
            StreamOptions storm_opts;
            if (with_schema) storm_opts.tools = tools;
            StreamParser p = enc.fmt.parser({}, storm_opts);
            std::vector<Delta> deltas;
            for (const int32_t id : enc.ids) {
                p.feed(id, deltas);
                SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= std::size_t{256});
            }
            p.finish(deltas);
            SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});
            const Completion c = p.result();
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("content").get<std::string>(),
                           storm);
        }

        std::string many_newlines;
        many_newlines.reserve(100000u);
        for (int i = 0; i < 50000; ++i) many_newlines += "a\n";
        const std::vector<TokenPiece> nl_seq = {
            {true, "<tool_call>"},
            {false, "<function=write>\n<parameter=content>\n"},
            {false, many_newlines},
            {false, "\n</parameter>\n</function>\n"},
            {true, "</tool_call>"},
            {true, "<|eos|>"},
        };
        const EncodedStream nl_enc =
            encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, nl_seq);
        for (const bool with_schema : {true, false}) {
            StreamOptions nl_opts;
            if (with_schema) nl_opts.tools = tools;
            const Completion c =
                run_and_verify_accumulate_parity(nl_enc.fmt, nl_enc.ids, {}, nl_opts);
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(OJson::parse(c.tool_calls[0].arguments).at("content").get<std::string>(),
                           many_newlines);
        }

        for (const std::string_view open_unclosed : {"<function=", "<parameter="}) {
            const std::string unclosed_hdr = "A</parameter><parameter=path>v</parameter>" +
                                             std::string(open_unclosed) + std::string(16000u, 'a') +
                                             "END";
            const std::vector<TokenPiece> whole_seq = {
                {false, prefix}, {false, unclosed_hdr}, {false, suffix}, {true, "<|eos|>"},
            };
            const EncodedStream whole_enc =
                encode_pieces(k_tag_specials, "{{ messages[0].content }}", d, whole_seq);
            const Completion oracle =
                run_and_verify_accumulate_parity(whole_enc.fmt, whole_enc.ids, {}, opts);
            SEPPIA_TEST_EQ(oracle.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(
                OJson::parse(oracle.tool_calls[0].arguments).at("content").get<std::string>(),
                unclosed_hdr);

            const Completion streamed = check_bounded_streaming_lag(unclosed_hdr, 512u, 0x5302u);
            SEPPIA_TEST_CHECK(streamed.tool_calls == oracle.tool_calls);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("text_stream_parser", [] {
        test_3x3_chunk_invariance_oracle();
        test_cjk_unicode_and_adversarial_bytes_matrix();
        test_recipient_framer_torture_and_multiturn_isolation();
        test_tool_parsers_atem_parallel_limits_and_fallbacks();
        test_pimpl_move_accessors_and_hard_caps();
        test_unmatched_role_tool_and_schema_passthrough();
        test_tag_tool_incremental_string_streaming();
        test_tag_tool_streaming_adversarial_torture();
        test_shared_chat_format_and_grammar_16_thread_tsan();
        test_lock1_synthetic_inline_xml_special_tokens_all_schemas();
        test_lock2_unterminated_tool_recovery_3x3_matrix();
        test_lock3_bounded_streaming_lag_and_lookahead_cap();
        test_lock4_iterative_10k_stress_and_reasoning_tokens_parity();
        test_lock5_inner_delimiter_matrix_bounded_lag_and_10k_storm();
    });
}
