#include "weights/io/gguf.h"
#include "gguf_writer.h"
#include "models/inkling2/prompt.h"
#include "text/chat.h"
#include "text/pretokenize.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia::text;
using namespace seppia::models::inkling2;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_qwen4_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::array<std::string, 256> byte_symbols() {
    std::array<std::string, 256> out;
    std::int32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        out[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next++);
    }
    return out;
}

std::string to_byte_level(std::string_view raw, const std::array<std::string, 256>& syms) {
    std::string out;
    for (const char c : raw) out += syms[static_cast<unsigned char>(c)];
    return out;
}

struct SyntheticVocab {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> token_types;
    std::vector<std::string> merges;
    std::int32_t bos_id = -1;
    std::int32_t eos_id = -1;
    std::string hf_json;
    std::string chat_template;
};

SyntheticVocab build_synthetic_vocab(std::string_view split_pattern = k_split_pattern) {
    SyntheticVocab v;
    const auto syms = byte_symbols();
    Json vocab_obj = Json::object();

    for (int b = 0; b < 256; ++b) {
        vocab_obj[syms[static_cast<std::size_t>(b)]] = b;
        v.tokens.push_back(syms[static_cast<std::size_t>(b)]);
        v.token_types.push_back(1);
    }

    const auto add_merge = [&](std::string_view left_raw, std::string_view right_raw) {
        const std::string l = to_byte_level(left_raw, syms);
        const std::string r = to_byte_level(right_raw, syms);
        const std::string merged = l + r;
        const auto id = static_cast<std::int32_t>(v.tokens.size());
        vocab_obj[merged] = id;
        v.tokens.push_back(merged);
        v.token_types.push_back(1);
        v.merges.push_back(l + " " + r);
    };

    add_merge("H", "e");
    add_merge("He", "l");
    add_merge("Hel", "l");
    add_merge("Hell", "o");
    add_merge(" ", "w");
    add_merge(" w", "o");
    add_merge(" wo", "r");
    add_merge(" wor", "l");
    add_merge(" worl", "d");
    add_merge("'", "m");
    add_merge("'", "t");
    add_merge("d", "o");
    add_merge("do", "n");
    add_merge("'", "h");
    add_merge("'h", "i");
    add_merge("1", "2");
    add_merge(" ", " ");

    Json added_arr = Json::array();
    const auto add_special = [&](std::string_view content, std::int32_t gguf_type, bool special) {
        const auto id = static_cast<std::int32_t>(v.tokens.size());
        v.tokens.push_back(std::string(content));
        v.token_types.push_back(gguf_type);
        added_arr.push_back({{"id", id},
                               {"content", std::string(content)},
                               {"single_word", false},
                               {"lstrip", false},
                               {"rstrip", false},
                               {"normalized", false},
                               {"special", special}});
        return id;
    };

    v.bos_id = add_special(k_message_system, 3, true);
    v.eos_id = add_special(k_endoftext, 3, true);
    add_special(k_message_user, 3, true);
    add_special(k_message_model, 3, true);
    add_special(k_message_tool, 3, true);
    add_special(k_content_text, 3, true);
    add_special(k_content_thinking, 3, true);
    add_special(k_content_image, 3, true);
    add_special(k_content_invoke_tool_json, 3, true);
    add_special(k_content_invoke_tool_text, 3, true);
    add_special(k_content_tool_error, 3, true);
    add_special(k_end_message, 3, true);
    add_special(k_end_sampling, 3, true);
    add_special(k_image_placeholder, 5, true);
    add_special("<|custom_user_tok|>", 4, false);
    add_special("<|custom_user_tok_long|>", 4, false);

    Json root = {
          {"normalizer", nullptr},
          {"pre_tokenizer",
             {{"type", "Sequence"},
                {"pretokenizers",
                  Json::array({{{"type", "Split"},
                                     {"pattern", {{"Regex", std::string(split_pattern)}}},
                                     {"behavior", "Isolated"},
                                     {"invert", false}},
                                  {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
          {"decoder", {{"type", "ByteLevel"}}},
          {"added_tokens", added_arr},
          {"model",
             {{"type", "BPE"},
                {"ignore_merges", true},
                {"byte_fallback", false},
                {"dropout", nullptr},
                {"vocab", vocab_obj},
                {"merges", v.merges}}},
    };
    v.hf_json = root.dump();
    v.chat_template =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}"
        "{%- if m.content -%}<|message_model|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- endif -%}"
        "{%- endfor -%}";
    return v;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void check_gguf_load_paths(const std::filesystem::path& dir, std::size_t expected_vocab) {
    const Tokenizer gguf_via_dir = Tokenizer::load(dir);
    SEPPIA_TEST_EQ(gguf_via_dir.vocab_size(), expected_vocab);
    bool missing_threw = false;
    try {
        (void)Tokenizer::load(dir / "does_not_exist.gguf");
    } catch (const std::runtime_error& e) {
        const std::string_view msg(e.what());
        SEPPIA_TEST_CHECK(msg.find("does not exist") != std::string_view::npos);
        SEPPIA_TEST_CHECK(msg.find("tokenizer.json") == std::string_view::npos);
        missing_threw = true;
    }
    SEPPIA_TEST_CHECK(missing_threw);
}

}  // namespace

int main() {
    return seppia::test::run("text_tokenizer", [] {
        const SyntheticVocab sv = build_synthetic_vocab();
        const Tokenizer hf_tok = Tokenizer::from_json(sv.hf_json);

        seppia::test::TempDir tmp("seppia_tok_test");
        const auto gguf_path = tmp.child("synthetic.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 8);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "o200k");
            w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<std::uint32_t>(sv.bos_id));
            w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(sv.eos_id));
            w.kv_str_array("tokenizer.ggml.tokens", sv.tokens);
            w.kv_i32_array("tokenizer.ggml.token_type", sv.token_types);
            w.kv_str_array("tokenizer.ggml.merges", sv.merges);
            w.kv_str("tokenizer.chat_template", sv.chat_template);
            w.pad_to(32);
            w.write_to(gguf_path);
        }

        const seppia::weights::gguf::File gfile(gguf_path);
        const Tokenizer gguf_tok = Tokenizer::from_gguf(gfile);
        const Tokenizer gguf_via_load = Tokenizer::load(gguf_path);
        check_gguf_load_paths(tmp.path(), gguf_tok.vocab_size());

        SEPPIA_TEST_EQ(gguf_tok.vocab_size(), hf_tok.vocab_size());
        SEPPIA_TEST_EQ(gguf_tok.added_tokens().size(), hf_tok.added_tokens().size());
        SEPPIA_TEST_CHECK(gguf_tok.bos_token_id().has_value());
        SEPPIA_TEST_EQ(*gguf_tok.bos_token_id(), sv.bos_id);
        SEPPIA_TEST_CHECK(gguf_tok.eos_token_id().has_value());
        SEPPIA_TEST_EQ(*gguf_tok.eos_token_id(), sv.eos_id);
        SEPPIA_TEST_EQ(gguf_tok.pre_tokenizer(), std::string_view("o200k"));

        const auto custom_id = gguf_tok.token_id("<|custom_user_tok|>");
        const auto custom_long_id = gguf_tok.token_id("<|custom_user_tok_long|>");
        const auto unused_id = gguf_tok.token_id(k_image_placeholder);
        SEPPIA_TEST_CHECK(custom_id.has_value() && custom_long_id.has_value() && unused_id.has_value());
        SEPPIA_TEST_CHECK(gguf_tok.is_added(*custom_id) && !gguf_tok.is_special(*custom_id));
        SEPPIA_TEST_CHECK(gguf_tok.is_added(*unused_id) && gguf_tok.is_special(*unused_id));

        const std::vector<std::string> samples = {
              "",
              "Hello world",
              "  Hello world! I'm 123456789.",
              "café 中文 😀👍🏽",
              "<|message_user|><|content_text|>Hello world<|end_message|><|endoftext|>",
              "<|custom_user_tok_long|><|custom_user_tok|>Hello",
              "a<|unused_200054|>b",
        };

        for (const std::string& s : samples) {
            const auto hf_sp = hf_tok.encode(s, true);
            const auto gg_sp = gguf_tok.encode(s, true);
            const auto ld_sp = gguf_via_load.encode(s, true);
            SEPPIA_TEST_CHECK(hf_sp == gg_sp);
            SEPPIA_TEST_CHECK(hf_sp == ld_sp);
            SEPPIA_TEST_EQ(gguf_tok.decode(gg_sp), s);
            SEPPIA_TEST_EQ(gguf_tok.decode_lossy(gg_sp), s);

            const auto hf_pl = hf_tok.encode(s, false);
            const auto gg_pl = gguf_tok.encode(s, false);
            SEPPIA_TEST_CHECK(hf_pl == gg_pl);
            SEPPIA_TEST_EQ(gguf_tok.decode(gg_pl), s);
        }

        const auto merged_hello = gguf_tok.encode("Hello world", false);
        SEPPIA_TEST_EQ(merged_hello.size(), std::size_t{2});

        const auto lm_ids = gguf_tok.encode("<|custom_user_tok_long|>", true);
        SEPPIA_TEST_EQ(lm_ids.size(), std::size_t{1});
        SEPPIA_TEST_EQ(lm_ids[0], *custom_long_id);

        std::vector<int32_t> b_ids;
        std::vector<TokenBoundary> boundaries;
        const std::string b_text = "Hello<|end_message|> world<|endoftext|>";
        gguf_tok.encode_special(b_text, b_ids, &boundaries, 10);
        SEPPIA_TEST_EQ(boundaries.size(), std::size_t{2});
        SEPPIA_TEST_EQ(boundaries[0].byte, std::size_t{10 + 5 + k_end_message.size()});
        SEPPIA_TEST_EQ(boundaries[1].byte, std::size_t{10 + b_text.size()});
        SEPPIA_TEST_EQ(boundaries[1].tokens, b_ids.size());

        SEPPIA_TEST_CHECK(gguf_tok.token_bytes(-1).empty());
        SEPPIA_TEST_CHECK(gguf_tok.token_bytes(1 << 20).empty());
        SEPPIA_TEST_CHECK(gguf_tok.token_bytes_view(-1).empty());
        SEPPIA_TEST_CHECK(!gguf_tok.token_id("<|missing|>").has_value());

        const ChatFormat gguf_fmt = ChatFormat::from_gguf(gfile, chat_dialect());
        const ChatFormat load_fmt = ChatFormat::load(gguf_path, chat_dialect());
        const nlohmann::ordered_json msgs = {
              {{"role", "developer"}, {"content", "Be concise."}},
              {{"role", "user"}, {"content", "Hello world"}},
              {{"role", "assistant"}, {"reasoning", "think"}, {"content", "Hi"}},
              {{"role", "user"}, {"content", "Again"}},
        };
        ChatOptions opts;
        opts.enable_thinking = false;
        const RenderedPrompt p1 = gguf_fmt.render(msgs, nullptr, opts);
        const RenderedPrompt p2 = load_fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_EQ(p1.text, p2.text);
        SEPPIA_TEST_CHECK(p1.ids == p2.ids);
        SEPPIA_TEST_CHECK(p1.prefill_ids == gguf_fmt.no_thinking_prefill());
        SEPPIA_TEST_CHECK(p1.text.find("<|message_system|><|content_text|>Be concise.<|end_message|>") != std::string::npos);
        SEPPIA_TEST_CHECK(p1.text.find("<|message_model|><|content_thinking|>think<|end_message|>") != std::string::npos);
        SEPPIA_TEST_CHECK(p1.text.ends_with("<|message_model|><|content_text|>"));

        const RenderedPrompt p_warm = gguf_fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_EQ(p_warm.text, p1.text);
        SEPPIA_TEST_CHECK(p_warm.ids == p1.ids);

        const auto bad_gguf = tmp.child("bad.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 1);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.pad_to(32);
            w.write_to(bad_gguf);
        }
        const seppia::weights::gguf::File bad_file(bad_gguf);
        SEPPIA_TEST_THROWS(Tokenizer::from_gguf(bad_file), std::invalid_argument);
        SEPPIA_TEST_THROWS(ChatFormat::from_gguf(bad_file, chat_dialect()), std::invalid_argument);

        const SyntheticVocab q4_sv = build_synthetic_vocab(k_qwen4_split_pattern);
        const Tokenizer q4_json_tok = Tokenizer::from_json(q4_sv.hf_json);
        const auto q4_gguf_path = tmp.child("qwen4_tok.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 5);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "qwen35");
            w.kv_str_array("tokenizer.ggml.tokens", q4_sv.tokens);
            w.kv_i32_array("tokenizer.ggml.token_type", q4_sv.token_types);
            w.kv_str_array("tokenizer.ggml.merges", q4_sv.merges);
            w.pad_to(32);
            w.write_to(q4_gguf_path);
        }
        const seppia::weights::gguf::File q4_gfile(q4_gguf_path);
        const Tokenizer q4_gguf_tok = Tokenizer::from_gguf(q4_gfile);
        SEPPIA_TEST_EQ(q4_gguf_tok.pre_tokenizer(), std::string_view("qwen35"));
        SEPPIA_TEST_CHECK(hf_tok.split_rule() == Tokenizer::SplitRule::gpt4_o200k);
        SEPPIA_TEST_CHECK(gguf_tok.split_rule() == Tokenizer::SplitRule::gpt4_o200k);
        SEPPIA_TEST_CHECK(q4_json_tok.split_rule() == Tokenizer::SplitRule::cl100k_digit1);
        SEPPIA_TEST_CHECK(q4_gguf_tok.split_rule() == Tokenizer::SplitRule::cl100k_digit1);

        SEPPIA_TEST_EQ(hf_tok.encode("123", false).size(), std::size_t{2});
        SEPPIA_TEST_EQ(q4_json_tok.encode("123", false).size(), std::size_t{3});
        SEPPIA_TEST_EQ(q4_json_tok.encode("don't", false).size(), std::size_t{2});
        SEPPIA_TEST_EQ(q4_json_tok.encode("'hi", false).size(), std::size_t{1});

        for (const std::string_view s : {"don't I'm 12345 'hi Hello world!\n  ", "caf\xc3\xa9 9876"}) {
            const auto a = q4_json_tok.encode(s, false);
            const auto b = q4_gguf_tok.encode(s, false);
            SEPPIA_TEST_CHECK(a == b);
            SEPPIA_TEST_EQ(q4_json_tok.decode(a), std::string(s));
        }

        {
            const seppia::test::TempDir tt_dir("seppia_tiktoken_test");
            auto b64 = [](std::string_view in) {
                static constexpr char k_tab[] =
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::string out;
                for (std::size_t i = 0; i < in.size(); i += 3) {
                    const uint32_t v0 = static_cast<unsigned char>(in[i]);
                    const uint32_t v1 = i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) : 0u;
                    const uint32_t v2 = i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0u;
                    const uint32_t w = (v0 << 16) | (v1 << 8) | v2;
                    out.push_back(k_tab[(w >> 18) & 63u]);
                    out.push_back(k_tab[(w >> 12) & 63u]);
                    out.push_back(i + 1 < in.size() ? k_tab[(w >> 6) & 63u] : '=');
                    out.push_back(i + 2 < in.size() ? k_tab[w & 63u] : '=');
                }
                return out;
            };
            std::string model_txt;
            for (int b = 0; b < 256; ++b) {
                const char ch = static_cast<char>(b);
                model_txt += b64(std::string_view(&ch, 1)) + " " + std::to_string(b) + "\n";
            }
            const std::array<std::string_view, 7> merges_b{"He", "ll", "lo", "Hel", "Hello", " wor", " world"};
            for (std::size_t i = 0; i < merges_b.size(); ++i) {
                model_txt += b64(merges_b[i]) + " " + std::to_string(256 + i) + "\n";
            }
            {
                std::ofstream out(tt_dir.child("tiktoken.model"), std::ios::binary);
                out.write(model_txt.data(), static_cast<std::streamsize>(model_txt.size()));
            }
            const std::string cfg_txt =
                "{\"tokenizer_class\":\"Qwen4Tokenizer\","
                "\"eos_token\":\"<|im_end|>\","
                "\"added_tokens_decoder\":{"
                "\"263\":{\"content\":\"<|endoftext|>\",\"special\":true},"
                "\"264\":{\"content\":\"<|im_start|>\",\"special\":true},"
                "\"265\":{\"content\":\"<|im_end|>\",\"special\":true},"
                "\"266\":{\"content\":\"<think>\",\"special\":true},"
                "\"267\":{\"content\":\"</think>\",\"special\":true}}}";
            {
                std::ofstream out(tt_dir.child("tokenizer_config.json"), std::ios::binary);
                out.write(cfg_txt.data(), static_cast<std::streamsize>(cfg_txt.size()));
            }

            const Tokenizer tt = Tokenizer::load(tt_dir.path());
            SEPPIA_TEST_CHECK(tt.split_rule() == Tokenizer::SplitRule::cl100k_digit1);
            SEPPIA_TEST_EQ(*tt.eos_token_id(), 265);
            const auto enc_hw = tt.encode("Hello world", false);
            SEPPIA_TEST_EQ(enc_hw.size(), std::size_t{2});
            SEPPIA_TEST_EQ(enc_hw[0], 260);
            SEPPIA_TEST_EQ(enc_hw[1], 262);
            const std::string sp_sample = "<|im_start|>user\nHello world! caf\xc3\xa9<|im_end|>";
            const auto enc_sp = tt.encode(sp_sample, true);
            SEPPIA_TEST_EQ(enc_sp.front(), 264);
            SEPPIA_TEST_EQ(enc_sp.back(), 265);
            SEPPIA_TEST_EQ(tt.decode(enc_sp), sp_sample);

            ChatDialect fb_dialect = chat_dialect();
            fb_dialect.require_template = true;
            fb_dialect.probe_token = "<|im_start|>";
            fb_dialect.probe_token_alt = "<|im_end|>";
            fb_dialect.framing = ChatFraming::inline_tags;
            fb_dialect.turn_open = "<|im_start|>";
            fb_dialect.turn_close = "<|im_end|>";
            fb_dialect.think_open = "<think>";
            fb_dialect.think_close = "</think>";
            fb_dialect.required_stops = {"<|im_end|>"};
            fb_dialect.optional_stops = {"<|endoftext|>"};
            fb_dialect.fallback_template =
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                "<|im_start|>assistant\n<think>";
            const ChatFormat q4_fmt = ChatFormat::load(tt_dir.path(), fb_dialect);
            const nlohmann::ordered_json q4_msgs = {{{"role", "user"}, {"content", "Hello world"}}};
            const RenderedPrompt rp = q4_fmt.render(q4_msgs, nullptr, ChatOptions{});
            SEPPIA_TEST_CHECK(rp.text.find("<|im_start|>user\nHello world<|im_end|>\n") != std::string::npos);
            SEPPIA_TEST_CHECK(rp.text.ends_with("<|im_start|>assistant\n<think>"));

            const Tokenizer tt_null =
                Tokenizer::from_tiktoken(model_txt, "{\"pretokenize_regex\":null}");
            SEPPIA_TEST_CHECK(tt_null.split_rule() == Tokenizer::SplitRule::cl100k_digit1);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken("QQ== 9999999999999\n"),
                               std::invalid_argument);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken("A 0\n"), std::invalid_argument);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken(model_txt + b64("He") + " 999\n"),
                               std::invalid_argument);
        }
        {
            Json nfc_root = Json::parse(q4_sv.hf_json);
            nfc_root["normalizer"] = {{"type", "NFC"}};
            nfc_root["model"]["ignore_merges"] = false;
            const Tokenizer nfc_tok = Tokenizer::from_json(nfc_root.dump());
            const std::string nfd_cafe = "cafe\xcc\x81";
            const std::string nfc_cafe = "caf\xc3\xa9";
            SEPPIA_TEST_EQ(nfc_tok.encode(nfd_cafe, false), nfc_tok.encode(nfc_cafe, false));
            SEPPIA_TEST_EQ(nfc_tok.decode(nfc_tok.encode(nfd_cafe, false)), nfc_cafe);

            Json bad_norm = nfc_root;
            bad_norm["normalizer"] = {{"type", "NFD"}};
            SEPPIA_TEST_THROWS(Tokenizer::from_json(bad_norm.dump()), std::invalid_argument);
        }

        {
            const auto& lut = ascii_class_table();
            for (int cp = 0; cp < 128; ++cp) {
                SEPPIA_TEST_EQ(lut[static_cast<std::size_t>(cp)], classify_codepoint(cp));
            }
        }

        {
            auto collect_pieces = [](std::string_view text, Tokenizer::SplitRule rule) {
                std::vector<std::string> out;
                scan_pieces(
                    text, rule,
                    [](void* raw, std::span<const std::string_view> pieces) {
                        auto* dst = static_cast<std::vector<std::string>*>(raw);
                        for (const std::string_view p : pieces) dst->emplace_back(p);
                    },
                    &out);
                return out;
            };

            const auto ab_o200k = collect_pieces("A\xE4\xB8\xAD" "B", Tokenizer::SplitRule::gpt4_o200k);
            SEPPIA_TEST_EQ(ab_o200k.size(), std::size_t{2});
            SEPPIA_TEST_EQ(ab_o200k[0], std::string("A\xE4\xB8\xAD"));
            SEPPIA_TEST_EQ(ab_o200k[1], std::string("B"));

            const auto abb_o200k =
                collect_pieces("A\xE4\xB8\xAD\xE4\xB8\xAD" "B", Tokenizer::SplitRule::gpt4_o200k);
            SEPPIA_TEST_EQ(abb_o200k.size(), std::size_t{2});
            SEPPIA_TEST_EQ(abb_o200k[0], std::string("A\xE4\xB8\xAD\xE4\xB8\xAD"));
            SEPPIA_TEST_EQ(abb_o200k[1], std::string("B"));

            const auto mark_a = collect_pieces("\xCC\x81" "A", Tokenizer::SplitRule::gpt4_o200k);
            SEPPIA_TEST_EQ(mark_a.size(), std::size_t{2});
            SEPPIA_TEST_EQ(mark_a[0], std::string("\xCC\x81"));
            SEPPIA_TEST_EQ(mark_a[1], std::string("A"));

            const auto long_s_o200k = collect_pieces("don'\xC5\xBF", Tokenizer::SplitRule::gpt4_o200k);
            SEPPIA_TEST_EQ(long_s_o200k.size(), std::size_t{1});
            SEPPIA_TEST_EQ(long_s_o200k[0], std::string("don'\xC5\xBF"));

            const auto long_s_q = collect_pieces("don'\xC5\xBF", Tokenizer::SplitRule::cl100k_digit1);
            SEPPIA_TEST_EQ(long_s_q.size(), std::size_t{2});
            SEPPIA_TEST_EQ(long_s_q[0], std::string("don"));
            SEPPIA_TEST_EQ(long_s_q[1], std::string("'\xC5\xBF"));

            const auto empty_pieces = collect_pieces("", Tokenizer::SplitRule::gpt4_o200k);
            SEPPIA_TEST_CHECK(empty_pieces.empty());
            const auto one_piece = collect_pieces("x", Tokenizer::SplitRule::cl100k_digit1);
            SEPPIA_TEST_EQ(one_piece.size(), std::size_t{1});
            SEPPIA_TEST_EQ(one_piece[0], std::string("x"));
        }

        {
            const auto syms = byte_symbols();
            auto make_custom_tok = [&](const std::vector<std::pair<std::string, std::string>>& merge_pairs,
                                       const std::vector<std::string>& extra_vocab,
                                       const std::vector<std::string>& added_strs,
                                       bool ignore_merges, bool cjk_rule) {
                Json vocab_obj = Json::object();
                std::int32_t next_id = 0;
                for (int b = 0; b < 256; ++b) vocab_obj[syms[static_cast<std::size_t>(b)]] = next_id++;
                std::vector<std::string> merges;
                for (const auto& [l, r] : merge_pairs) {
                    const std::string ls = to_byte_level(l, syms);
                    const std::string rs = to_byte_level(r, syms);
                    const std::string ms = ls + rs;
                    if (!vocab_obj.contains(ms)) vocab_obj[ms] = next_id++;
                    merges.push_back(ls + " " + rs);
                }
                for (const std::string& raw : extra_vocab) {
                    const std::string sym = to_byte_level(raw, syms);
                    if (!vocab_obj.contains(sym)) vocab_obj[sym] = next_id++;
                }
                Json added_arr = Json::array();
                for (const std::string& s : added_strs) {
                    added_arr.push_back({{"id", next_id++},
                                         {"content", s},
                                         {"single_word", false},
                                         {"lstrip", false},
                                         {"rstrip", false},
                                         {"normalized", false},
                                         {"special", true}});
                }
                Json pre;
                if (cjk_rule) {
                    pre = {
                        {"type", "Sequence"},
                        {"pretokenizers",
                         Json::array({
                             {{"type", "Split"},
                              {"pattern", {{"Regex", "\\p{N}{1,3}"}}},
                              {"behavior", "Isolated"},
                              {"invert", false}},
                             {{"type", "Split"},
                              {"pattern", {{"Regex", "[\\u4e00-\\u9fa5]+"}}},
                              {"behavior", "Isolated"},
                              {"invert", false}},
                             {{"type", "Split"},
                              {"pattern", {{"Regex", "[A-Za-z]+"}}},
                              {"behavior", "Isolated"},
                              {"invert", false}},
                             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
                         })},
                    };
                } else {
                    pre = {
                        {"type", "Sequence"},
                        {"pretokenizers",
                         Json::array({
                             {{"type", "Split"},
                              {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                              {"behavior", "Isolated"},
                              {"invert", false}},
                             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
                         })},
                    };
                }
                Json root = {
                    {"normalizer", nullptr},
                    {"pre_tokenizer", pre},
                    {"decoder", {{"type", "ByteLevel"}}},
                    {"added_tokens", added_arr},
                    {"model",
                     {{"type", "BPE"},
                      {"ignore_merges", ignore_merges},
                      {"byte_fallback", false},
                      {"dropout", nullptr},
                      {"vocab", vocab_obj},
                      {"merges", merges}}},
                };
                return Tokenizer::from_json(root.dump());
            };

            const Tokenizer no_added = make_custom_tok({{"a", "b"}}, {}, {}, true, false);
            SEPPIA_TEST_EQ(no_added.decode(no_added.encode("ab cd", true)), std::string("ab cd"));

            const Tokenizer one_byte_added =
                make_custom_tok({}, {}, {"$", "<"}, true, false);
            const auto oba_ids = one_byte_added.encode("$x<", true);
            SEPPIA_TEST_EQ(oba_ids.size(), std::size_t{3});
            SEPPIA_TEST_EQ(oba_ids[0], *one_byte_added.token_id("$"));
            SEPPIA_TEST_EQ(oba_ids[2], *one_byte_added.token_id("<"));

            const Tokenizer long_lcp = make_custom_tok(
                {}, {}, {"<|long_prefix_a|>", "<|long_prefix_b|>", "<|a|>", "<|a|>extra"}, true,
                false);
            const auto lcp_ids =
                long_lcp.encode("<|a|>extra<|long_prefix_b|><|a|><|long_prefix_a|>", true);
            SEPPIA_TEST_EQ(lcp_ids.size(), std::size_t{4});
            SEPPIA_TEST_EQ(lcp_ids[0], *long_lcp.token_id("<|a|>extra"));
            SEPPIA_TEST_EQ(lcp_ids[1], *long_lcp.token_id("<|long_prefix_b|>"));
            SEPPIA_TEST_EQ(lcp_ids[2], *long_lcp.token_id("<|a|>"));
            SEPPIA_TEST_EQ(lcp_ids[3], *long_lcp.token_id("<|long_prefix_a|>"));

            std::vector<std::string> many_added;
            many_added.reserve(2048);
            for (int i = 0; i < 2048; ++i) many_added.push_back("<|tok_" + std::to_string(i) + "|>");
            const Tokenizer big_added = make_custom_tok({{"a", "b"}}, {}, many_added, true, false);
            const std::string html_str =
                "<|tok_0|><div>a < b && c < d</div><|tok_2047|><span>ab</span>";
            const auto big_ids = big_added.encode(html_str, true);
            SEPPIA_TEST_EQ(big_ids.front(), *big_added.token_id("<|tok_0|>"));
            SEPPIA_TEST_EQ(big_added.decode(big_ids), html_str);

            const Tokenizer non_fold =
                make_custom_tok({{"x", "y"}}, {"xyzw"}, {}, false, false);
            const auto nf_ids1 = non_fold.encode("xyzw", false);
            const auto nf_ids2 = non_fold.encode("xyzw", false);
            SEPPIA_TEST_CHECK(nf_ids1 == nf_ids2);
            SEPPIA_TEST_EQ(nf_ids1.size(), std::size_t{3});
            SEPPIA_TEST_EQ(non_fold.decode(nf_ids1), std::string("xyzw"));

            const Tokenizer unsafe_bpe =
                make_custom_tok({{"a", "b"}, {"ab", "c"}, {"b", "c"}}, {}, {}, false, false);
            const Tokenizer unsafe_rev =
                make_custom_tok({{"ab", "c"}, {"a", "b"}}, {}, {}, false, false);
            SEPPIA_TEST_EQ(unsafe_bpe.decode(unsafe_bpe.encode("abcab", false)), std::string("abcab"));
            const auto ur_ids = unsafe_rev.encode("abcab", false);
            SEPPIA_TEST_EQ(ur_ids.size(), std::size_t{2});
            SEPPIA_TEST_EQ(unsafe_rev.token_bytes(ur_ids[0]), std::string("abc"));
            SEPPIA_TEST_EQ(unsafe_rev.token_bytes(ur_ids[1]), std::string("ab"));

            const Tokenizer wc_tok =
                make_custom_tok({{"a", "b"}, {"c", "d"}, {"e", "f"}}, {}, {}, false, false);
            std::string slice15_a("abcdefghijklmno");
            std::string slice15_b("abcdefghijklmnq");
            std::string slice16_a("abcdefghijklmnop");
            std::string slice16_b("abcdefghijklmnoq");
            SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice15_a, false)), slice15_a);
            SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice15_b, false)), slice15_b);
            SEPPIA_TEST_CHECK(wc_tok.encode(slice15_a, false) != wc_tok.encode(slice15_b, false));
            SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice16_a, false)), slice16_a);
            SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice16_b, false)), slice16_b);
            SEPPIA_TEST_CHECK(wc_tok.encode(slice16_a, false) != wc_tok.encode(slice16_b, false));

            const std::string long_word(100u * 1024u, 'a');
            const auto lw_ids = unsafe_bpe.encode(long_word, false);
            SEPPIA_TEST_EQ(unsafe_bpe.decode(lw_ids), long_word);

            const std::vector<int32_t> bad_utf8_ids = {
                static_cast<int32_t>('A'), 0xFF, static_cast<int32_t>('B'), -5, 9999999};
            SEPPIA_TEST_EQ(wc_tok.decode(bad_utf8_ids), std::string("A\xFF" "B", 3));
            SEPPIA_TEST_EQ(wc_tok.decode_lossy(bad_utf8_ids), std::string("A\xEF\xBF\xBD" "B"));

            const Tokenizer cjk_tok =
                make_custom_tok({{"a", "b"}, {"1", "2"}}, {}, {"<|s|>"}, true, true);
            SEPPIA_TEST_CHECK(cjk_tok.split_rule() == Tokenizer::SplitRule::cjk_numeric_v1);
            std::string cjk_big;
            const std::string cjk_unit =
                "alpha 12345 \xE4\xB8\xAD\xE6\x96\x87\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E "
                "{\"k\":123,\"v\":true},foo.bar\n";
            while (cjk_big.size() < 96u * 1024u) cjk_big += cjk_unit;
            std::vector<int32_t> cjk_serial;
            for (std::size_t off = 0; off < cjk_big.size(); off += cjk_unit.size()) {
                const auto part = cjk_tok.encode(std::string_view(cjk_big).substr(off, cjk_unit.size()), false);
                cjk_serial.insert(cjk_serial.end(), part.begin(), part.end());
            }
            const auto cjk_par = cjk_tok.encode(cjk_big, false);
            SEPPIA_TEST_CHECK(cjk_par == cjk_serial);
        }

        {
            std::mt19937 rng(0x5E991Au);
            const std::array<std::string_view, 5> units = {
                "Hello world! I'm 123456.\n",
                "alpha beta gamma delta epsilon\n",
                "k123 flag true arr 123456789\n",
                "caf\xC3\xA9 A\xE4\xB8\xAD" "B don'\xC5\xBF \xCC\x81" "A\n",
                "<|end_message|>Hello world<|custom_user_tok_long|>\n",
            };
            for (int trial = 0; trial < 20; ++trial) {
                std::string doc;
                std::vector<std::string> pieces_src;
                const std::size_t target = 72u * 1024u + static_cast<std::size_t>(rng() % 24576u);
                while (doc.size() < target) {
                    const std::string_view u = units[rng() % units.size()];
                    doc.append(u);
                    pieces_src.emplace_back(u);
                }
                std::vector<int32_t> par_ids;
                std::vector<TokenBoundary> par_b;
                hf_tok.encode_special(doc, par_ids, &par_b, 17u);

                std::vector<int32_t> ser_ids;
                std::vector<TokenBoundary> ser_b;
                std::size_t byte_off = 0;
                for (const std::string& seg : pieces_src) {
                    hf_tok.encode_special(seg, ser_ids, &ser_b, 17u + byte_off);
                    byte_off += seg.size();
                }
                SEPPIA_TEST_CHECK(par_ids == ser_ids);
                SEPPIA_TEST_EQ(par_b.size(), ser_b.size());
                for (std::size_t i = 0; i < par_b.size(); ++i) {
                    SEPPIA_TEST_EQ(par_b[i].byte, ser_b[i].byte);
                    SEPPIA_TEST_EQ(par_b[i].tokens, ser_b[i].tokens);
                }
            }

            std::string tier2_doc;
            while (tier2_doc.size() < 96u * 1024u) tier2_doc += "Hello world alpha123 ";
            tier2_doc.pop_back();
            std::vector<WorkChunk> tier2_chunks;
            split_ordinary_chunks(tier2_doc, 0u, 0u, Tokenizer::SplitRule::gpt4_o200k, tier2_chunks);
            SEPPIA_TEST_CHECK(tier2_chunks.size() >= 4u);
            std::vector<int32_t> tier2_ser;
            for (const WorkChunk& c : tier2_chunks) {
                const auto part = hf_tok.encode(
                    std::string_view(tier2_doc).substr(c.byte_begin, c.byte_end - c.byte_begin), false);
                tier2_ser.insert(tier2_ser.end(), part.begin(), part.end());
            }
            SEPPIA_TEST_CHECK(hf_tok.encode(tier2_doc, false) == tier2_ser);

            std::string tier3_doc;
            while (tier3_doc.size() < 96u * 1024u) {
                tier3_doc += "{\"id\":123456,\"ok\":true,\"arr\":[1,2,3]},";
            }
            std::vector<WorkChunk> tier3_chunks;
            split_ordinary_chunks(tier3_doc, 0u, 0u, Tokenizer::SplitRule::gpt4_o200k, tier3_chunks);
            SEPPIA_TEST_CHECK(tier3_chunks.size() >= 4u);
            std::vector<int32_t> tier3_ser;
            for (const WorkChunk& c : tier3_chunks) {
                const auto part = hf_tok.encode(
                    std::string_view(tier3_doc).substr(c.byte_begin, c.byte_end - c.byte_begin), false);
                tier3_ser.insert(tier3_ser.end(), part.begin(), part.end());
            }
            SEPPIA_TEST_CHECK(hf_tok.encode(tier3_doc, false) == tier3_ser);
        }

        {
            nlohmann::ordered_json conv = nlohmann::ordered_json::array();
            std::vector<int32_t> prev_cold;
            std::vector<int32_t> prev_warm;
            std::string body(12u * 1024u, ' ');
            for (std::size_t i = 0; i < body.size(); ++i) {
                body[i] = (i % 64u == 63u) ? '\n' : static_cast<char>('a' + (i % 26u));
            }
            for (int turn = 0; turn < 10; ++turn) {
                conv.push_back({{"role", (turn & 1) == 0 ? "user" : "assistant"},
                                {"content", "Turn " + std::to_string(turn) + "\n" + body}});
                const RenderedPrompt rp = gguf_fmt.render(conv, nullptr, opts);
                const std::vector<int32_t> cold = gguf_tok.encode(rp.text, true);
                SEPPIA_TEST_CHECK(cold == rp.ids);
                if (!prev_cold.empty()) {
                    const std::size_t prefix_len = prev_cold.size() - 2u;
                    SEPPIA_TEST_CHECK(cold.size() > prefix_len);
                    SEPPIA_TEST_CHECK(std::equal(prev_cold.begin(),
                                                 prev_cold.begin() + static_cast<std::ptrdiff_t>(prefix_len),
                                                 cold.begin()));
                    SEPPIA_TEST_CHECK(std::equal(prev_warm.begin(),
                                                 prev_warm.begin() + static_cast<std::ptrdiff_t>(prefix_len),
                                                 rp.ids.begin()));
                }
                prev_cold = cold;
                prev_warm = rp.ids;
            }
        }

        {
            const std::array<std::string, 7> ws_runs = {
                "\n \n", "\n\t\n", "\r\n\r\n", "\n  \n",
                "\n\xE3\x80\x80\n", "\n\xC2\xA0\n", "\n\n\t",
            };
            constexpr std::size_t k_chunk = 32768u;
            for (const std::string& run : ws_runs) {
                for (int delta : {-8, -3, -1, 0, 1, 3, 8}) {
                    const std::size_t prefix_len =
                        static_cast<std::size_t>(static_cast<std::ptrdiff_t>(k_chunk) + delta);
                    std::string doc(prefix_len, 'a');
                    for (std::size_t i = 15; i < prefix_len; i += 16) doc[i] = ' ';
                    doc += run;
                    doc.append(4096, 'b');

                    const std::vector<int32_t> full = hf_tok.encode(doc, false);
                    std::vector<WorkChunk> chunks;
                    split_ordinary_chunks(doc, 0u, 0u, Tokenizer::SplitRule::gpt4_o200k, chunks);
                    std::vector<int32_t> stitched;
                    for (const WorkChunk& c : chunks) {
                        const auto part = hf_tok.encode(
                            std::string_view(doc).substr(c.byte_begin, c.byte_end - c.byte_begin),
                            false);
                        stitched.insert(stitched.end(), part.begin(), part.end());
                    }
                    SEPPIA_TEST_CHECK(full == stitched);
                }
            }

            constexpr int k_threads = 8;
            std::barrier gate(k_threads);
            std::atomic<int> errs{0};
            std::vector<std::thread> threads;
            threads.reserve(k_threads);
            const std::string sample =
                "The quick brown fox jumps over the lazy dog.\n\t  1234567890 caf\xC3\xA9!";
            const std::vector<int32_t> ref_ids = hf_tok.encode(sample, false);
            for (int t = 0; t < k_threads; ++t) {
                threads.emplace_back([&] {
                    try {
                        gate.arrive_and_wait();
                        for (int i = 0; i < 60; ++i) {
                            const auto ids = hf_tok.encode(sample, false);
                            if (ids != ref_ids || hf_tok.decode(ids) != sample) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                            const auto g_ids = gguf_tok.encode(sample, false);
                            if (gguf_tok.decode(g_ids) != sample) {
                                errs.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    } catch (...) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            }
            for (std::thread& th : threads) th.join();
            SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
        }

        {
            const seppia::test::TempDir btmp("seppia_tok_boundary");
            const auto syms = byte_symbols();
            const auto base_byte_vocab = [&]() {
                Json v = Json::object();
                for (int b = 0; b < 256; ++b) v[syms[static_cast<std::size_t>(b)]] = b;
                return v;
            };
            const auto make_tok_json = [](Json vocab, Json added) {
                return Json{
                    {"model",
                     {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", Json::array()}}},
                    {"pre_tokenizer",
                     {{"type", "Sequence"},
                      {"pretokenizers",
                       Json::array({{{"type", "Split"},
                                     {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                                     {"behavior", "Isolated"},
                                     {"invert", false}},
                                    {{"type", "ByteLevel"},
                                     {"add_prefix_space", false},
                                     {"use_regex", false}}})}}},
                    {"decoder", {{"type", "ByteLevel"}}},
                    {"added_tokens", std::move(added)},
                }
                    .dump();
            };

            SEPPIA_TEST_THROWS(
                (void)Tokenizer::from_json(make_tok_json(
                    base_byte_vocab(),
                    Json::array({{{"id", -1}, {"content", "<bad>"}, {"special", true}}}))),
                std::invalid_argument);
            SEPPIA_TEST_THROWS(
                (void)Tokenizer::from_json(make_tok_json(
                    base_byte_vocab(),
                    Json::array({{{"id", 2147483647}, {"content", "<max>"}, {"special", true}}}))),
                std::invalid_argument);
            SEPPIA_TEST_THROWS(
                (void)Tokenizer::from_json(make_tok_json(
                    base_byte_vocab(),
                    Json::array({{{"id", 16777217}, {"content", "<big>"}, {"special", true}}}))),
                std::invalid_argument);

            const std::filesystem::path str_dir = btmp.child("bos_eos_str");
            std::filesystem::create_directories(str_dir);
            Json str_vocab = base_byte_vocab();
            str_vocab["<s>"] = 256;
            seppia::test::write_text_file(
                str_dir / "tokenizer.json",
                make_tok_json(
                    std::move(str_vocab),
                    Json::array({{{"id", 257}, {"content", "</s>"}, {"special", true}}})));
            seppia::test::write_text_file(str_dir / "tokenizer_config.json",
                                          R"({"bos_token":"<s>","eos_token":"</s>"})");
            const Tokenizer tok_str = Tokenizer::load(str_dir);
            SEPPIA_TEST_CHECK(tok_str.bos_token_id().has_value() && *tok_str.bos_token_id() == 256);
            SEPPIA_TEST_CHECK(tok_str.eos_token_id().has_value() && *tok_str.eos_token_id() == 257);

            const std::filesystem::path obj_dir = btmp.child("bos_eos_obj");
            std::filesystem::create_directories(obj_dir);
            seppia::test::write_text_file(
                obj_dir / "tokenizer.json",
                make_tok_json(base_byte_vocab(),
                              Json::array({{{"id", 256}, {"content", "<|bos|>"}, {"special", true}},
                                           {{"id", 257}, {"content", "<|eos|>"}, {"special", true}}})));
            seppia::test::write_text_file(
                obj_dir / "tokenizer_config.json",
                R"({"bos_token":{"content":"<|bos|>"},"eos_token":{"content":"<|eos|>"}})");
            const Tokenizer tok_obj = Tokenizer::load(obj_dir);
            SEPPIA_TEST_CHECK(tok_obj.bos_token_id().has_value() && *tok_obj.bos_token_id() == 256);
            SEPPIA_TEST_CHECK(tok_obj.eos_token_id().has_value() && *tok_obj.eos_token_id() == 257);

            const std::filesystem::path sp_gguf = btmp.child("sentencepiece_tok.gguf");
            seppia::test::GgufWriter spw;
            spw.header(0, 3);
            spw.kv_str("general.architecture", "qwen35");
            spw.kv_str("tokenizer.ggml.model", "llama");
            const std::vector<std::string> sp_toks = {"<unk>", "<s>", "</s>", "hello"};
            spw.kv_str_array("tokenizer.ggml.tokens", sp_toks);
            spw.emit_tensors(32);
            spw.write_to(sp_gguf);
            bool sp_threw = false;
            try {
                const seppia::weights::gguf::File gf(sp_gguf);
                (void)Tokenizer::from_gguf(gf);
            } catch (const std::exception& e) {
                const std::string m = e.what();
                sp_threw = m.find("SentencePiece") != std::string::npos ||
                           m.find("unsupported") != std::string::npos;
            }
            SEPPIA_TEST_CHECK(sp_threw);

            // from_vocab_merges + extra_added + Tokenizer::load(dir) vocab.json/merges.txt fallback
            {
                Json vm_vocab = base_byte_vocab();
                vm_vocab["he"] = 256;
                vm_vocab["ll"] = 257;
                vm_vocab["hell"] = 258;
                vm_vocab["hello"] = 259;
                const std::string merges = "#version: 0.2\nh e\nl l\nhe ll\nhell o\n";
                const std::string cfg =
                    R"({"added_tokens_decoder":{"260":{"content":"<|im_start|>","special":true}},"eos_token":"<|im_end|>"})";
                const std::array<std::pair<std::string_view, int32_t>, 1> extra = {
                    std::pair<std::string_view, int32_t>{"<|im_end|>", 261},
                };
                const Tokenizer vm_tok =
                    Tokenizer::from_vocab_merges(vm_vocab.dump(), merges, cfg, extra);
                const auto ids = vm_tok.encode("<|im_start|>hello<|im_end|>", true);
                SEPPIA_TEST_EQ(ids.size(), std::size_t{3});
                SEPPIA_TEST_EQ(ids[0], 260);
                SEPPIA_TEST_EQ(ids[1], 259);
                SEPPIA_TEST_EQ(ids[2], 261);
                SEPPIA_TEST_EQ(vm_tok.decode(ids), "<|im_start|>hello<|im_end|>");

                Json hash_vocab = base_byte_vocab();
                const std::string hash_sym = syms[static_cast<std::size_t>('#')];
                hash_vocab[hash_sym + hash_sym] = 256;
                const std::string hash_merges = hash_sym + " " + hash_sym + "\n";
                const Tokenizer hash_tok =
                    Tokenizer::from_vocab_merges(hash_vocab.dump(), hash_merges, "");
                const auto hash_ids = hash_tok.encode("##", true);
                SEPPIA_TEST_EQ(hash_ids.size(), std::size_t{1});
                SEPPIA_TEST_EQ(hash_ids[0], 256);
                SEPPIA_TEST_EQ(hash_tok.decode(hash_ids), "##");
                const Tokenizer hash_head_tok = Tokenizer::from_vocab_merges(
                    hash_vocab.dump(), "\xEF\xBB\xBF#version: 0.2\n" + hash_merges, "");
                const auto hash_head_ids = hash_head_tok.encode("##", true);
                SEPPIA_TEST_EQ(hash_head_ids.size(), std::size_t{1});
                SEPPIA_TEST_EQ(hash_head_ids[0], 256);
                SEPPIA_TEST_EQ(hash_head_tok.decode(hash_head_ids), "##");
                SEPPIA_TEST_THROWS(
                    (void)Tokenizer::from_vocab_merges(hash_vocab.dump(), "#version\n"),
                    std::invalid_argument);

                const Tokenizer json_extra = Tokenizer::from_json(
                    make_tok_json(base_byte_vocab(), Json::array()), extra);
                SEPPIA_TEST_CHECK(json_extra.token_id("<|im_end|>").has_value() &&
                                  *json_extra.token_id("<|im_end|>") == 261);

                const std::filesystem::path vm_dir = btmp.child("vocab_merges_dir");
                std::filesystem::create_directories(vm_dir);
                seppia::test::write_text_file(vm_dir / "vocab.json", vm_vocab.dump());
                seppia::test::write_text_file(vm_dir / "merges.txt", merges);
                seppia::test::write_text_file(
                    vm_dir / "tokenizer_config.json",
                    R"({"added_tokens_decoder":{"260":{"content":"<|im_start|>","special":true},"261":{"content":"<|im_end|>","special":true}},"eos_token":"<|im_end|>"})");
                const Tokenizer loaded_vm = Tokenizer::load(vm_dir);
                SEPPIA_TEST_CHECK(loaded_vm.eos_token_id().has_value() &&
                                  *loaded_vm.eos_token_id() == 261);
                SEPPIA_TEST_EQ(loaded_vm.encode("hello", false), std::vector<int32_t>{259});

                SEPPIA_TEST_THROWS((void)Tokenizer::from_vocab_merges("{}", merges),
                                   std::invalid_argument);
                SEPPIA_TEST_THROWS((void)Tokenizer::from_vocab_merges(vm_vocab.dump(), "badline\n"),
                                   std::invalid_argument);
                const std::array<std::pair<std::string_view, int32_t>, 1> bad_extra = {
                    std::pair<std::string_view, int32_t>{"<bad>", -1},
                };
                SEPPIA_TEST_THROWS(
                    (void)Tokenizer::from_vocab_merges(vm_vocab.dump(), merges, "", bad_extra),
                    std::invalid_argument);
            }
        }
    });
}
