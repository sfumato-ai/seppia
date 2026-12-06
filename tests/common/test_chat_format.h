#pragma once

#include "qwen4_template.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace seppia::test {

inline constexpr std::string_view k_test_split_regex =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

inline constexpr std::array<std::string_view, 14> k_inkling_specials = {
    text::k_endoftext,
    text::k_message_user,
    text::k_message_model,
    text::k_message_system,
    text::k_message_tool,
    text::k_content_text,
    text::k_content_image,
    text::k_image_placeholder,
    text::k_end_sampling,
    text::k_content_thinking,
    text::k_end_message,
    text::k_content_tool_error,
    text::k_content_invoke_tool_json,
    text::k_content_invoke_tool_text,
};

inline constexpr std::array<std::string_view, 10> k_qwen_specials = {
    text::k_endoftext,
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
};

inline text::ChatFormat make_chat_format(std::span<const std::string_view> specials,
                                         std::string_view chat_template) {
    using Json = nlohmann::json;
    Json vocab = Json::object();
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        vocab[text::unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
    }

    Json added = Json::array();
    std::int32_t next_id = 256;
    for (const std::string_view tok : specials) {
        added.push_back(Json{{"id", next_id++},
                             {"content", std::string(tok)},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
    }

    const Json root = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", std::string(k_test_split_regex)}}},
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

    return text::ChatFormat::from_parts(text::Tokenizer::from_json(root.dump()),
                                        std::string(chat_template));
}

inline text::ChatFormat make_chat_format(std::initializer_list<std::string_view> specials,
                                         std::string_view chat_template) {
    return make_chat_format(std::span<const std::string_view>(specials.begin(), specials.size()),
                            chat_template);
}

inline text::ChatFormat make_inkling_chat_format(std::string_view chat_template) {
    return make_chat_format(k_inkling_specials, chat_template);
}

inline text::ChatFormat make_qwen_chat_format() {
    return make_chat_format(k_qwen_specials, k_qwen4_chat_template);
}

}  // namespace seppia::test
