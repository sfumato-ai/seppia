#include "text/chat.h"
#include "text/grammar.h"
#include "test_chat_format.h"
#include "test_support.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia::text;

bool bit_allowed(const std::vector<uint32_t>& words, int32_t id) {
    return (words[static_cast<std::size_t>(id >> 5)] & (uint32_t{1} << (id & 31))) != 0u;
}

bool accept_sequence(seppia::TokenConstraint& c, const Tokenizer& tok, std::string_view text) {
    const std::vector<int32_t> ids = tok.encode(text, true);
    for (const int32_t id : ids) {
        if (!c.try_accept(id)) return false;
    }
    return true;
}

void test_json_object_and_leading_whitespace() {
    const ChatFormat fmt = seppia::test::make_qwen_chat_format();
    GrammarEngine engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(c != nullptr);
    SEPPIA_TEST_CHECK(c->is_active());

    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));

    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];
    const int32_t digit4 = fmt.tokenizer().encode("4", false)[0];
    const int32_t letter_s = fmt.tokenizer().encode("S", false)[0];
    const int32_t nl = fmt.tokenizer().encode("\n", false)[0];
    SEPPIA_TEST_CHECK(bit_allowed(mask, lbrace));
    SEPPIA_TEST_CHECK(bit_allowed(mask, nl));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, digit4));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, letter_s));

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n\n{\"a\": 1, \"b\": [true]}<|im_end|>"));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(!c->try_accept(lbrace));
}

void test_issue37_schema_and_special_exclusion() {
    const ChatFormat fmt = seppia::test::make_qwen_chat_format();
    GrammarEngine engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_schema;
    rf.is_strict = true;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "occasion": {
                "type": "array",
                "items": {"type": "string", "enum": ["party", "festival", "wedding", "birthday"]},
                "minItems": 1,
                "maxItems": 3
            }
        },
        "required": ["occasion"],
        "additionalProperties": false
    })";

    auto c = engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(c->is_active());

    const int mark = c->checkpoint();
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n\n{\"occasion\": [\"party\", \"wedding\"]}<|im_end|>"));
    c->rollback_to(mark);
    SEPPIA_TEST_CHECK(c->is_active());

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": []}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": [\"astronaut\"]}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(
        *c, fmt.tokenizer(), "{\"occasion\": [\"party\", \"festival\", \"wedding\", \"birthday\"]}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": [\"party\"], \"extra\": 1}<|im_end|>"));
    c->rollback_to(mark);

    ResponseFormat str_rf{};
    str_rf.kind = ResponseFormatKind::json_schema;
    str_rf.is_strict = true;
    str_rf.schema_json = R"({"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"],"additionalProperties":false})";
    auto sc = engine.create_constraint(str_rf, prefill);
    SEPPIA_TEST_CHECK(accept_sequence(*sc, fmt.tokenizer(), "{\"msg\":\"hello"));
    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32) + 2;
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0xFFFFFFFFu);
    SEPPIA_TEST_CHECK(sc->fill_bitmask(mask.data(), words));

    const auto think_open = fmt.tokenizer().token_id("<think>");
    const auto think_close = fmt.tokenizer().token_id("</think>");
    const auto tool_open = fmt.tokenizer().token_id("<tool_call>");
    SEPPIA_TEST_CHECK(think_open.has_value() && !bit_allowed(mask, *think_open));
    SEPPIA_TEST_CHECK(think_close.has_value() && !bit_allowed(mask, *think_close));
    SEPPIA_TEST_CHECK(tool_open.has_value() && !bit_allowed(mask, *tool_open));
    SEPPIA_TEST_EQ(mask[static_cast<std::size_t>(words - 1)], 0u);
    SEPPIA_TEST_EQ(mask[static_cast<std::size_t>(words - 2)], 0u);
}

void test_think_trigger_and_rollback() {
    const ChatFormat fmt = seppia::test::make_qwen_chat_format();
    GrammarEngine engine(fmt);
    const int32_t think_start = *fmt.tokenizer().token_id("<think>");
    const int32_t think_end = *fmt.tokenizer().token_id("</think>");

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, std::vector<int32_t>{think_start});
    SEPPIA_TEST_CHECK(!c->is_active());

    const int dormant_mark = c->checkpoint();
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "Let me think about this..."));
    SEPPIA_TEST_CHECK(!c->is_active());

    c->accept(think_end);
    SEPPIA_TEST_CHECK(c->is_active());
    const int active_mark = c->checkpoint();

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n{\"k\":"));
    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "not_json"));

    c->rollback_to(active_mark);
    SEPPIA_TEST_CHECK(c->is_active());
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "{\"ok\":true}<|im_end|>"));

    c->rollback_to(dormant_mark);
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "Still thinking</think>{\"x\":2}<|im_end|>"));
    SEPPIA_TEST_CHECK(!c->is_active());
}

void test_inkling_trigger_and_soft_stop() {
    const ChatFormat fmt = seppia::test::make_inkling_chat_format("{{ messages[0].content }}");
    GrammarEngine engine(fmt);

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, {});
    SEPPIA_TEST_CHECK(!c->is_active());

    SEPPIA_TEST_CHECK(accept_sequence(
        *c, fmt.tokenizer(), "<|message_model|><|content_thinking|>reasoning<|end_message|><|message_model|>"));
    SEPPIA_TEST_CHECK(!c->is_active());

    c->accept(*fmt.tokenizer().token_id(k_content_text));
    SEPPIA_TEST_CHECK(c->is_active());

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "{\"n\":7}<|end_message|>"));
    SEPPIA_TEST_CHECK(c->is_active());

    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
    const int32_t end_sampling = *fmt.tokenizer().token_id(k_end_sampling);
    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];
    SEPPIA_TEST_CHECK(bit_allowed(mask, end_sampling));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, lbrace));

    const int mark = c->checkpoint();
    SEPPIA_TEST_CHECK(!c->try_accept(lbrace));
    SEPPIA_TEST_CHECK(c->try_accept(end_sampling));
    SEPPIA_TEST_CHECK(!c->is_active());
    c->rollback_to(mark);
    SEPPIA_TEST_CHECK(c->is_active());
}

void test_invalid_schema_throws() {
    const ChatFormat fmt = seppia::test::make_qwen_chat_format();
    GrammarEngine engine(fmt);
    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_schema;
    rf.schema_json = "{not valid json";

    bool threw = false;
    try {
        (void)engine.create_constraint(rf, {});
    } catch (const GrammarError&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

}  // namespace

int main() {
    return seppia::test::run("text_grammar", [] {
        test_json_object_and_leading_whitespace();
        test_issue37_schema_and_special_exclusion();
        test_think_trigger_and_rollback();
        test_inkling_trigger_and_soft_stop();
        test_invalid_schema_throws();
    });
}
