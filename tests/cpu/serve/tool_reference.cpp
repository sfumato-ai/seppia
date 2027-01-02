#include "serve/openai.h"
#include "serve/protocol.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace {

using namespace seppia;
using Json = serve::Json;

Json tool(const std::string& name, bool deferred) {
    Json t{{"name", name},
           {"description", "describes " + name},
           {"input_schema", {{"type", "object"}, {"properties", Json::object()}}}};
    if (deferred) t["defer_loading"] = true;
    return t;
}

void search_turn(const std::string& id, std::vector<std::string> names, Json& messages) {
    messages.push_back({{"role", "assistant"},
                        {"content", Json::array({{{"type", "tool_use"},
                                                  {"id", id},
                                                  {"name", "ToolSearch"},
                                                  {"input", Json::object()}}})}});
    Json refs = Json::array();
    for (const std::string& n : names) {
        refs.push_back({{"type", "tool_reference"}, {"tool_name", n}});
    }
    messages.push_back({{"role", "user"},
                        {"content", Json::array({{{"type", "tool_result"},
                                                  {"tool_use_id", id},
                                                  {"content", std::move(refs)}}})}});
}

Json request(Json messages) {
    return {{"model", "m"},
            {"max_tokens", 16},
            {"tools", Json::array({tool("ToolSearch", false), tool("alpha", true),
                                   tool("beta", true), tool("gamma", true), tool("Read", false)})},
            {"messages", std::move(messages)}};
}

std::vector<std::string> names(const Json& chat) {
    std::vector<std::string> out;
    for (const Json& t : chat.at("tools")) out.push_back(t.at("function").at("name"));
    return out;
}

bool rejects(const Json& body) {
    try {
        (void)serve::anthropic_to_chat_body(body);
    } catch (const serve::BadRequest&) {
        return true;
    }
    return false;
}

void test_unreferenced_deferred_tools_are_not_rendered() {
    const Json chat = serve::anthropic_to_chat_body(
        request(Json::array({{{"role", "user"}, {"content", "hi"}}})));
    SEPPIA_TEST_CHECK((names(chat) == std::vector<std::string>{"ToolSearch", "Read"}));
}

void test_references_load_tools_in_discovery_order() {
    Json messages = Json::array({{{"role", "user"}, {"content", "hi"}}});
    search_turn("toolu_1", {"gamma"}, messages);
    const Json first = serve::anthropic_to_chat_body(request(messages));
    SEPPIA_TEST_CHECK((names(first) == std::vector<std::string>{"ToolSearch", "Read", "gamma"}));
    SEPPIA_TEST_CHECK(!first.at("tools").back().contains("defer_loading"));
    SEPPIA_TEST_CHECK(first.at("messages").back().at("content").get<std::string>().find("gamma") !=
                      std::string::npos);

    search_turn("toolu_2", {"alpha", "gamma", "unknown"}, messages);
    const Json second = serve::anthropic_to_chat_body(request(messages));
    SEPPIA_TEST_CHECK(
        (names(second) == std::vector<std::string>{"ToolSearch", "Read", "gamma", "alpha"}));
}

void test_rendered_prompt_contains_only_loaded_tools() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    Json messages = Json::array({{{"role", "user"}, {"content", "hi"}}});
    search_turn("toolu_1", {"beta"}, messages);
    const serve::ChatRequest req =
        serve::parse_request(serve::anthropic_to_chat_body(request(messages)), fmt, 8192);
    const std::string prompt = fmt.tokenizer().decode(req.prompt_ids);
    SEPPIA_TEST_CHECK(prompt.find("describes beta") != std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find("describes alpha") == std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find("describes gamma") == std::string::npos);
    SEPPIA_TEST_CHECK(prompt.find("describes beta") < prompt.find("<|im_start|>user"));
}

void test_malformed_input_is_rejected() {
    Json messages = Json::array({{{"role", "user"}, {"content", "hi"}}});
    search_turn("toolu_1", {"alpha"}, messages);
    Json bad = request(messages);
    bad["messages"].back()["content"][0]["content"][0].erase("tool_name");
    SEPPIA_TEST_CHECK(rejects(bad));
    bad.erase("tools");
    SEPPIA_TEST_CHECK(rejects(bad));

    Json bad_flag = request(messages);
    bad_flag["tools"][1]["defer_loading"] = "yes";
    SEPPIA_TEST_CHECK(rejects(bad_flag));
}

}  // namespace

int main() {
    test_unreferenced_deferred_tools_are_not_rendered();
    test_references_load_tools_in_discovery_order();
    test_rendered_prompt_contains_only_loaded_tools();
    test_malformed_input_is_rejected();
    return 0;
}
