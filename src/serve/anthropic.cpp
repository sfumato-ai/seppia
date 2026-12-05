#include "serve/anthropic.h"

#include <random>
#include <string>

namespace seppia::serve {
namespace {

constexpr char k_hex[] = "0123456789abcdef";

std::string hex_id(std::size_t n) {
    thread_local std::mt19937_64 rng{std::random_device{}() ^
                                     (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
    std::string out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(k_hex[rng() & 15]);
    return out;
}

const Json* field(const Json& object, const char* key) {
    if (!object.is_object()) return nullptr;
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

std::string text_of(const Json& content) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return {};
    std::string out;
    for (const Json& part : content) {
        if (part.is_string()) {
            out += part.get<std::string>();
        } else if (part.is_object() && part.value("type", "") == "text") {
            out += part.value("text", "");
        }
    }
    return out;
}

Json system_message(const Json& body) {
    const Json* system = field(body, "system");
    if (system == nullptr) return Json();
    const std::string text = text_of(*system);
    if (text.empty()) return Json();
    return Json{{"role", "system"}, {"content", text}};
}

// One Anthropic content block that is an image -> Chat Completions image part.
Json image_part(const Json& block) {
    const Json* source = field(block, "source");
    if (source == nullptr || !source->is_object()) return Json();
    const std::string type = source->value("type", "");
    if (type == "base64") {
        const std::string media = source->value("media_type", "image/png");
        const std::string data = source->value("data", "");
        return Json{{"type", "image_url"},
                    {"image_url", Json{{"url", "data:" + media + ";base64," + data}}}};
    }
    if (type == "url") {
        return Json{{"type", "image_url"}, {"image_url", Json{{"url", source->value("url", "")}}}};
    }
    return Json();
}

Json convert_messages(const Json& body, bool& has_tools) {
    Json messages = Json::array();
    const Json sys = system_message(body);
    if (!sys.is_null()) messages.push_back(sys);

    const Json* input = field(body, "messages");
    if (input == nullptr || !input->is_array()) return messages;

    for (const Json& message : *input) {
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "user");
        const Json* content = field(message, "content");

        if (role == "assistant") {
            std::string text;
            Json calls = Json::array();
            if (content != nullptr && content->is_array()) {
                for (const Json& block : *content) {
                    if (!block.is_object()) continue;
                    const std::string type = block.value("type", "");
                    if (type == "text") {
                        text += block.value("text", "");
                    } else if (type == "tool_use") {
                        Json fn = Json{{"name", block.value("name", "")},
                                       {"arguments", dump(block.contains("input") ? block["input"]
                                                                                  : Json::object())}};
                        Json call = Json{{"id", block.value("id", "")},
                                         {"type", "function"},
                                         {"function", std::move(fn)}};
                        calls.push_back(std::move(call));
                        has_tools = true;
                    }
                }
            } else if (content != nullptr) {
                text = text_of(*content);
            }
            Json msg = Json::object();
            msg["role"] = "assistant";
            msg["content"] = text;
            if (!calls.empty()) msg["tool_calls"] = std::move(calls);
            messages.push_back(std::move(msg));
            continue;
        }

        // user (or tool results inside a user turn)
        Json parts = Json::array();
        if (content != nullptr && content->is_array()) {
            for (const Json& block : *content) {
                if (!block.is_object()) continue;
                const std::string type = block.value("type", "");
                if (type == "text") {
                    parts.push_back(Json{{"type", "text"}, {"text", block.value("text", "")}});
                } else if (type == "image") {
                    const Json part = image_part(block);
                    if (!part.is_null()) parts.push_back(part);
                } else if (type == "tool_result") {
                    Json tool = Json::object();
                    tool["role"] = "tool";
                    tool["tool_call_id"] = block.value("tool_use_id", "");
                    tool["content"] = text_of(block.contains("content") ? block["content"]
                                                                        : Json(""));
                    messages.push_back(std::move(tool));
                    has_tools = true;
                }
            }
        } else if (content != nullptr) {
            parts.push_back(Json{{"type", "text"}, {"text", text_of(*content)}});
        }
        if (!parts.empty()) {
            messages.push_back(Json{{"role", "user"}, {"content", std::move(parts)}});
        }
    }
    return messages;
}

Json convert_tools(const Json& body) {
    Json tools = Json::array();
    const Json* src = field(body, "tools");
    if (src == nullptr || !src->is_array()) return tools;
    for (const Json& tool : *src) {
        if (!tool.is_object()) continue;
        Json fn = Json::object();
        fn["name"] = tool.value("name", "");
        if (tool.contains("description")) fn["description"] = tool["description"];
        fn["parameters"] = tool.contains("input_schema") ? tool["input_schema"]
                                                         : Json{{"type", "object"}};
        tools.push_back(Json{{"type", "function"}, {"function", std::move(fn)}});
    }
    return tools;
}

Json convert_tool_choice(const Json& body) {
    const Json* choice = field(body, "tool_choice");
    if (choice == nullptr || !choice->is_object()) return nullptr;
    const std::string type = choice->value("type", "");
    if (type == "any") return Json("required");
    if (type == "auto") return Json("auto");
    if (type == "none") return Json("none");
    if (type == "tool") {
        Json fn = Json::object();
        fn["name"] = choice->value("name", "");
        return Json{{"type", "function"}, {"function", std::move(fn)}};
    }
    return nullptr;
}

std::string stop_reason(const text::Completion& result) {
    if (!result.tool_calls.empty()) return "tool_use";
    if (result.finish_reason.has_value() && *result.finish_reason == "length") return "max_tokens";
    return "end_turn";
}

}  // namespace

std::string new_message_id() { return "msg_" + hex_id(24); }

Json anthropic_to_chat_body(const Json& body) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    bool history_tools = false;
    Json chat = Json::object();
    chat["messages"] = convert_messages(body, history_tools);
    const Json* declared = field(body, "tools");
    const bool has_tools = history_tools ||
                           (declared != nullptr && declared->is_array() && !declared->empty());
    if (const Json* model = field(body, "model")) chat["model"] = *model;
    if (has_tools) {
        const Json tools = convert_tools(body);
        if (!tools.empty()) {
            chat["tools"] = tools;
            const Json choice = convert_tool_choice(body);
            if (!choice.is_null()) chat["tool_choice"] = choice;
        }
    }
    const Json* max_tokens = field(body, "max_tokens");
    if (max_tokens != nullptr && max_tokens->is_number()) chat["max_tokens"] = *max_tokens;
    for (const char* key : {"temperature", "top_p", "top_k", "stream"}) {
        if (const Json* value = field(body, key)) chat[key] = *value;
    }
    if (const Json* stop = field(body, "stop_sequences");
        stop != nullptr && stop->is_array() && !stop->empty()) {
        chat["stop"] = *stop;
    }
    return chat;
}

Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens, int output_tokens,
                            bool include_reasoning) {
    Json content = Json::array();
    if (include_reasoning && !result.reasoning_content.empty()) {
        content.push_back(Json{{"type", "thinking"}, {"thinking", result.reasoning_content}});
    }
    if (!result.content.empty()) {
        content.push_back(Json{{"type", "text"}, {"text", result.content}});
    }
    for (const text::ToolCall& call : result.tool_calls) {
        Json input = Json::object();
        try {
            const Json parsed = Json::parse(call.arguments);
            if (parsed.is_object()) input = parsed;
        } catch (const Json::exception&) {
        }
        content.push_back(Json{{"type", "tool_use"},
                               {"id", call.id},
                               {"name", call.name},
                               {"input", std::move(input)}});
    }
    Json message = Json::object();
    message["id"] = std::string(id);
    message["type"] = "message";
    message["role"] = "assistant";
    message["model"] = std::string(model_id);
    message["content"] = std::move(content);
    message["stop_reason"] = stop_reason(result);
    message["stop_sequence"] = nullptr;
    message["usage"] = Json{{"input_tokens", input_tokens}, {"output_tokens", output_tokens}};
    return message;
}

std::string anthropic_sse(std::string_view type, Json payload) {
    std::string out;
    out.append("event: ").append(type).append("\n");
    out.append("data: ").append(dump(payload)).append("\n\n");
    return out;
}

}  // namespace seppia::serve