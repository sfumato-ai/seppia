#include "serve/responses.h"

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

bool blank_text(std::string_view text) {
    for (const char c : text) {
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') return false;
    }
    return true;
}

std::string json_text(const Json& value) {
    if (value.is_string()) return value.get<std::string>();
    return dump(value);
}

Json content_parts(const Json& content) {
    if (content.is_string()) return content;
    if (!content.is_array()) return Json("");
    Json parts = Json::array();
    for (const Json& part : content) {
        if (part.is_string()) {
            parts.push_back(Json{{"type", "text"}, {"text", part.get<std::string>()}});
            continue;
        }
        if (!part.is_object()) continue;
        const std::string type = part.value("type", "");
        if (type == "input_text" || type == "output_text" || type == "text") {
            parts.push_back(Json{{"type", "text"}, {"text", part.value("text", "")}});
        } else if (type == "input_image" || type == "image" || type == "image_url") {
            Json url = part.contains("image_url") ? part["image_url"] : Json(part.value("url", ""));
            if (url.is_string()) url = Json{{"url", url}};
            parts.push_back(Json{{"type", "image_url"}, {"image_url", url}});
        }
    }
    return parts;
}

// Chat-Completions-style assistant tool call from a Responses `function_call` item.
Json chat_tool_call(const Json& item) {
    Json fn = Json::object();
    fn["name"] = item.value("name", "");
    fn["arguments"] = item.value("arguments", "{}");
    Json call = Json::object();
    const Json* call_id = field(item, "call_id");
    if (call_id != nullptr && call_id->is_string()) call["id"] = *call_id;
    const Json* id = field(item, "id");
    if (call_id == nullptr && id != nullptr && id->is_string()) call["id"] = *id;
    call["type"] = "function";
    call["function"] = std::move(fn);
    return call;
}

Json convert_messages(const Json& body) {
    Json messages = Json::array();
    const Json* instructions = field(body, "instructions");
    if (instructions != nullptr && instructions->is_string() && !instructions->get<std::string>().empty()) {
        messages.push_back(Json{{"role", "system"}, {"content", instructions->get<std::string>()}});
    }
    const Json* input = field(body, "input");
    if (input == nullptr) return messages;
    if (input->is_string()) {
        messages.push_back(Json{{"role", "user"}, {"content", input->get<std::string>()}});
        return messages;
    }
    if (!input->is_array()) return messages;

    for (const Json& item : *input) {
        if (item.is_string()) {
            messages.push_back(Json{{"role", "user"}, {"content", item.get<std::string>()}});
            continue;
        }
        if (!item.is_object()) continue;
        const std::string type = item.value("type", "");
        if (type == "function_call_output") {
            Json msg = Json::object();
            msg["role"] = "tool";
            const Json* call_id = field(item, "call_id");
            if (call_id != nullptr && call_id->is_string()) msg["tool_call_id"] = *call_id;
            const Json* output = field(item, "output");
            msg["content"] = output != nullptr ? json_text(*output) : std::string();
            messages.push_back(std::move(msg));
        } else if (type == "function_call") {
            Json call = chat_tool_call(item);
            if (!messages.empty() && messages.back().value("role", "") == "assistant" &&
                messages.back().contains("tool_calls") && !messages.back().contains("content")) {
                messages.back()["tool_calls"].push_back(std::move(call));
            } else {
                Json msg = Json::object();
                msg["role"] = "assistant";
                msg["content"] = nullptr;
                msg["tool_calls"] = Json::array({std::move(call)});
                messages.push_back(std::move(msg));
            }
        } else {
            const Json* role = field(item, "role");
            const Json* content = field(item, "content");
            if (role == nullptr || !role->is_string()) continue;
            Json msg = Json::object();
            msg["role"] = *role;
            if (content != nullptr) msg["content"] = content_parts(*content);
            const Json* calls = field(item, "tool_calls");
            if (calls != nullptr && calls->is_array()) msg["tool_calls"] = *calls;
            messages.push_back(std::move(msg));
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
        if (tool.value("type", "") != "function") continue;  // built-in tools are not executable here
        if (tool.contains("function")) {
            tools.push_back(tool);
            continue;
        }
        Json fn = Json::object();
        for (const auto& [key, value] : tool.items()) {
            if (key == "type") continue;
            fn[key] = value;
        }
        tools.push_back(Json{{"type", "function"}, {"function", std::move(fn)}});
    }
    return tools;
}

Json convert_tool_choice(const Json& body) {
    const Json* choice = field(body, "tool_choice");
    if (choice == nullptr) return nullptr;
    if (choice->is_string()) return *choice;
    if (choice->is_object()) {
        const std::string type = choice->value("type", "");
        if (type == "function") {
            Json fn = Json::object();
            if (choice->contains("function")) {
                fn = (*choice)["function"];
            } else {
                fn["name"] = choice->value("name", "");
            }
            return Json{{"type", "function"}, {"function", std::move(fn)}};
        }
    }
    return nullptr;
}

}  // namespace

std::string new_response_id() { return "resp_" + hex_id(24); }

std::string new_item_id(std::string_view prefix) { return std::string(prefix) + hex_id(24); }

std::string responses_hint(const Json& body) {
    std::string hint;
    const Json* choice = field(body, "tool_choice");
    if (choice != nullptr) {
        if (choice->is_string() && choice->get<std::string>() == "required") {
            hint += "You must call one of the provided functions in this turn.";
        } else if (choice->is_object() && choice->value("type", "") == "function") {
            std::string name;
            if (choice->contains("function") && (*choice)["function"].is_object()) {
                name = (*choice)["function"].value("name", "");
            } else {
                name = choice->value("name", "");
            }
            if (!name.empty()) hint += "You must call the function " + name + " in this turn.";
        }
    }
    const Json* text = field(body, "text");
    if (text != nullptr && text->is_object() && text->contains("format")) {
        const Json& format = (*text)["format"];
        if (format.is_object() && format.value("type", "") == "json_schema" && format.contains("schema")) {
            if (!hint.empty()) hint += "\n";
            hint += "Return only JSON that validates this JSON Schema: ";
            hint += dump(format["schema"]);
        }
    }
    return hint;
}

Json responses_to_chat_body(const Json& body, const Json& history) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    Json chat = Json::object();
    Json messages = Json::array();
    if (history.is_array()) {
        for (const Json& message : history) messages.push_back(message);
    }
    for (Json& message : convert_messages(body)) messages.push_back(std::move(message));
    const std::string hint = responses_hint(body);
    if (!hint.empty()) {
        messages.push_back(Json{{"role", "system"}, {"content", hint}});
    }
    chat["messages"] = std::move(messages);
    const Json* model = field(body, "model");
    if (model != nullptr) chat["model"] = *model;
    const Json tools = convert_tools(body);
    if (!tools.empty()) {
        chat["tools"] = tools;
        const Json choice = convert_tool_choice(body);
        if (!choice.is_null()) chat["tool_choice"] = choice;
        const Json* parallel = field(body, "parallel_tool_calls");
        if (parallel != nullptr) chat["parallel_tool_calls"] = *parallel;
    }
    for (const char* key : {"temperature", "top_p", "stream", "user", "seed", "stop", "top_k"}) {
        const Json* value = field(body, key);
        if (value != nullptr) chat[key] = *value;
    }
    if (const Json* max_out = field(body, "max_output_tokens");
        max_out != nullptr && max_out->is_number()) {
        chat["max_tokens"] = *max_out;
    }
    const Json* reasoning = field(body, "reasoning");
    if (reasoning != nullptr && reasoning->is_object() && reasoning->contains("effort")) {
        Json effort = (*reasoning)["effort"];
        if (effort.is_string() && effort.get<std::string>() == "off") effort = "none";
        chat["reasoning_effort"] = std::move(effort);
    }
    return chat;
}

Json responses_json(std::string_view id, int64_t created, std::string_view model_id,
                    const text::Completion& result, int input_tokens, int output_tokens,
                    std::string_view status, int cached_tokens, std::string_view incomplete_reason,
                    int reasoning_tokens) {
    Json output = Json::array();
    if (!result.reasoning_content.empty()) {
        Json item = Json::object();
        item["id"] = "rs_" + hex_id(24);
        item["type"] = "reasoning";
        item["summary"] = Json::array({Json{{"type", "summary_text"}, {"text", result.reasoning_content}}});
        output.push_back(std::move(item));
    }
    if (!result.tool_calls.empty() ? !blank_text(result.content) : true) {
        Json text = result.content;
        Json item = Json::object();
        item["id"] = "msg_" + hex_id(24);
        item["type"] = "message";
        item["status"] = "completed";
        item["role"] = "assistant";
        item["content"] = Json::array({Json{{"type", "output_text"}, {"text", std::move(text)}, {"annotations", Json::array()}}});
        output.push_back(std::move(item));
    }
    for (const text::ToolCall& call : result.tool_calls) {
        Json item = Json::object();
        item["id"] = "fc_" + hex_id(24);
        item["type"] = "function_call";
        item["status"] = "completed";
        item["call_id"] = call.id;
        item["name"] = call.name;
        item["arguments"] = call.arguments;
        output.push_back(std::move(item));
    }
    Json response = Json::object();
    response["id"] = std::string(id);
    response["object"] = "response";
    response["created_at"] = created;
    response["status"] = std::string(status);
    response["model"] = std::string(model_id);
    response["output"] = std::move(output);
    response["output_text"] = result.content;
    response["parallel_tool_calls"] = true;
    response["tool_choice"] = "auto";
    response["tools"] = Json::array();
    response["usage"] = Json{
        {"input_tokens", input_tokens},
        {"output_tokens", output_tokens},
        {"total_tokens", input_tokens + output_tokens},
        {"input_tokens_details", Json{{"cached_tokens", cached_tokens}}},
        {"output_tokens_details", Json{{"reasoning_tokens", reasoning_tokens}}},
    };
    if (!incomplete_reason.empty()) {
        response["incomplete_details"] = Json{{"reason", std::string(incomplete_reason)}};
    }
    return response;
}

std::string responses_sse(std::string_view type, Json payload) {
    std::string out;
    out.append("event: ").append(type).append("\n");
    out.append("data: ").append(dump(payload)).append("\n\n");
    return out;
}

}  // namespace seppia::serve