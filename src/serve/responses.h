#pragma once

#include "serve/openai.h"
#include "text/chat.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace seppia::serve {

// Translate an OpenAI Responses API request body into a Chat Completions body.
Json responses_to_chat_body(const Json& body, const Json& history = Json());

// Build the non-streaming Responses API payload from a finished completion.
Json responses_json(std::string_view id, int64_t created, std::string_view model_id,
                    const text::Completion& result, int input_tokens, int output_tokens,
                    std::string_view status, int cached_tokens = 0,
                    std::string_view incomplete_reason = "", int reasoning_tokens = 0);

// Frame one SSE event (`event: <type>` + `data: {...}`).
std::string responses_sse(std::string_view type, Json payload);

std::string new_response_id();
std::string new_item_id(std::string_view prefix);

}  // namespace seppia::serve