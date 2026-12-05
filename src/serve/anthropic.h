#pragma once

#include "serve/openai.h"
#include "text/chat.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace seppia::serve {

// Translate an Anthropic Messages API request into a Chat Completions body.
Json anthropic_to_chat_body(const Json& body);

// Build a non-streaming Anthropic message payload from a finished completion.
Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens, int output_tokens,
                            bool include_reasoning = false);

// Anthropic SSE frame: `event: <type>\ndata: {...}\n\n`.
std::string anthropic_sse(std::string_view type, Json payload);

std::string new_message_id();

}  // namespace seppia::serve