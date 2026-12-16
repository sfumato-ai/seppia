#pragma once

#include "models/inkling2/arch.h"
#include "text/chat.h"

#include <string_view>

namespace seppia::models::inkling2 {

inline constexpr std::string_view k_message_model = "<|message_model|>";
inline constexpr std::string_view k_message_user = "<|message_user|>";
inline constexpr std::string_view k_message_system = "<|message_system|>";
inline constexpr std::string_view k_message_tool = "<|message_tool|>";
inline constexpr std::string_view k_content_text = "<|content_text|>";
inline constexpr std::string_view k_content_thinking = "<|content_thinking|>";
inline constexpr std::string_view k_content_image = "<|content_image|>";
inline constexpr std::string_view k_image_placeholder = "<|unused_200054|>";
inline constexpr std::string_view k_content_invoke_tool_json = "<|content_invoke_tool_json|>";
inline constexpr std::string_view k_content_invoke_tool_text = "<|content_invoke_tool_text|>";
inline constexpr std::string_view k_content_tool_error = "<|content_tool_error|>";
inline constexpr std::string_view k_end_message = "<|end_message|>";
inline constexpr std::string_view k_end_sampling = "<|content_model_end_sampling|>";
inline constexpr std::string_view k_endoftext = "<|endoftext|>";

const text::ChatDialect& chat_dialect() noexcept;

}
