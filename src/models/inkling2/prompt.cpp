#include "models/inkling2/prompt.h"

namespace seppia::models::inkling2 {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "inkling2",
        .framing = text::ChatFraming::structured_header,
        .effort_policy = text::EffortPolicy::passthrough,
        .strip_generation_tags = false,
        .require_template = false,
        .add_generation_prompt = false,
        .normalize_content_parts = false,
        .trim_stream_text = false,
        .probe_token = k_message_model,
        .probe_token_alt = {},
        .turn_open = k_message_model,
        .turn_close = k_end_message,
        .text_channel = k_content_text,
        .thinking_channel = k_content_thinking,
        .tool_json_channel = k_content_invoke_tool_json,
        .tool_text_channel = k_content_invoke_tool_text,
        .tool_error_channel = k_content_tool_error,
        .think_open = "<think>",
        .think_close = "</think>",
        .tool_open = {},
        .tool_close = {},
        .required_stops = {k_end_sampling, k_endoftext, k_message_user, k_message_system, k_message_tool},
        .optional_stops = {},
        .grammar_hard_stops = {k_end_sampling, k_endoftext},
        .image_placeholder = k_image_placeholder,
        .fallback_image_placeholder_id = k_image_placeholder_token_id,
    };
    return k_dialect;
}

}
