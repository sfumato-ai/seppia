#include "models/muse_glimmer/prompt.h"

namespace seppia::models::muse_glimmer {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "muse_glimmer",
        .framing = text::ChatFraming::recipient_header,
        .effort_policy = text::EffortPolicy::four_tier_lmhx,
        .strip_generation_tags = false,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = false,
        .trim_stream_text = false,
        .strip_leading_newline_after_think = false,
        .probe_token = k_start_token,
        .probe_token_alt = k_message_token,
        .turn_open = k_start_token,
        .turn_close = k_eom_token,
        .text_channel = "user",
        .thinking_channel = "self",
        .tool_json_channel = {},
        .tool_text_channel = "commentary",
        .tool_error_channel = {},
        .think_open = {},
        .think_close = {},
        .tool_open = "<atem:function_calls>",
        .tool_close = "</atem:function_calls>",
        .required_stops = {k_eos_token, k_eot_token},
        .optional_stops = {},
        .grammar_hard_stops = {k_eos_token, k_eot_token},
        .image_placeholder = k_image_token,
        .fallback_image_placeholder_id = k_image_token_id,
        .fallback_template = {},
        .required_template_tokens = {},
        .tag_tools =
            {
                .invoke_open = "<atem:invoke name=\"",
                .invoke_name_close = "\">",
                .invoke_close = "</atem:invoke>",
                .param_open = "<atem:parameter name=\"",
                .param_name_close = "\">",
                .param_close = "</atem:parameter>",
                .param_string_true_attr = {},
                .param_string_false_attr = {},
                .unwrap_param_newlines = false,
                .collapse_repeated_invoke_name = true,
            },
        .tool_framing = text::ToolFraming::inline_xml,
        .tool_args_sep = {},
        .tool_call_id_sep = {},
        .thinking_channel_alt = {},
        .recipient_prefix = k_recipient_prefix,
        .message_sep = k_message_token,
        .header_modifier_prefix = " constrain=",
        .structured_output_header = k_structured_output_header,
        .allow_bare_recipient_switch = true,
        .inject_json_schema_in_system = true,
        .image_start = "<|image_start|>",
        .image_end = "<|image_end|>",
    };
    return k_dialect;
}

}  // namespace seppia::models::muse_glimmer
