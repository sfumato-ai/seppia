#include "models/nemotronh/prompt.h"

namespace seppia::models::nemotronh {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect dialect = [] {
        text::ChatDialect d{};
        d.name = "nemotronh";
        d.framing = text::ChatFraming::inline_tags;
        d.require_template = true;
        d.add_generation_prompt = true;
        d.normalize_content_parts = true;
        d.trim_stream_text = true;
        d.probe_token = k_turn_start;
        d.probe_token_alt = k_turn_end;
        d.think_open = "<think>";
        d.think_close = "</think>";
        d.tool_open = "<tool_call>";
        d.tool_close = "</tool_call>";
        d.required_stops = {k_turn_end, "</s>"};
        d.tag_tools.invoke_open = "<function=";
        d.tag_tools.invoke_name_close = ">";
        d.tag_tools.invoke_close = "</function>";
        d.tag_tools.param_open = "<parameter=";
        d.tag_tools.param_name_close = ">";
        d.tag_tools.param_close = "</parameter>";
        return d;
    }();
    return dialect;
}

}  // namespace seppia::models::nemotronh
