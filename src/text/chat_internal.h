#pragma once

#include "text/chat.h"
#include "text/jinja.h"
#include "text/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace seppia::text::detail {

struct RenderCache;
struct AddedTokenIndex;

enum class ContentTokenKind : uint8_t {
    thinking = 0,
    content,
    tool_json,
    tool_tag,
    tool_token,
};

struct FormatData {
    Tokenizer tokenizer;
    JinjaTemplate chat_template;
    ChatDialect dialect;
    int32_t turn_open_id = -1;
    int32_t turn_close_id = -1;
    int32_t text_channel_id = -1;
    int32_t thinking_channel_id = -1;
    int32_t tool_json_channel_id = -1;
    int32_t think_open_id = -1;
    int32_t think_close_id = -1;
    int32_t tool_open_id = -1;
    int32_t tool_close_id = -1;
    int32_t tool_args_id = -1;
    int32_t tool_call_id_id = -1;
    int32_t message_sep_id = -1;
    int32_t image_placeholder_id = -1;
    std::unordered_set<int32_t> stop_ids;
    std::vector<int32_t> grammar_hard_stop_ids;
    std::vector<int32_t> trigger_sequence;
    std::vector<int32_t> structured_trigger_sequence;
    std::unordered_map<int32_t, ContentTokenKind> content_kind;
    std::unique_ptr<RenderCache> cache;
    std::unique_ptr<AddedTokenIndex> added_index;

    FormatData(Tokenizer tok, JinjaTemplate tmpl, ChatDialect d);
    ~FormatData() noexcept;
    FormatData(const FormatData&) = delete;
    FormatData& operator=(const FormatData&) = delete;

    ChatFraming framing() const noexcept { return dialect.framing; }

    ToolFraming effective_tool_framing() const noexcept {
        if (dialect.tool_framing != ToolFraming::structured_channel) return dialect.tool_framing;
        if (dialect.framing == ChatFraming::inline_tags && dialect.tag_tools.active()) {
            return ToolFraming::inline_xml;
        }
        return ToolFraming::structured_channel;
    }

    std::string_view think_open_tag() const noexcept {
        return dialect.think_open.empty() ? std::string_view("<think>") : dialect.think_open;
    }
    std::string_view think_close_tag() const noexcept {
        return dialect.think_close.empty() ? std::string_view("</think>") : dialect.think_close;
    }
    std::string_view tool_open_tag() const noexcept {
        return dialect.tool_open.empty() ? std::string_view("<tool_call>") : dialect.tool_open;
    }
    std::string_view tool_close_tag() const noexcept {
        return dialect.tool_close.empty() ? std::string_view("</tool_call>") : dialect.tool_close;
    }
};

inline const nlohmann::ordered_json* get_field(const nlohmann::ordered_json& object,
                                               const char* key) {
    if (!object.is_object()) return nullptr;
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

inline bool is_none(const nlohmann::ordered_json* v) noexcept {
    return v == nullptr || v->is_null();
}

inline std::size_t partial_tag_suffix(std::string_view input, std::string_view tag) noexcept {
    if (tag.size() <= 1 || input.empty()) return 0;
    const std::size_t max_len = std::min(input.size(), tag.size() - 1);
    for (std::size_t len = max_len; len > 0; --len) {
        if (input.compare(input.size() - len, len, tag.data(), len) == 0) return len;
    }
    return 0;
}

inline std::string_view lstrip_unicode(std::string_view input) {
    const std::string_view core = unicode::py_strip(input);
    return core.empty() ? core : input.substr(static_cast<std::size_t>(core.data() - input.data()));
}

inline std::string_view lstrip_ascii_spaces(std::string_view input) noexcept {
    while (!input.empty() &&
           (input.front() == ' ' || input.front() == '\t' || input.front() == '\r' ||
            input.front() == '\n')) {
        input.remove_prefix(1);
    }
    return input;
}

}  // namespace seppia::text::detail
