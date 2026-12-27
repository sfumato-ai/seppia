#pragma once

#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>

namespace seppia::text {

struct ParamKind {
    bool is_string = false;
    bool is_nullable = false;
};

struct ToolSchemaView {
    const nlohmann::ordered_json* schema = nullptr;
    const nlohmann::ordered_json* root = nullptr;
};

[[nodiscard]] ToolSchemaView find_tool_param_schema(const nlohmann::ordered_json& tools,
                                                    std::string_view function,
                                                    std::string_view param);

[[nodiscard]] bool tool_has_schema_properties(const nlohmann::ordered_json& tools,
                                              std::string_view function);

[[nodiscard]] ParamKind classify_tool_param(const nlohmann::ordered_json& tools,
                                            std::string_view function, std::string_view param,
                                            std::optional<bool> attr = std::nullopt);

[[nodiscard]] bool may_be_nullable_literal(std::string_view raw,
                                           const TagToolSpec& spec) noexcept;

[[nodiscard]] std::string collapse_repeated_tool_name(const nlohmann::ordered_json& tools,
                                                      std::string_view name);

[[nodiscard]] std::string coerce_tool_args(const nlohmann::ordered_json& tools,
                                           std::string_view function, std::string_view param,
                                           std::string_view raw, bool force_non_string = false);

}  // namespace seppia::text
