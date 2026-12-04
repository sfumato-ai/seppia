#pragma once

#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::cli::warm {

using Json = nlohmann::ordered_json;

struct Plan {
    Json tools = Json::array();
    Json messages = Json::array();
    Json effort;
    bool vary_tail = false;
};

Plan preset(std::string_view name);
Plan load(const std::filesystem::path& file);
std::vector<int32_t> prefix(const text::ChatFormat& fmt, const Plan& plan);
uint64_t digest(std::span<const int32_t> ids) noexcept;

}
