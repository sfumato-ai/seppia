#pragma once

#include <nlohmann/json.hpp>

#include <string_view>

namespace seppia::cli::opencode {

using Json = nlohmann::ordered_json;

enum class Agent { build, plan };

std::string_view system_prompt() noexcept;
Json tools(Agent agent);

}
