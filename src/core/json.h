#pragma once

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace seppia::parse {

inline constexpr int k_default_json_max_depth = 64;
inline constexpr std::size_t k_default_json_max_bytes = std::size_t{64} << 20;

template <class JsonT = nlohmann::json>
[[nodiscard]] JsonT json_checked(std::string_view raw, int max_depth = k_default_json_max_depth,
                                 std::size_t max_bytes = k_default_json_max_bytes) {
    if (max_bytes > 0 && raw.size() > max_bytes) {
        throw std::runtime_error("JSON payload exceeds maximum size limit");
    }
    if (!check_json_depth(raw, max_depth)) {
        throw std::runtime_error("JSON nesting depth exceeds maximum limit");
    }
    return JsonT::parse(raw);
}

template <class JsonT = nlohmann::json>
[[nodiscard]] std::optional<JsonT> try_json_checked(
    std::string_view raw, int max_depth = k_default_json_max_depth,
    std::size_t max_bytes = k_default_json_max_bytes) {
    if (max_bytes > 0 && raw.size() > max_bytes) return std::nullopt;
    if (!check_json_depth(raw, max_depth)) return std::nullopt;
    JsonT parsed = JsonT::parse(raw.begin(), raw.end(), nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    return parsed;
}

}  // namespace seppia::parse
