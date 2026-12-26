#pragma once

#include "text/chat.h"

#include <string_view>

namespace seppia::models::nemotronh {

inline constexpr std::string_view k_turn_start = "<|im_start|>";
inline constexpr std::string_view k_turn_end = "<|im_end|>";

const text::ChatDialect& chat_dialect() noexcept;

}  // namespace seppia::models::nemotronh
