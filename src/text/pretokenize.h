#pragma once

#include "text/tokenizer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace seppia::text {

using PieceCallback = void (*)(void* ctx, std::span<const std::string_view> pieces);

const std::array<std::uint16_t, 128>& ascii_class_table() noexcept;
std::uint16_t classify_codepoint(std::int32_t cp) noexcept;

void scan_pieces(std::string_view text, Tokenizer::SplitRule rule, PieceCallback emit, void* ctx);

}  // namespace seppia::text
