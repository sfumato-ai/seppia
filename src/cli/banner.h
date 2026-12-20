#pragma once

#include "seppia/engine.h"

#include <string>
#include <string_view>

namespace seppia::cli {

bool banner_uses_colour(bool is_tty) noexcept;
std::string format_banner(const LiveStats& stats, std::string_view url, bool is_tty);
void print_banner(const LiveStats& stats, std::string_view url, bool is_tty);

}
