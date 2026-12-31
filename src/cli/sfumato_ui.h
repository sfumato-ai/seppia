#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::cli {

namespace palette {
inline constexpr std::string_view smoke700 = "\x1b[38;2;57;52;49m";
inline constexpr std::string_view smoke600 = "\x1b[38;2;89;84;80m";
inline constexpr std::string_view smoke500 = "\x1b[38;2;132;127;122m";
inline constexpr std::string_view smoke400 = "\x1b[38;2;163;157;152m";
inline constexpr std::string_view smoke300 = "\x1b[38;2;200;195;189m";
inline constexpr std::string_view bone100 = "\x1b[38;2;244;239;231m";
inline constexpr std::string_view bone_bold = "\x1b[1;38;2;244;239;231m";
inline constexpr std::string_view ok = "\x1b[38;2;162;186;158m";
inline constexpr std::string_view warn = "\x1b[38;2;214;160;82m";
inline constexpr std::string_view err = "\x1b[38;2;210;120;110m";
inline constexpr std::string_view reset = "\x1b[0m";
inline constexpr std::string_view sfumato_mark =
    "\x1b[38;2;132;127;122m\xe2\x96\x91"
    "\x1b[38;2;163;157;152m\xe2\x96\x92"
    "\x1b[38;2;200;195;189m\xe2\x96\x93"
    "\x1b[38;2;244;239;231m\xe2\x96\x88\x1b[0m";
}

inline constexpr int k_mark_rows = 5;
inline constexpr std::string_view k_mark_blank = "               ";

bool has_colour() noexcept;

std::string bayer_row(int row, bool is_colour);
std::string sfumato_bar(float fraction, int width, bool is_colour);
std::string sfumato_wave_bar(double elapsed_s, int width, bool is_colour);
std::string clip_ansi(std::string_view text, int max_cols);
std::string format_load_line(int done, int total, double elapsed_s, std::string_view label,
                             bool is_colour, int width = 24);

std::string short_gpu_name(std::string_view name);
std::string format_commas(long long value);
std::string gib_number(double bytes);
std::string format_gb(std::size_t bytes);
std::string strip_kv_token(std::string_view precision);

inline std::string pad_label(std::string_view label, std::size_t width) {
    std::string out(label);
    if (out.size() < width) out.append(width - out.size(), ' ');
    return out;
}

}
