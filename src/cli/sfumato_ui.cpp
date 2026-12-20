#include "cli/sfumato_ui.h"

#include "core/os.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace seppia::cli {
namespace {

constexpr double k_gib = 1024.0 * 1024.0 * 1024.0;

constexpr std::array<std::string_view, 5> k_colour_tones = {
    palette::smoke700, palette::smoke600, palette::smoke500, palette::smoke300, palette::bone100,
};

constexpr std::array<std::string_view, 5> k_colour_glyphs = {
    "\xc2\xb7", "\xe2\x96\x91", "\xe2\x96\x92", "\xe2\x96\x93", "\xe2\x96\x88",
};

constexpr std::array<char, 5> k_ascii_glyphs = {'.', ':', '=', '=', '#'};

std::vector<std::uint8_t> bar_levels(float fraction, int width) {
    std::vector<std::uint8_t> lv(static_cast<std::size_t>(std::max(0, width)), 0);
    const float f = std::clamp(fraction, 0.0f, 1.0f);
    if (width <= 0 || f <= 0.0001f) return lv;
    if (f >= 0.9999f) {
        std::fill(lv.begin(), lv.end(), std::uint8_t{4});
        return lv;
    }
    const float lead = f * static_cast<float>(width);
    for (int i = 0; i < width; ++i) {
        const float d = lead - static_cast<float>(i) - 0.5f;
        lv[static_cast<std::size_t>(i)] =
            d > 1.5f ? 4 : (d > 0.5f ? 3 : (d > -0.5f ? 2 : (d > -1.5f ? 1 : 0)));
    }
    return lv;
}

std::vector<std::uint8_t> wave_levels(double elapsed_s, int width) {
    std::vector<std::uint8_t> lv(static_cast<std::size_t>(std::max(0, width)), 0);
    if (width <= 0) return lv;
    const double span = static_cast<double>(std::max(1, width - 1));
    const double phase = std::fmod(std::max(0.0, elapsed_s) * 10.0, 2.0 * span);
    const double center = phase <= span ? phase : (2.0 * span - phase);
    for (int i = 0; i < width; ++i) {
        const double d = std::abs(static_cast<double>(i) - center);
        lv[static_cast<std::size_t>(i)] =
            d < 1.2 ? 4 : (d < 2.4 ? 3 : (d < 3.6 ? 2 : (d < 4.8 ? 1 : 0)));
    }
    return lv;
}

std::string render_levels(const std::vector<std::uint8_t>& levels, bool is_colour) {
    if (levels.empty()) return {};
    if (!is_colour) {
        std::string out;
        out.reserve(levels.size());
        for (const std::uint8_t raw : levels) {
            out += k_ascii_glyphs[std::min<std::size_t>(raw, 4)];
        }
        return out;
    }
    std::string out;
    out.reserve(levels.size() * 24 + 8);
    int prev = -1;
    for (const std::uint8_t raw : levels) {
        const int lv = std::min<int>(raw, 4);
        if (lv != prev) {
            out += k_colour_tones[static_cast<std::size_t>(lv)];
            prev = lv;
        }
        out += k_colour_glyphs[static_cast<std::size_t>(lv)];
    }
    out += palette::reset;
    return out;
}

}

bool has_colour() noexcept {
    return os::is_tty_stdout() && os::env_var("NO_COLOR").empty() && os::enable_vt_output()
           && os::enable_utf8_output();
}

std::string bayer_row(int row, bool is_colour) {
    if (row < 0 || row >= k_mark_rows) return std::string(k_mark_blank);
    if (!is_colour) {
        return (row & 1) == 0 ? std::string("  . : = +###   ") : std::string("   : = +####   ");
    }
    std::string out;
    out.reserve(128);
    if ((row & 1) == 0) {
        out += "  ";
        out += palette::smoke600;
        out += "\xc2\xb7 ";
        out += palette::smoke500;
        out += "\xe2\x96\x91 ";
        out += palette::smoke400;
        out += "\xe2\x96\x92 ";
        out += palette::smoke300;
        out += "\xe2\x96\x93";
        out += palette::bone100;
        out += "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88";
    } else {
        out += "   ";
        out += palette::smoke500;
        out += "\xe2\x96\x91 ";
        out += palette::smoke400;
        out += "\xe2\x96\x92 ";
        out += palette::smoke300;
        out += "\xe2\x96\x93";
        out += palette::bone100;
        out += "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88";
    }
    out += palette::reset;
    out += "   ";
    return out;
}

std::string sfumato_bar(float fraction, int width, bool is_colour) {
    return render_levels(bar_levels(fraction, width), is_colour);
}

std::string sfumato_wave_bar(double elapsed_s, int width, bool is_colour) {
    return render_levels(wave_levels(elapsed_s, width), is_colour);
}

std::string clip_ansi(std::string_view text, int max_cols) {
    if (max_cols <= 0) return {};
    std::string out;
    out.reserve(text.size() + 8);
    int cols = 0;
    bool clipped = false;
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
            const std::size_t start = i;
            i += 2;
            while (i < text.size() && !(text[i] >= '@' && text[i] <= '~')) ++i;
            if (i < text.size()) ++i;
            out.append(text.substr(start, i - start));
            continue;
        }
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        std::size_t len = 1;
        if ((lead & 0xE0) == 0xC0) len = 2;
        else if ((lead & 0xF0) == 0xE0) len = 3;
        else if ((lead & 0xF8) == 0xF0) len = 4;
        len = std::min(len, text.size() - i);
        if (cols >= max_cols) {
            clipped = true;
            break;
        }
        out.append(text.substr(i, len));
        i += len;
        ++cols;
    }
    if (clipped) out += palette::reset;
    return out;
}

std::string format_load_line(int done, int total, double elapsed_s, std::string_view label,
                             bool is_colour, int width) {
    const double shown_s = std::max(0.0, elapsed_s);
    char elapsed_buf[32];
    std::snprintf(elapsed_buf, sizeof(elapsed_buf), "%.1f s", shown_s);

    std::string bar;
    std::string count_str;
    std::string eta_str;
    if (total > 0) {
        const int clamped = std::clamp(done, 0, total);
        const float frac = static_cast<float>(clamped) / static_cast<float>(total);
        bar = sfumato_bar(frac, width, is_colour);
        char cbuf[32];
        std::snprintf(cbuf, sizeof(cbuf), "%d/%d", clamped, total);
        count_str = cbuf;
        if (clamped > 0 && clamped < total && shown_s > 0.05) {
            const double est_s = std::max(shown_s, shown_s / static_cast<double>(frac));
            char ebuf[32];
            std::snprintf(ebuf, sizeof(ebuf), " / ~%.1f s", est_s);
            eta_str = ebuf;
        }
    } else {
        bar = sfumato_wave_bar(shown_s, width, is_colour);
    }

    std::string out;
    if (!is_colour) {
        out = ".:=# loading    " + bar + "   ";
        if (!count_str.empty()) out += count_str + " layers | ";
        out += elapsed_buf;
        out += eta_str;
        if (!label.empty()) {
            out += " | ";
            out += label;
        }
        return out;
    }

    out.reserve(256);
    out += palette::sfumato_mark;
    out += ' ';
    out += palette::bone100;
    out += "loading   ";
    out += palette::reset;
    out += ' ';
    out += bar;
    out += "   ";
    if (!count_str.empty()) {
        out += palette::bone100;
        out += count_str;
        out += palette::reset;
        out += ' ';
        out += palette::smoke500;
        out += "layers";
        out += palette::reset;
        out += ' ';
        out += palette::smoke600;
        out += "\xc2\xb7";
        out += palette::reset;
        out += ' ';
    }
    out += palette::bone100;
    out += elapsed_buf;
    out += palette::reset;
    if (!eta_str.empty()) {
        out += palette::smoke500;
        out += eta_str;
        out += palette::reset;
    }
    if (!label.empty()) {
        out += ' ';
        out += palette::smoke600;
        out += "\xc2\xb7";
        out += palette::reset;
        out += ' ';
        out += palette::smoke300;
        out += label;
        out += palette::reset;
    }
    return out;
}

std::string short_gpu_name(std::string_view name) {
    constexpr std::string_view k_geforce = "NVIDIA GeForce ";
    constexpr std::string_view k_nvidia = "NVIDIA ";
    if (name.starts_with(k_geforce)) {
        name.remove_prefix(k_geforce.size());
    } else if (name.starts_with(k_nvidia)) {
        name.remove_prefix(k_nvidia.size());
    }
    return name.empty() ? std::string("unknown GPU") : std::string(name);
}

std::string format_commas(long long value) {
    const std::string raw = std::to_string(value);
    std::string out;
    out.reserve(raw.size() + raw.size() / 3);
    const std::size_t n = raw.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (i > 0 && raw[i - 1] != '-' && (n - i) % 3 == 0) out += ',';
        out += raw[i];
    }
    return out;
}

std::string gib_number(double bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", bytes / k_gib);
    return buf;
}

std::string format_gb(std::size_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f GB", static_cast<double>(bytes) / k_gib);
    return buf;
}


std::string strip_kv_token(std::string_view precision) {
    std::string out;
    std::size_t i = 0;
    while (i < precision.size()) {
        while (i < precision.size() && precision[i] == ' ') ++i;
        const std::size_t start = i;
        while (i < precision.size() && precision[i] != ' ') ++i;
        const std::string_view tok = precision.substr(start, i - start);
        if (tok.empty() || tok.starts_with("kv=")) continue;
        if (!out.empty()) out += ' ';
        out.append(tok);
    }
    return out;
}

}
