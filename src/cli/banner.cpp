#include "cli/banner.h"

#include "core/host/check.h"
#include "core/host/parse.h"
#include "seppia/draft.h"
#include "seppia/kv.h"

#include <array>
#include <cstdio>
#include <string>

namespace seppia::cli {
namespace {

constexpr std::string_view k_ochre_open = "\x1b[38;2;214;160;82m";
constexpr std::string_view k_ansi_reset = "\x1b[0m";

constexpr std::array<std::string_view, 5> k_wordmark = {
    "    ___  ___ _ __  _ __ (_) __ _      .     ",
    "   / __|/ _ \\ '_ \\| '_ \\| |/ _` |    ( )    ",
    "   \\__ \\  __/ |_) | |_) | | (_| |  .  '     ",
    "   |___/\\___| .__/| .__/|_|\\__,_| ( )       ",
    "             |_|   |_|             '",
};

constexpr std::size_t k_dense_label_cells = 24;

std::string elide_ascii(std::string text, std::size_t cells) {
    if (text.size() <= cells) return text;
    text.resize(cells > 3 ? cells - 3 : 0);
    text += "...";
    return text;
}

std::string format_commas(int value) {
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

std::string short_gpu_name(std::string_view name) {
    constexpr std::string_view k_prefix = "NVIDIA GeForce ";
    if (name.starts_with(k_prefix)) name.remove_prefix(k_prefix.size());
    return name.empty() ? std::string("unknown GPU") : std::string(name);
}

std::string format_gb(std::size_t bytes) {
    char buf[32];
    const double gb = static_cast<double>(bytes) / 1e9;
    std::snprintf(buf, sizeof(buf), "%.1f GB", gb);
    return buf;
}

std::string drafter_label(const LiveStats& stats) {
    if (!stats.drafter_label.empty()) return stats.drafter_label;
    switch (stats.drafter) {
        case draft::Kind::dspark:  return "DSpark drafter";
        case draft::Kind::dflash2: return "DFlash2 drafter";
        case draft::Kind::mtp:     return "MTP drafter";
        case draft::Kind::suffix:  return "Suffix drafter";
        case draft::Kind::hybrid: return "DSpark + Suffix drafter";
        case draft::Kind::none:   return "no drafter";
    }
    SEPPIA_UNREACHABLE();
}

std::string parking_label(const tier::Stats& parking) {
    if (parking.host.has_value() && parking.host->budget_bytes > 0) {
        std::string s = "parking " + format_gb(parking.host->budget_bytes);
        if (parking.disk.has_value() && parking.disk->budget_bytes > 0) {
            s += " + disk";
        }
        return s;
    }
    if (parking.disk.has_value() && parking.disk->budget_bytes > 0) {
        return "parking disk " + format_gb(parking.disk->budget_bytes);
    }
    return "parking off";
}

}

std::string format_banner(const LiveStats& stats, std::string_view url, bool is_tty) {
    char ready_buf[32];
    std::snprintf(ready_buf, sizeof(ready_buf), "%.1f s", stats.ready_s);

    const std::string dense_label =
        elide_ascii(stats.dense_summary.empty() ? stats.precision_name
                                                : parse::ascii_upper(stats.dense_summary),
                    k_dense_label_cells);
    const std::string_view kv_label = kv::name_of(stats.kv_format);

    const std::array<std::string, 4> info = {
        stats.model_id + " \xc2\xb7 ready in " + ready_buf,
        short_gpu_name(stats.gpu_name) + " \xc2\xb7 " + format_commas(stats.max_ctx_tokens) +
            " tokens \xc2\xb7 " + dense_label + " + " + std::string(kv_label),
        drafter_label(stats) + " \xc2\xb7 " + parking_label(stats.parking),
        std::string(url),
    };

    std::string out;
    if (!is_tty) {
        for (const std::string& line : info) {
            out += line;
            out += '\n';
        }
        return out;
    }

    for (std::size_t i = 0; i < k_wordmark.size(); ++i) {
        out.append(k_ochre_open);
        out.append(k_wordmark[i]);
        out.append(k_ansi_reset);
        if (i < info.size()) out.append(info[i]);
        out += '\n';
    }
    return out;
}

void print_banner(const LiveStats& stats, std::string_view url, bool is_tty) {
    const std::string text = format_banner(stats, url, is_tty);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fflush(stdout);
}

}
