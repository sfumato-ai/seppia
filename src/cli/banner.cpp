#include "cli/banner.h"

#include "cli/args.h"
#include "cli/sfumato_ui.h"
#include "core/check.h"
#include "core/parse.h"
#include "seppia/draft.h"
#include "seppia/kv.h"

#include <array>
#include <cstdio>
#include <string>
#include <utility>

namespace seppia::cli {
namespace {

constexpr int k_label_width = 9;

std::string elide_ascii(std::string text, std::size_t cells) {
    if (text.size() <= cells) return text;
    text.resize(cells > 3 ? cells - 3 : 0);
    text += "...";
    return text;
}

std::string drafter_label(const LiveStats& stats) {
    if (!stats.drafter_label.empty()) return stats.drafter_label;
    switch (stats.drafter) {
        case draft::Kind::dspark:  return "DSpark drafter";
        case draft::Kind::dflash2: return "DFlash2 drafter";
        case draft::Kind::mtp:     return "MTP drafter";
        case draft::Kind::suffix:  return "Suffix drafter";
        case draft::Kind::hybrid:  return "DSpark + Suffix drafter";
        case draft::Kind::none:    return "no drafter";
    }
    SEPPIA_UNREACHABLE();
}

std::string parking_label(const tier::Stats& parking) {
    if (parking.host.has_value() && parking.host->budget_bytes > 0) {
        std::string s = "parking " + format_gb(parking.host->budget_bytes);
        if (parking.disk.has_value() && parking.disk->budget_bytes > 0) s += " + disk";
        return s;
    }
    if (parking.disk.has_value() && parking.disk->budget_bytes > 0) {
        return "parking disk " + format_gb(parking.disk->budget_bytes);
    }
    return "parking off";
}

std::string pad_label(std::string_view label) {
    std::string out(label);
    if (out.size() < static_cast<std::size_t>(k_label_width)) {
        out.append(static_cast<std::size_t>(k_label_width) - out.size(), ' ');
    }
    return out;
}

}

std::string format_banner(const LiveStats& stats, std::string_view url, bool is_tty) {
    const std::string_view sep = is_tty ? " \xc2\xb7 " : " | ";
    char ready_buf[32];
    std::snprintf(ready_buf, sizeof(ready_buf), "%.1f s", stats.ready_s);

    const bool per_layer_dense = stats.dense_summary.find(':') != std::string::npos;
    const std::string raw_dense =
        (stats.dense_summary.empty() || (per_layer_dense && !stats.precision_name.empty()))
            ? strip_kv_token(stats.precision_name)
            : parse::ascii_upper(stats.dense_summary);
    const std::string dense_label = elide_ascii(raw_dense, 36);
    const std::string_view kv_label = kv::name_of(stats.kv_format);

    std::string model_val = stats.model_id;
    if (!dense_label.empty()) {
        model_val += sep;
        model_val += dense_label;
    }
    model_val += sep;
    model_val += "kv ";
    model_val += kv_label;

    std::string gpu_val = short_gpu_name(stats.gpu_name);
    if (stats.gpu_cc > 0 && stats.vram_total_bytes > 0) {
        gpu_val += " (sm_" + std::to_string(stats.gpu_cc) + ", " +
                   format_gb(stats.vram_total_bytes) + ")";
    } else if (stats.vram_total_bytes > 0) {
        gpu_val += " (" + format_gb(stats.vram_total_bytes) + ")";
    }
    gpu_val += sep;
    gpu_val += format_commas(stats.max_ctx_tokens);
    gpu_val += " tok";

    const std::array<std::pair<std::string_view, std::string>, 5> fields = {{
        {"model", std::move(model_val)},
        {"gpu", std::move(gpu_val)},
        {"drafter", drafter_label(stats) + std::string(sep) + parking_label(stats.parking)},
        {"listen", std::string(url)},
        {"license", std::string("BUSL-1.1 (free < $1M)") + std::string(sep) + "enterprise@scrapegraphai.com"},
    }};

    std::string out;
    out += bayer_row(0, is_tty);
    if (is_tty) {
        out += palette::bone_bold;
        out += "sfumato \xc2\xb7 seppia v";
        out += k_version;
        out += palette::reset;
        out += "  ";
        out += palette::smoke400;
        out += "ready in ";
        out += ready_buf;
        out += palette::reset;
    } else {
        out += "sfumato - seppia v";
        out += k_version;
        out += "  ready in ";
        out += ready_buf;
    }
    out += '\n';

    for (std::size_t i = 0; i < fields.size(); ++i) {
        out += bayer_row(static_cast<int>(i + 1), is_tty);
        const std::string lbl = pad_label(fields[i].first);
        if (is_tty) {
            out += palette::smoke500;
            out += lbl;
            out += palette::reset;
            out += "  ";
            out += (fields[i].first == "license" ? palette::smoke400 : palette::bone100);
            out += fields[i].second;
            out += palette::reset;
        } else {
            out += lbl;
            out += "  ";
            out += fields[i].second;
        }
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
