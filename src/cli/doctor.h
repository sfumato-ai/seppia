#pragma once

#include "cli/history.h"
#include "cli/sfumato_ui.h"
#include "core/os.h"
#include "seppia/gpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli::doctor {

struct BuildInfo {
    std::string cuda_toolkit;
    bool l2_hints = false;
    std::string l2_hints_reason;

    static BuildInfo from(int cuda_toolkit_version, bool l2_hints_on) {
        return {
            gpu::format_cuda_version(cuda_toolkit_version),
            l2_hints_on,
            l2_hints_on ? std::string{} : gpu::l2_hints_build_off_reason(cuda_toolkit_version),
        };
    }

    nlohmann::ordered_json to_json() const {
        nlohmann::ordered_json out = {
            {"cuda_toolkit", cuda_toolkit},
            {"l2_hints", l2_hints},
        };
        if (!l2_hints && !l2_hints_reason.empty()) out["l2_hints_reason"] = l2_hints_reason;
        return out;
    }

    std::string l2_status() const {
        if (l2_hints) return "on";
        return "off (" + (l2_hints_reason.empty() ? std::string("unknown") : l2_hints_reason) + ")";
    }
};

struct CacheFile {
    std::string name;
    std::uint64_t bytes = 0;
};

struct CacheEntry {
    std::string key;
    std::string label;
    std::filesystem::path dir;
    bool exists = false;
    bool writable = false;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::vector<CacheFile> files;
};

struct ModelReport {
    bool requested = false;
    bool exists = false;
    bool ok = false;
    bool is_gguf = false;
    std::filesystem::path requested_path;
    std::filesystem::path resolved_path;
    std::string family;
    std::string error;
    bool has_config = false;
    bool has_tokenizer = false;
    std::string tokenizer;
    std::string chat_template;
    bool has_mtp = false;
    std::string mtp;
    std::filesystem::path dflash2_path;
    std::filesystem::path mmproj_path;
    std::string ple_env;
};

struct HistoryReport {
    std::filesystem::path opencode_dir;
    history::OpencodeSchema opencode_schema = history::OpencodeSchema::none;
    bool has_opencode_db = false;
    bool has_opencode_storage = false;
    std::string opencode_error;

    std::filesystem::path claude_dir;
    bool has_claude = false;
    std::string claude_error;

    std::filesystem::path suffix_corpus_env;
    uint64_t suffix_corpus_tokens = 0;
    uint64_t suffix_corpus_entries = 0;
    std::string suffix_corpus_error;

    std::filesystem::path default_suffix_corpus;
    uint64_t default_suffix_corpus_tokens = 0;
    uint64_t default_suffix_corpus_entries = 0;
    std::string default_suffix_corpus_error;

    bool opencode_ok() const noexcept { return opencode_error.empty(); }
    bool claude_ok() const noexcept { return claude_error.empty(); }
    bool suffix_corpus_env_ok() const noexcept {
        return !suffix_corpus_env.empty() && suffix_corpus_error.empty();
    }
    bool is_healthy() const noexcept {
        return opencode_error.empty() && claude_error.empty() && suffix_corpus_error.empty() &&
               default_suffix_corpus_error.empty();
    }
};

struct Report {
    std::string version;
    BuildInfo build{};
    bool has_sm120a_build = false;

    bool cuda_ok = false;
    int device = 0;
    std::string gpu_name;
    std::string gpu_error;
    int cc = 0;
    int sms = 0;
    std::string support_status = "unknown";
    std::uint64_t vram_free_bytes = 0;
    std::uint64_t vram_total_bytes = 0;
    int driver_version = 0;
    int runtime_version = 0;
    bool has_fp8 = false;
    bool has_pdl = false;
    bool has_sm120a = false;
    bool has_l2_evict_first = false;
    std::string l2_evict_first_reason;
    std::uint64_t l2_bytes = 0;
    std::uint64_t mem_bw_gbps = 0;

    std::uint64_t ram_total_bytes = 0;
    std::uint64_t ram_avail_bytes = 0;

    ModelReport model{};
    std::vector<CacheEntry> caches;
    HistoryReport history{};

    bool is_healthy() const noexcept { return cuda_ok && (!model.requested || model.ok); }
};

namespace detail {

inline std::string fmt_gb_u64(std::uint64_t bytes) {
    char buf[64];
    const int n = std::snprintf(
        buf, sizeof(buf), "%.1f GB",
        static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    if (n <= 0) return "0.0 GB";
    return std::string(buf, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1));
}

inline std::string pad_label(std::string_view label, std::size_t width) {
    std::string out(label);
    if (out.size() < width) out.append(width - out.size(), ' ');
    return out;
}

inline nlohmann::ordered_json gpu_report_json(const Report& r) {
    const std::string drv = gpu::format_cuda_version(r.driver_version);
    const std::string rt = gpu::format_cuda_version(r.runtime_version);
    nlohmann::ordered_json out = {
        {"ok", r.cuda_ok},
        {"device", r.device},
        {"name", r.gpu_name},
        {"cc", r.cc},
        {"sms", r.sms},
        {"support", r.support_status},
        {"vram_free_mb", r.vram_free_bytes >> 20},
        {"vram_total_mb", r.vram_total_bytes >> 20},
        {"vram_free_bytes", r.vram_free_bytes},
        {"vram_total_bytes", r.vram_total_bytes},
        {"driver_version", r.driver_version},
        {"runtime_version", r.runtime_version},
        {"cuda_driver", drv},
        {"cuda_runtime", rt},
        {"fp8", r.has_fp8},
        {"pdl", r.has_pdl},
        {"sm120a", r.has_sm120a},
        {"l2_mb", static_cast<double>(r.l2_bytes) / (1024.0 * 1024.0)},
        {"mem_bw_gbps", r.mem_bw_gbps},
        {"has_l2_evict_first", r.has_l2_evict_first},
    };
    if (r.cuda_ok && !r.has_l2_evict_first && !r.l2_evict_first_reason.empty()) {
        out["l2_evict_first_reason"] = r.l2_evict_first_reason;
    }
    if (!r.cuda_ok && !r.gpu_error.empty()) out["error"] = r.gpu_error;
    return out;
}

inline nlohmann::ordered_json model_report_json(const ModelReport& m) {
    nlohmann::ordered_json out = {
        {"ok", m.ok},
        {"exists", m.exists},
        {"path", os::path_utf8(m.exists && !m.resolved_path.empty() ? m.resolved_path : m.requested_path)},
    };
    if (!m.error.empty()) out["error"] = m.error;
    if (!m.exists) return out;
    out["format"] = m.is_gguf ? "gguf" : "safetensors";
    if (!m.family.empty()) out["family"] = m.family;
    if (!m.is_gguf) {
        out["config"] = m.has_config;
        out["tokenizer"] = m.tokenizer;
        out["chat_template"] = m.chat_template;
        out["mtp"] = m.mtp;
    }
    out["dflash2"] = m.dflash2_path.empty() ? std::string{} : os::path_utf8(m.dflash2_path);
    out["mmproj"] = m.mmproj_path.empty() ? std::string{} : os::path_utf8(m.mmproj_path);
    out["ple_env"] = m.ple_env;
    return out;
}

inline nlohmann::ordered_json caches_report_json(const std::vector<CacheEntry>& caches) {
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    for (const CacheEntry& c : caches) {
        nlohmann::ordered_json files = nlohmann::ordered_json::array();
        for (const CacheFile& f : c.files) {
            files.push_back({{"name", f.name}, {"bytes", f.bytes}});
        }
        out[c.key] = {
            {"dir", os::path_utf8(c.dir)},
            {"exists", c.exists},
            {"writable", c.writable},
            {"total_bytes", c.total_bytes},
            {"free_bytes", c.free_bytes},
            {"files", std::move(files)},
        };
    }
    return out;
}

inline nlohmann::ordered_json history_report_json(const HistoryReport& h) {
    nlohmann::ordered_json oc = {
        {"dir", os::path_utf8(h.opencode_dir)},
        {"ok", h.opencode_ok()},
        {"schema", std::string(history::name_of(h.opencode_schema))},
        {"db", h.has_opencode_db},
        {"storage", h.has_opencode_storage},
    };
    if (!h.opencode_error.empty()) oc["error"] = h.opencode_error;

    nlohmann::ordered_json cl = {
        {"dir", os::path_utf8(h.claude_dir)},
        {"ok", h.claude_ok()},
        {"exists", h.has_claude},
    };
    if (!h.claude_error.empty()) cl["error"] = h.claude_error;

    nlohmann::ordered_json out = {
        {"ok", h.is_healthy()},
        {"opencode", std::move(oc)},
        {"claude", std::move(cl)},
    };
    if (!h.suffix_corpus_env.empty()) {
        nlohmann::ordered_json ce = {
            {"path", os::path_utf8(h.suffix_corpus_env)},
            {"ok", h.suffix_corpus_env_ok()},
            {"exists", h.suffix_corpus_env_ok()},
            {"tokens", h.suffix_corpus_tokens},
            {"entries", h.suffix_corpus_entries},
        };
        if (!h.suffix_corpus_error.empty()) ce["error"] = h.suffix_corpus_error;
        out["suffix_corpus_env"] = std::move(ce);
    }
    if (!h.default_suffix_corpus.empty()) {
        nlohmann::ordered_json dc = {
            {"path", os::path_utf8(h.default_suffix_corpus)},
            {"ok", h.default_suffix_corpus_error.empty()},
            {"tokens", h.default_suffix_corpus_tokens},
            {"entries", h.default_suffix_corpus_entries},
        };
        if (!h.default_suffix_corpus_error.empty()) dc["error"] = h.default_suffix_corpus_error;
        out["default_suffix_corpus"] = std::move(dc);
    }
    return out;
}

inline std::string format_build_value(const Report& r, std::string_view sep) {
    const std::string cuda_str =
        r.build.cuda_toolkit.empty() ? std::string("CUDA unknown") : "CUDA " + r.build.cuda_toolkit;
    const bool l2_on = r.build.l2_hints && (!r.cuda_ok || r.has_l2_evict_first);
    const bool l2_cs = !r.build.l2_hints && r.cuda_ok && r.has_l2_evict_first;
    std::string l2_reason = !r.build.l2_hints ? r.build.l2_hints_reason : r.l2_evict_first_reason;
    if (l2_reason.empty()) l2_reason = "needs CUDA 13.4+ toolkit";
    const std::string l2_str = l2_on   ? std::string("l2_hints=on")
                               : l2_cs ? ("l2_hints=cs (" + l2_reason + ")")
                                       : ("l2_hints=off (" + l2_reason + ")");
    std::string out = cuda_str + std::string(sep) + l2_str;
    const std::string drv = gpu::format_cuda_version(r.driver_version);
    const std::string rt = gpu::format_cuda_version(r.runtime_version);
    if (!drv.empty()) {
        out += sep;
        out += "driver ";
        out += drv;
    }
    if (!rt.empty() && rt != r.build.cuda_toolkit) {
        out += sep;
        out += "runtime ";
        out += rt;
    }
    if (r.has_sm120a_build || r.has_sm120a) {
        out += sep;
        out += "sm120a";
    }
    if (r.cuda_ok && r.has_pdl) {
        out += sep;
        out += "pdl";
    }
    return out;
}

inline std::string format_model_value(const ModelReport& m, std::string_view sep) {
    const std::string path_str =
        os::path_utf8(m.exists && !m.resolved_path.empty() ? m.resolved_path : m.requested_path);
    if (!m.exists) return path_str + " (not found)";
    if (!m.ok) {
        return path_str + " (invalid: " + (m.error.empty() ? std::string("unreadable") : m.error) +
               ")";
    }
    const std::string fam = m.family.empty() ? std::string("unknown") : m.family;
    std::string out =
        path_str + " [" + fam + std::string(sep) + (m.is_gguf ? "gguf" : "safetensors") + "]";
    if (!m.is_gguf && !m.chat_template.empty()) {
        out += sep;
        out += "template=";
        out += m.chat_template;
    }
    if (m.has_mtp) {
        out += sep;
        out += "mtp=";
        out += m.mtp;
    }
    if (!m.dflash2_path.empty()) {
        out += sep;
        out += "dflash2=";
        out += os::path_utf8(m.dflash2_path.filename());
    }
    if (!m.mmproj_path.empty()) {
        out += sep;
        out += "mmproj=";
        out += os::path_utf8(m.mmproj_path.filename());
    }
    if (!m.ple_env.empty()) {
        out += sep;
        out += "ple=";
        out += m.ple_env;
    }
    return out;
}

inline std::string format_cache_value(const CacheEntry& c, std::string_view sep) {
    std::string out = os::path_utf8(c.dir) + std::string(sep) +
                      (c.writable ? "writable" : "read-only") + std::string(sep) +
                      std::to_string(c.files.size()) + " files (" + fmt_gb_u64(c.total_bytes) + ")";
    if (c.free_bytes > 0) {
        out += sep;
        out += fmt_gb_u64(c.free_bytes);
        out += " free";
    }
    if (!c.files.empty()) {
        out += " [";
        const std::size_t show = std::min<std::size_t>(c.files.size(), 3);
        for (std::size_t i = 0; i < show; ++i) out += (i ? ", " : "") + c.files[i].name;
        if (c.files.size() > show) out += ", ...";
        out += "]";
    }
    return out;
}

inline std::string format_history_value(const HistoryReport& h, std::string_view sep) {
    std::string oc;
    if (!h.opencode_error.empty()) {
        oc = "error (" + h.opencode_error + ")";
    } else if (h.opencode_schema != history::OpencodeSchema::none) {
        oc = "ok (" + std::string(history::name_of(h.opencode_schema));
        if (h.opencode_schema != history::OpencodeSchema::storage && h.has_opencode_storage) {
            oc += "+storage";
        }
        oc += ")";
    } else {
        oc = "none";
    }
    const std::string cl = !h.claude_error.empty()
                               ? ("error (" + h.claude_error + ")")
                               : (h.has_claude ? std::string("ok") : std::string("none"));
    std::string out = "opencode=" + oc + std::string(sep) + "claude=" + cl;
    if (!h.suffix_corpus_env.empty()) {
        out += sep;
        out += "corpus_env=";
        out += os::path_utf8(h.suffix_corpus_env);
        out += h.suffix_corpus_error.empty()
                   ? (" (ok, " + std::to_string(h.suffix_corpus_tokens) + " tok)")
                   : (" (error: " + h.suffix_corpus_error + ")");
    }
    if (!h.default_suffix_corpus.empty()) {
        out += sep;
        out += "corpus=";
        out += os::path_utf8(h.default_suffix_corpus);
        out += h.default_suffix_corpus_error.empty()
                   ? (" (ok, " + std::to_string(h.default_suffix_corpus_tokens) + " tok)")
                   : (" (error: " + h.default_suffix_corpus_error + ")");
    }
    return out;
}

}

inline nlohmann::ordered_json to_json(const Report& r) {
    nlohmann::ordered_json build_json = r.build.to_json();
    build_json["sm120a"] = r.has_sm120a_build;
    nlohmann::ordered_json out = {
        {"ok", r.is_healthy()},
        {"version", r.version},
        {"build", std::move(build_json)},
        {"gpu", detail::gpu_report_json(r)},
        {"host", {{"ram_total_mb", r.ram_total_bytes >> 20},
                  {"ram_avail_mb", r.ram_avail_bytes >> 20},
                  {"ram_total_bytes", r.ram_total_bytes},
                  {"ram_avail_bytes", r.ram_avail_bytes}}},
    };
    if (r.model.requested) out["model"] = detail::model_report_json(r.model);
    out["caches"] = detail::caches_report_json(r.caches);
    out["history"] = detail::history_report_json(r.history);
    return out;
}

inline std::string format_text(const Report& r, bool is_colour) {
    namespace pal = cli::palette;
    const std::string_view sep = is_colour ? " \xc2\xb7 " : " | ";
    const std::string mark =
        is_colour ? ("  " + std::string(pal::sfumato_mark) + "  ") : std::string("  .:=#  ");
    auto row = [&](int idx, std::string_view label, const std::string& value) {
        const std::string_view g = (idx < 4) ? std::string_view(mark) : std::string_view("        ");
        const std::string padded = detail::pad_label(label, 10);
        if (is_colour) {
            return std::string(g) + std::string(pal::smoke500) + padded + std::string(pal::reset) +
                   "  " + std::string(pal::bone100) + value + std::string(pal::reset) + "\n";
        }
        return std::string(g) + padded + "  " + value + "\n";
    };

    std::string out =
        is_colour
            ? (mark + std::string(pal::bone_bold) + "sfumato \xc2\xb7 seppia doctor" +
               std::string(pal::reset) + "  " + std::string(pal::smoke400) + "v" + r.version +
               std::string(pal::reset) + "\n")
            : (mark + "sfumato - seppia doctor  v" + r.version + "\n");
    const std::string cc_tag =
        (r.has_sm120a && r.cc == 120) ? std::string("sm_120a") : ("sm_" + std::to_string(r.cc));
    const std::string bw_str = gpu::format_bandwidth(static_cast<std::size_t>(r.mem_bw_gbps));
    std::string gpu_val;
    if (r.cuda_ok) {
        gpu_val = r.gpu_name + " (" + cc_tag + ")" + std::string(sep) +
                  detail::fmt_gb_u64(r.vram_free_bytes) + " / " +
                  detail::fmt_gb_u64(r.vram_total_bytes) + " free" + std::string(sep) +
                  r.support_status;
        if (!bw_str.empty()) {
            gpu_val += sep;
            gpu_val += bw_str;
        }
    } else if (r.gpu_error.empty()) {
        gpu_val = "not detected (CUDA device unavailable)";
    } else {
        gpu_val = "not detected (" + r.gpu_error + ")";
    }
    out += row(1, "gpu", gpu_val);
    out += row(2, "build", detail::format_build_value(r, sep));
    out += row(3, "host",
               r.ram_total_bytes > 0
                   ? (detail::fmt_gb_u64(r.ram_avail_bytes) + " / " +
                      detail::fmt_gb_u64(r.ram_total_bytes) + " free RAM")
                   : std::string("unknown"));

    int next_row = 4;
    if (r.model.requested) out += row(next_row++, "model", detail::format_model_value(r.model, sep));
    for (const CacheEntry& c : r.caches) {
        out += row(next_row++, c.label.empty() ? c.key : c.label, detail::format_cache_value(c, sep));
    }
    out += row(next_row++, "history", detail::format_history_value(r.history, sep));
    return out;
}

ModelReport probe_model(const std::filesystem::path& path);
HistoryReport probe_history(const std::filesystem::path& opencode_dir,
                            const std::filesystem::path& claude_dir,
                            const std::filesystem::path& suffix_corpus_env = {},
                            const std::filesystem::path& default_suffix_corpus = {});
Report collect(int device = 0, const std::filesystem::path& model_path = {});

}  // namespace seppia::cli::doctor
