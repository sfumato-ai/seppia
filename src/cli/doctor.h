#pragma once

#include "cli/sfumato_ui.h"
#include "core/os.h"
#include "seppia/gpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {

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

struct DoctorCacheFile {
    std::string name;
    std::uint64_t bytes = 0;
};

struct DoctorCacheEntry {
    std::string key;
    std::string label;
    std::filesystem::path dir;
    bool exists = false;
    bool writable = false;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::vector<DoctorCacheFile> files;
};

struct DoctorModelReport {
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

struct DoctorHistoryReport {
    std::filesystem::path opencode_dir;
    bool has_opencode_db = false;
    bool has_opencode_storage = false;
    bool sqlite_ok = false;
    std::filesystem::path claude_dir;
    bool has_claude = false;
    std::filesystem::path suffix_corpus_env;
    bool has_suffix_corpus_env = false;
};

struct DoctorReport {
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

    DoctorModelReport model{};
    std::vector<DoctorCacheEntry> caches;
    DoctorHistoryReport history{};

    bool is_healthy() const noexcept { return cuda_ok && (!model.requested || model.ok); }
};

namespace detail {

inline std::string fmt_gb_u64(std::uint64_t bytes) {
    return std::format("{:.1f} GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
}

inline nlohmann::ordered_json gpu_report_json(const DoctorReport& r) {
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

inline nlohmann::ordered_json model_report_json(const DoctorModelReport& m) {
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

inline nlohmann::ordered_json caches_report_json(const std::vector<DoctorCacheEntry>& caches) {
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    for (const DoctorCacheEntry& c : caches) {
        nlohmann::ordered_json files = nlohmann::ordered_json::array();
        for (const DoctorCacheFile& f : c.files) {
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

inline nlohmann::ordered_json history_report_json(const DoctorHistoryReport& h) {
    nlohmann::ordered_json out = {
        {"opencode", {{"dir", os::path_utf8(h.opencode_dir)},
                      {"db", h.has_opencode_db},
                      {"storage", h.has_opencode_storage},
                      {"sqlite", h.sqlite_ok}}},
        {"claude", {{"dir", os::path_utf8(h.claude_dir)}, {"exists", h.has_claude}}},
    };
    if (!h.suffix_corpus_env.empty()) {
        out["suffix_corpus_env"] = {
            {"path", os::path_utf8(h.suffix_corpus_env)},
            {"exists", h.has_suffix_corpus_env},
        };
    }
    return out;
}

inline std::string format_build_value(const DoctorReport& r, std::string_view sep) {
    const std::string cuda_str =
        r.build.cuda_toolkit.empty() ? std::string("CUDA unknown") : std::format("CUDA {}", r.build.cuda_toolkit);
    const bool l2_on = r.build.l2_hints && (!r.cuda_ok || r.has_l2_evict_first);
    const bool l2_cs = !r.build.l2_hints && r.cuda_ok && r.has_l2_evict_first;
    std::string l2_reason = !r.build.l2_hints ? r.build.l2_hints_reason : r.l2_evict_first_reason;
    if (l2_reason.empty()) l2_reason = "needs CUDA 13.4+ toolkit";
    const std::string l2_str = l2_on   ? std::string("l2_hints=on")
                               : l2_cs ? std::format("l2_hints=cs ({})", l2_reason)
                                       : std::format("l2_hints=off ({})", l2_reason);
    std::string out = std::format("{}{}{}", cuda_str, sep, l2_str);
    const std::string drv = gpu::format_cuda_version(r.driver_version);
    const std::string rt = gpu::format_cuda_version(r.runtime_version);
    if (!drv.empty()) out += std::format("{}driver {}", sep, drv);
    if (!rt.empty() && rt != r.build.cuda_toolkit) out += std::format("{}runtime {}", sep, rt);
    if (r.has_sm120a_build || r.has_sm120a) out += std::format("{}sm120a", sep);
    if (r.cuda_ok && r.has_pdl) out += std::format("{}pdl", sep);
    return out;
}

inline std::string format_model_value(const DoctorModelReport& m, std::string_view sep) {
    const std::string path_str =
        os::path_utf8(m.exists && !m.resolved_path.empty() ? m.resolved_path : m.requested_path);
    if (!m.exists) return std::format("{} (not found)", path_str);
    if (!m.ok) {
        return std::format("{} (invalid: {})", path_str,
                           m.error.empty() ? std::string_view("unreadable") : std::string_view(m.error));
    }
    const std::string fam = m.family.empty() ? std::string("unknown") : m.family;
    std::string out = std::format("{} [{}{}{}]", path_str, fam, sep, m.is_gguf ? "gguf" : "safetensors");
    if (!m.is_gguf && !m.chat_template.empty()) out += std::format("{}template={}", sep, m.chat_template);
    if (m.has_mtp) out += std::format("{}mtp={}", sep, m.mtp);
    if (!m.dflash2_path.empty()) out += std::format("{}dflash2={}", sep, os::path_utf8(m.dflash2_path.filename()));
    if (!m.mmproj_path.empty()) out += std::format("{}mmproj={}", sep, os::path_utf8(m.mmproj_path.filename()));
    if (!m.ple_env.empty()) out += std::format("{}ple={}", sep, m.ple_env);
    return out;
}

inline std::string format_cache_value(const DoctorCacheEntry& c, std::string_view sep) {
    std::string out = std::format("{}{}{}{}{} files ({})", os::path_utf8(c.dir), sep,
                                  c.writable ? "writable" : "read-only", sep, c.files.size(),
                                  fmt_gb_u64(c.total_bytes));
    if (c.free_bytes > 0) out += std::format("{}{} free", sep, fmt_gb_u64(c.free_bytes));
    if (!c.files.empty()) {
        out += " [";
        const std::size_t show = std::min<std::size_t>(c.files.size(), 3);
        for (std::size_t i = 0; i < show; ++i) out += (i ? ", " : "") + c.files[i].name;
        if (c.files.size() > show) out += ", ...";
        out += "]";
    }
    return out;
}

inline std::string format_history_value(const DoctorHistoryReport& h, std::string_view sep) {
    std::string oc = (h.has_opencode_db || h.has_opencode_storage) ? "ok" : "none";
    if (h.has_opencode_db || h.has_opencode_storage) {
        std::string tags;
        if (h.has_opencode_db) tags += "db";
        if (h.has_opencode_storage) tags += (tags.empty() ? "storage" : "+storage");
        if (h.has_opencode_db && !h.sqlite_ok) tags += ", no libsqlite3";
        oc += " (" + tags + ")";
    }
    std::string out = std::format("opencode={}{}claude={}", oc, sep, h.has_claude ? "ok" : "none");
    if (!h.suffix_corpus_env.empty()) {
        out += std::format("{}corpus_env={} ({})", sep, os::path_utf8(h.suffix_corpus_env),
                           h.has_suffix_corpus_env ? "ok" : "missing");
    }
    return out;
}

}

inline nlohmann::ordered_json to_json(const DoctorReport& r) {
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

inline std::string format_doctor_text(const DoctorReport& r, bool is_colour) {
    namespace pal = palette;
    const std::string_view sep = is_colour ? " \xc2\xb7 " : " | ";
    const std::string mark = is_colour ? std::format("  {}  ", pal::sfumato_mark) : std::string("  .:=#  ");
    auto row = [&](int idx, std::string_view label, const std::string& value) {
        const std::string_view g = (idx < 4) ? std::string_view(mark) : std::string_view("        ");
        return is_colour ? std::format("{}{}{:<10}{}  {}{}{}\n", g, pal::smoke500, label, pal::reset,
                                       pal::bone100, value, pal::reset)
                         : std::format("{}{:<10}  {}\n", g, label, value);
    };

    std::string out = is_colour ? std::format("{}{}sfumato \xc2\xb7 seppia doctor{}  {}v{}{}\n",
                                              mark, pal::bone_bold, pal::reset, pal::smoke400, r.version, pal::reset)
                                : std::format("{}sfumato - seppia doctor  v{}\n", mark, r.version);
    const std::string cc_tag =
        (r.has_sm120a && r.cc == 120) ? std::string("sm_120a") : std::format("sm_{}", r.cc);
    const std::string bw_str = gpu::format_bandwidth(static_cast<std::size_t>(r.mem_bw_gbps));
    const std::string gpu_val =
        r.cuda_ok ? std::format("{} ({}){}{} / {} free{}{}{}", r.gpu_name, cc_tag, sep,
                                detail::fmt_gb_u64(r.vram_free_bytes), detail::fmt_gb_u64(r.vram_total_bytes),
                                sep, r.support_status,
                                bw_str.empty() ? std::string{} : std::format("{}{}", sep, bw_str))
                  : (r.gpu_error.empty() ? std::string("not detected (CUDA device unavailable)")
                                         : std::format("not detected ({})", r.gpu_error));
    out += row(1, "gpu", gpu_val);
    out += row(2, "build", detail::format_build_value(r, sep));
    out += row(3, "host",
               r.ram_total_bytes > 0
                   ? std::format("{} / {} free RAM", detail::fmt_gb_u64(r.ram_avail_bytes),
                                 detail::fmt_gb_u64(r.ram_total_bytes))
                   : std::string("unknown"));

    int next_row = 4;
    if (r.model.requested) out += row(next_row++, "model", detail::format_model_value(r.model, sep));
    for (const DoctorCacheEntry& c : r.caches) {
        out += row(next_row++, c.label.empty() ? c.key : c.label, detail::format_cache_value(c, sep));
    }
    out += row(next_row++, "history", detail::format_history_value(r.history, sep));
    return out;
}

DoctorModelReport probe_doctor_model(const std::filesystem::path& path);
DoctorReport collect_doctor_report(int device = 0, const std::filesystem::path& model_path = {});

}
