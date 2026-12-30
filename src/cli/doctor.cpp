#include "cli/doctor.h"

#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "cli/sfumato_ui.h"
#include "core/os.h"
#include "core/parse.h"
#include "cuda/probe.h"
#include "engine/options.h"
#include "weights/qcache.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/version.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

fs::path nearest_existing_dir(const fs::path& dir) {
    std::error_code ec;
    fs::path probe = dir.is_relative() ? fs::absolute(dir, ec) : dir;
    if (ec) probe = dir;
    ec.clear();
    while (!probe.empty() && !fs::exists(probe, ec) && probe != probe.parent_path()) {
        probe = probe.parent_path();
    }
    return (!probe.empty() && fs::is_directory(probe, ec)) ? probe : fs::path{};
}

bool probe_dir_writable(const fs::path& target) {
    if (target.empty()) return false;
    std::error_code ec;
    const fs::path probe = target / (".seppia_probe_" + std::to_string(os::process_id()));
    if (std::FILE* out = os::open_file_write(probe)) {
        std::fclose(out);
        fs::remove(probe, ec);
        return true;
    }
    return false;
}

std::uint64_t probe_dir_free_bytes(const fs::path& target) {
    if (target.empty()) return 0;
    std::error_code ec;
    const fs::space_info sp = fs::space(target, ec);
    return (ec || sp.available == static_cast<std::uintmax_t>(-1))
               ? 0ull
               : static_cast<std::uint64_t>(sp.available);
}

doctor::CacheEntry scan_cache(std::string key, std::string label, const fs::path& dir,
                              std::string_view extension) {
    doctor::CacheEntry out{};
    out.key = std::move(key);
    out.label = std::move(label);
    out.dir = dir;
    std::error_code ec;
    out.exists = fs::is_directory(dir, ec);
    const fs::path target = out.exists ? dir : nearest_existing_dir(dir);
    out.writable = probe_dir_writable(target);
    out.free_bytes = probe_dir_free_bytes(target);
    if (!out.exists) return out;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec) || it->path().extension() != extension) continue;
        const std::uintmax_t raw_sz = it->file_size(f_ec);
        const std::uint64_t sz = (f_ec || raw_sz == static_cast<std::uintmax_t>(-1))
                                     ? 0ull
                                     : static_cast<std::uint64_t>(raw_sz);
        out.files.push_back({os::path_utf8(it->path().filename()), sz});
        out.total_bytes += sz;
    }
    std::sort(out.files.begin(), out.files.end(),
              [](const doctor::CacheFile& a, const doctor::CacheFile& b) {
                  return a.name < b.name;
              });
    return out;
}

void probe_gpu_into(doctor::Report& r, int device) {
    r.device = device;
    try {
        const gpu::Facts f = gpu::read(device);
        r.cuda_ok = true;
        r.gpu_name = short_gpu_name(f.name.data());
        r.cc = f.cc();
        r.sms = f.sms;
        r.vram_total_bytes = f.vram_bytes;
        if (const auto vram_info = cuda::try_device_vram_info(device)) {
            r.vram_free_bytes = vram_info->free_bytes;
            if (vram_info->total_bytes > 0) r.vram_total_bytes = vram_info->total_bytes;
        }
        r.driver_version = f.cuda_driver_version;
        r.runtime_version = f.cuda_runtime_version;
        r.has_fp8 = f.has_fp8;
        r.has_pdl = f.has_pdl;
        r.has_sm120a = f.has_block_scaled_mma;
        r.has_l2_evict_first = f.has_l2_evict_first;
        if (!f.has_l2_evict_first) r.l2_evict_first_reason = gpu::l2_hints_off_reason(f);
        r.l2_bytes = f.l2_bytes;
        r.mem_bw_gbps = f.mem_bw_gbps;
        r.support_status = mem::pick(f, mem::Preset::auto_pick).support == mem::Support::tested
                               ? "supported"
                               : "untested";
    } catch (const std::exception& e) {
        r.cuda_ok = false;
        r.gpu_error = e.what();
    }
}

doctor::HistoryReport probe_history() {
    doctor::HistoryReport h{};
    std::error_code ec;
    h.opencode_dir = history::opencode_root();
    h.has_opencode_db = fs::is_regular_file(h.opencode_dir / "opencode.db", ec);
    h.has_opencode_storage = fs::is_directory(h.opencode_dir / "storage" / "part", ec);
    h.sqlite_ok = history::sqlite_available();
    h.claude_dir = history::claude_root();
    h.has_claude = fs::is_directory(h.claude_dir, ec);
    if (const std::string corpus = os::env_var("SEPPIA_SUFFIX_CORPUS"); !corpus.empty()) {
        h.suffix_corpus_env = os::path_from_utf8(corpus);
        h.has_suffix_corpus_env = fs::is_regular_file(h.suffix_corpus_env, ec);
    }
    return h;
}

}

namespace doctor {

Report collect(int device, const fs::path& model_path) {
    Report r{};
    r.version = std::string(k_version);
    r.build = BuildInfo::from(cuda::cuda_toolkit_version(), cuda::l2_hints_enabled());
#if defined(SEPPIA_HAS_SM120A) || defined(SEPPIA_HAS_SM120F)
    r.has_sm120a_build = true;
#endif
    probe_gpu_into(r, device);
    r.ram_total_bytes = os::ram_total_bytes();
    r.ram_avail_bytes = os::ram_available_bytes();
    if (!model_path.empty()) r.model = probe_model(model_path);
    fs::path kv_dir;
    try {
        kv_dir = engine::default_kv_disk_dir();
    } catch (...) {
    }
    r.caches.push_back(scan_cache("kv_disk", "kv disk", kv_dir, ".kv"));
    r.caches.push_back(scan_cache("qcache", "qcache", weights::qcache::default_dir(), ".qcache"));
    const fs::path home = os::home_dir();
    r.caches.push_back(
        scan_cache("suffix", "suffix", home.empty() ? fs::path{} : (home / ".cache" / "seppia"),
                   ".bin"));
    r.history = probe_history();
    return r;
}

}  // namespace doctor

int cmd_doctor(int argc, char** argv) {
    DoctorFlags f;
    ArgParser ap("seppia doctor", "Check build metadata, GPU, model sidecars, KV disk cache, and suffix corpora.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    try {
        check_flags(f);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "seppia doctor: error: %s\n", e.what());
        return 2;
    }

    const doctor::Report report =
        doctor::collect(f.device, f.model.empty() ? fs::path{} : os::path_from_utf8(f.model));
    const std::string out =
        f.json_out ? (doctor::to_json(report).dump(2) + "\n")
                   : doctor::format_text(report, has_colour());
    std::fwrite(out.data(), 1, out.size(), stdout);
    return report.is_healthy() ? 0 : 1;
}

}
