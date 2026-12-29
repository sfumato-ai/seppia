#include "cli/commands.h"
#include "cli/plan_run.h"

#include "core/os.h"
#include "engine/live.h"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace seppia::cli {

int run_gpu_plan_dry_run(const Options& options, bool as_json,
                         const std::filesystem::path& json_out_path) {
    if (json_out_path.empty()) {
        return run_plan_options(options, as_json, &engine::probe_live_hardware);
    }
    std::ostringstream ss;
    const int rc = run_plan_options(options, true, &engine::probe_live_hardware, ss, std::cerr);
    const std::string payload = ss.str();
    if (!payload.empty()) {
        if (json_out_path.has_parent_path()) {
            std::filesystem::create_directories(json_out_path.parent_path());
        }
        std::filesystem::path tmp_path = json_out_path;
        tmp_path += ".tmp." + std::to_string(os::process_id());
        {
            struct FileCloser {
                void operator()(std::FILE* fp) const noexcept {
                    if (fp != nullptr) std::fclose(fp);
                }
            };
            std::unique_ptr<std::FILE, FileCloser> out(os::open_file_write(tmp_path));
            if (!out) {
                throw std::runtime_error("cannot write " + os::path_utf8(json_out_path));
            }
            if (std::fwrite(payload.data(), 1, payload.size(), out.get()) != payload.size()) {
                throw std::runtime_error("write failed for " + os::path_utf8(json_out_path));
            }
            os::sync_file(out.get(), tmp_path);
        }
        os::atomic_replace(tmp_path, json_out_path, true);
    }
    return rc;
}

int cmd_plan(int argc, char** argv) { return run_plan(argc, argv, &engine::probe_live_hardware); }

}  // namespace seppia::cli
