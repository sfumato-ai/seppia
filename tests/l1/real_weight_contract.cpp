#include "core/os.h"
#include "engine/live.h"
#include "family_laws.h"
#include "l0_harness.h"
#include "matrix_ledger.h"
#include "models/common/registry.h"
#include "test_support.h"

#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace {

using namespace seppia;

struct CliArgs {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> drafter_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> lora_path;
    int max_ctx_tokens = 2048;
    int long_prompt_tokens = 512;
    int decode_steps = 16;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs out{};
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next = [&]() -> std::string_view {
            SEPPIA_TEST_CHECK(i + 1 < argc);
            return argv[++i];
        };
        if (arg == "--model") {
            out.model_path = os::path_from_utf8(next());
        } else if (arg == "--drafter-path") {
            out.drafter_path = os::path_from_utf8(next());
        } else if (arg == "--vision-path") {
            out.vision_path = os::path_from_utf8(next());
        } else if (arg == "--lora") {
            out.lora_path = os::path_from_utf8(next());
        } else if (arg == "--ctx") {
            out.max_ctx_tokens = std::stoi(std::string(next()));
        } else if (arg == "--long-prompt") {
            out.long_prompt_tokens = std::stoi(std::string(next()));
        } else if (arg == "--decode-steps") {
            out.decode_steps = std::stoi(std::string(next()));
        }
    }
    if (out.model_path.empty()) {
        const std::string env = os::env_var("SEPPIA_MODEL_PATH");
        if (!env.empty()) out.model_path = os::path_from_utf8(env);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const CliArgs cli = parse_args(argc, argv);
    if (!seppia::test::l0::require_gpu()) return seppia::test::k_skip_code;
    if (cli.model_path.empty() || !std::filesystem::exists(cli.model_path)) {
        std::printf("SKIP: real_weight_contract requires --model <path> or SEPPIA_MODEL_PATH\n");
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("real_weight_contract", [&] {
        engine::register_builtin_models();
        const models::DetectedModel det = models::detect_model(cli.model_path);
        SEPPIA_TEST_CHECK(models::has_runtime(det.family));

        test::MatrixLedger ledger("real_weight_contract");
        test::laws::LawConfig lcfg{};
        lcfg.model_path = cli.model_path;
        lcfg.drafter_path = cli.drafter_path;
        lcfg.vision_path = cli.vision_path;
        lcfg.lora_a_path = cli.lora_path;
        lcfg.synthetic = test::synthetic::find_family(det.family);
        lcfg.max_ctx_tokens = cli.max_ctx_tokens;
        lcfg.long_prompt_tokens = cli.long_prompt_tokens;
        lcfg.decode_steps = cli.decode_steps;
        lcfg.enforce_vram_budget = false;
        lcfg.batch_sizes = test::laws::k_real_weight_batch_sweep;
        lcfg.chunk_sizes = test::laws::k_real_weight_chunk_sweep;

        test::laws::run_all_laws(lcfg, ledger);
        SEPPIA_TEST_CHECK(ledger.recorded_count() > 0);
    });
}
