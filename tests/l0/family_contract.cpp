#include "core/capacity.h"
#include "engine/live.h"
#include "family_laws.h"
#include "l0_harness.h"
#include "matrix_ledger.h"
#include "models/common/registry.h"
#include "synthetic/synthetic_api.h"
#include "test_support.h"

#include <cstdio>
#include <string>
#include <string_view>

namespace {

using namespace seppia;

std::string parse_family_filter(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--family" && i + 1 < argc) {
            return std::string(argv[++i]);
        }
        constexpr std::string_view k_pfx = "--family=";
        if (arg.starts_with(k_pfx)) {
            return std::string(arg.substr(k_pfx.size()));
        }
    }
    return {};
}

void run_all_synthetic_family_contracts(std::string_view family_filter) {
    register_builtin_models();
    test::MatrixLedger ledger("family_contract");

    const auto families = test::synthetic::registered_families();
    SEPPIA_TEST_CHECK(!families.empty());

    int ran_count = 0;
    for (const test::synthetic::SyntheticFamily& sf : families) {
        const models::Family* fam = models::find_family(sf.id);
        SEPPIA_TEST_CHECK(fam != nullptr && fam->caps.has_runtime);
        SEPPIA_TEST_CHECK(sf.geometry != nullptr);
        const test::synthetic::Geometry geom = sf.geometry();
        SEPPIA_TEST_CHECK(geom.meets_floor());
        SEPPIA_TEST_CHECK(sf.ready && sf.write_checkpoint != nullptr);

        if (!family_filter.empty() && sf.name != family_filter) continue;
        ++ran_count;

        const test::Timer fam_timer{};
        test::TempDir tmp(std::string("seppia_syn_") + std::string(sf.name));
        test::synthetic::BuildOptions bopts{};
        bopts.with_native_drafter = true;
        bopts.with_quantized_drafter = true;
        bopts.with_lora = fam->caps.supports_lora;
        bopts.with_vision = (fam->probe_vision != nullptr);

        const test::synthetic::CheckpointPaths cp = sf.write_checkpoint(tmp.path(), bopts);
        SEPPIA_TEST_CHECK(!cp.model_path.empty());

        test::laws::LawConfig lcfg{};
        lcfg.model_path = cp.model_path;
        lcfg.drafter_path = cp.drafter_path;
        lcfg.dflash2_drafter_path = cp.dflash2_drafter_path;
        lcfg.quantized_drafter_path = cp.quantized_drafter_path;
        lcfg.quantized_drafter_kind = cp.quantized_drafter_kind;
        lcfg.lora_a_path = cp.lora_a_path;
        lcfg.lora_b_path = cp.lora_b_path;
        lcfg.vision_path = cp.vision_path;
        lcfg.ple_path = cp.ple_path;
        lcfg.synthetic = &sf;
        lcfg.image_placeholder_token_id = cp.image_placeholder_token_id;
        lcfg.prompt_seed_tokens = cp.prompt_seed_tokens;
        lcfg.long_prompt_tokens = geom.min_long_prompt_tokens;
        lcfg.max_observe_rows = sf.max_observe_rows;
        lcfg.enforce_vram_budget = true;
        lcfg.vram_budget_bytes = geom.max_vram_bytes;

        test::laws::run_all_laws(lcfg, ledger);
        const auto lim = cuda::memory_ledger().inspect(
            admission::Resource{admission::ResourceKind::device, 0});
        const std::size_t owned = lim ? lim->account.owned_bytes : std::size_t{0};
        const std::size_t pending = lim ? lim->account.pending_owned_bytes : std::size_t{0};
        SEPPIA_TEST_EQ(owned, std::size_t{0});
        SEPPIA_TEST_EQ(pending, std::size_t{0});

        std::printf("family_contract: %s PASS U1..U8 (%.2f s, owned=0 B)\n",
                    std::string(sf.name).c_str(), fam_timer.elapsed_s());
    }

    SEPPIA_TEST_CHECK(ran_count > 0);
    if (family_filter.empty()) {
        SEPPIA_TEST_EQ(static_cast<std::size_t>(ran_count), families.size());
    }
    ledger.flush();
    std::printf("family_contract: verified %d/%zu families (%d ledger records)\n", ran_count,
                families.size(), ledger.recorded_count());
    SEPPIA_TEST_CHECK(ledger.recorded_count() > 0);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string filter = parse_family_filter(argc, argv);
    return seppia::test::l0::run_gpu("family_contract",
                                     [&] { run_all_synthetic_family_contracts(filter); });
}
