#include "cuda/probe.h"
#include "engine/live.h"
#include "kernels/blas/blas.h"
#include "l0_harness.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/internal.h"
#include "nn/moe.h"
#include "synthetic/synthetic_api.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::vector<int32_t> run_greedy(Engine& engine, std::span<const int32_t> prompt_ids,
                                int max_new_tokens) {
    std::vector<int32_t> out;
    struct Collect final : TokenStream {
        std::vector<int32_t>& dst;
        explicit Collect(std::vector<int32_t>& d) noexcept : dst(d) {}
        bool on_tokens(std::span<const int32_t> chunk) override {
            dst.insert(dst.end(), chunk.begin(), chunk.end());
            return true;
        }
    } stream(out);
    Sampling sampling{};
    sampling.temperature = 0.0f;
    (void)engine.generate(Prompt{prompt_ids, {}}, max_new_tokens, sampling, {}, stream);
    return out;
}

kv::Format pick_kv_format(const models::FamilyCaps& caps, const gpu::Facts& facts) {
    if (caps.supports_kv(kv::Format::bf16)) return kv::Format::bf16;
    if (facts.has_fp8 && caps.supports_kv(kv::Format::fp8)) return kv::Format::fp8;
    const auto supported = test::synthetic::supported_kv_formats(caps);
    SEPPIA_TEST_CHECK(!supported.empty());
    return supported.front();
}

void test_three_family_prefill_matrix() {
    engine::register_builtin_models();
    const gpu::Facts facts = gpu::read(0);

    struct FamilyCase {
        models::ArchFamily id;
        std::array<spec::Kind, 3> drafters;
    };
    constexpr std::array<FamilyCase, 3> k_families = {{
        {models::ArchFamily::qwen4, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}},
        {models::ArchFamily::qwen35, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}},
        {models::ArchFamily::nemochonk, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}},
    }};

    for (const FamilyCase& family_case : k_families) {
        const test::synthetic::SyntheticFamily* synthetic =
            test::synthetic::find_family(family_case.id);
        SEPPIA_TEST_CHECK(synthetic != nullptr && synthetic->ready &&
                          synthetic->write_checkpoint != nullptr);
        const models::Family* family = models::find_family(family_case.id);
        SEPPIA_TEST_CHECK(family != nullptr && family->caps.has_runtime);

        test::TempDir temp_dir(std::string("seppia_740_pf_") + std::string(synthetic->name));
        test::synthetic::BuildOptions build_options{};
        build_options.with_native_drafter = true;
        build_options.with_lora = false;
        build_options.with_vision = false;
        const test::synthetic::CheckpointPaths checkpoint =
            synthetic->write_checkpoint(temp_dir.path(), build_options);
        const models::DetectedModel detected = models::detect_model(checkpoint.model_path);
        const int vocab_size = std::max(detected.config.vocab_size, 256);
        const kv::Format kv_format = pick_kv_format(family->caps, facts);

        const auto prompt_short =
            test::synthetic::make_prompt_tokens(checkpoint, vocab_size, 16, 0x7401u);
        const auto prompt_edge =
            test::synthetic::make_prompt_tokens(checkpoint, vocab_size, 32, 0x7402u);
        const auto prompt_long =
            test::synthetic::make_prompt_tokens(checkpoint, vocab_size, 96, 0x7403u);

        for (const spec::Kind drafter : family_case.drafters) {
            if (drafter != spec::Kind::none) {
                SEPPIA_TEST_CHECK(family->caps.supports_drafter(drafter));
            }

            for (const SpillMode spill_mode : {SpillMode::auto_pick, SpillMode::hybrid}) {
                Options options{};
                options.model_path = checkpoint.model_path;
                options.use_cuda_graphs = false;
                options.kv_grow = false;
                options.preset = mem::Preset::auto_pick;
                options.spill_mode = spill_mode;
                options.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 512};
                options.overrides.kv = kv_format;
                options.overrides.drafter = drafter;
                options.overrides.vision_preference = gpu::VisionPreference::off;
                if (drafter == spec::Kind::mtp && checkpoint.drafter_path.has_value()) {
                    options.drafter.weights_path = checkpoint.drafter_path;
                }

                auto engine = open_engine(options);
                const LiveStats stats = engine->live_stats();
                SEPPIA_TEST_CHECK(stats.total_layers > 0);
                SEPPIA_TEST_CHECK(stats.resident_layers <= stats.total_layers);
                SEPPIA_TEST_EQ(stats.drafter, drafter);

                const auto gen_short = run_greedy(*engine, prompt_short, 2);
                const auto gen_edge = run_greedy(*engine, prompt_edge, 2);
                const auto gen_long = run_greedy(*engine, prompt_long, 2);
                SEPPIA_TEST_EQ(gen_short.size(), std::size_t{2});
                SEPPIA_TEST_EQ(gen_edge.size(), std::size_t{2});
                SEPPIA_TEST_EQ(gen_long.size(), std::size_t{2});

                const std::string_view drafter_name = spec::name_of(drafter);
                const std::string_view spill_name = name_of(spill_mode);
                std::printf("  [740-models] family=%.*s drafter=%.*s spill=%.*s PASS\n",
                            static_cast<int>(synthetic->name.size()), synthetic->name.data(),
                            static_cast<int>(drafter_name.size()), drafter_name.data(),
                            static_cast<int>(spill_name.size()), spill_name.data());
            }
        }
    }
}

void test_inkling2_zero_phantom_blas_ws() {
    engine::register_builtin_models();
    const gpu::Facts facts = gpu::read(0);

    const test::synthetic::SyntheticFamily* synthetic =
        test::synthetic::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(synthetic != nullptr && synthetic->ready &&
                      synthetic->write_checkpoint != nullptr);
    const models::Family* family = models::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(family != nullptr && family->caps.has_runtime);

    test::TempDir temp_dir("seppia_740_inkling2");
    test::synthetic::BuildOptions build_options{};
    build_options.with_native_drafter = false;
    build_options.with_lora = false;
    build_options.with_vision = false;
    const test::synthetic::CheckpointPaths checkpoint =
        synthetic->write_checkpoint(temp_dir.path(), build_options);
    const models::DetectedModel detected = models::detect_model(checkpoint.model_path);
    const gpu::Paths paths =
        mem::pick(facts, mem::Preset::auto_pick, {}, detected.config).precision.paths;

    const int tokens = 64;
    const kernels::moe::Shape shape = nn::moe_shape(detected.config);
    const Bf16 dummy_router_w{};
    nn::MoE moe{};
    moe.experts.w13_format = weights::QuantFormat::bf16;
    moe.experts.w2_format = weights::QuantFormat::bf16;
    moe.router_w = &dummy_router_w;
    moe.facts = &facts;
    moe.paths = &paths;
    moe.shape = shape;
    moe.blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    nn::Ctx measure_precomputed = nn::Ctx::measure();
    auto pre_logits = measure_precomputed.alloc<float>(tokens, shape.experts);
    moe.prefill(measure_precomputed, nn::MoePrefillArgs{
                                         .x = {nullptr, tokens, shape.hidden},
                                         .router_logits = pre_logits,
                                         .out = {nullptr, tokens, shape.hidden},
                                     });

    nn::Ctx measure_internal_router = nn::Ctx::measure();
    moe.prefill(measure_internal_router, nn::MoePrefillArgs{
                                             .x = {nullptr, tokens, shape.hidden},
                                             .out = {nullptr, tokens, shape.hidden},
                                         });

    SEPPIA_TEST_CHECK(measure_precomputed.total_bytes() < kernels::blas::k_default_workspace_bytes);
    SEPPIA_TEST_CHECK(measure_internal_router.total_bytes() >=
                      measure_precomputed.total_bytes() +
                          kernels::blas::k_default_workspace_bytes / 2u);

    Options options{};
    options.model_path = checkpoint.model_path;
    options.use_cuda_graphs = false;
    options.kv_grow = false;
    options.preset = mem::Preset::auto_pick;
    options.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 512};
    options.overrides.kv = pick_kv_format(family->caps, facts);
    options.overrides.drafter = spec::Kind::none;
    options.overrides.vision_preference = gpu::VisionPreference::off;

    auto engine = open_engine(options);
    const int vocab_size = std::max(detected.config.vocab_size, 256);
    const auto prompt = test::synthetic::make_prompt_tokens(checkpoint, vocab_size, 64, 0x7404u);
    const auto out = run_greedy(*engine, prompt, 2);
    SEPPIA_TEST_EQ(out.size(), std::size_t{2});
    std::printf("  [740-models] inkling2 zero-phantom blas_ws PASS (pre=%zu B vs internal=%zu B)\n",
                measure_precomputed.total_bytes(), measure_internal_router.total_bytes());
}

void test_nemochonk_unstaged_prefill_dominates_measured() {
    engine::register_builtin_models();
    const gpu::Facts facts = gpu::read(0);
    const test::synthetic::SyntheticFamily* synthetic =
        test::synthetic::find_family(models::ArchFamily::nemochonk);
    SEPPIA_TEST_CHECK(synthetic != nullptr && synthetic->ready &&
                      synthetic->write_checkpoint != nullptr);
    const models::Family* family = models::find_family(models::ArchFamily::nemochonk);
    SEPPIA_TEST_CHECK(family != nullptr && family->caps.has_runtime);

    test::TempDir temp_dir("seppia_nc_unstaged_pf_parity");
    test::synthetic::BuildOptions build_options{};
    build_options.with_native_drafter = true;
    build_options.with_lora = false;
    build_options.with_vision = false;
    const test::synthetic::CheckpointPaths cp =
        synthetic->write_checkpoint(temp_dir.path(), build_options);
    const models::DetectedModel detected = models::detect_model(cp.model_path);
    const kv::Format kv_fmt = pick_kv_format(family->caps, facts);
    const gpu::Paths paths =
        mem::pick(facts, mem::Preset::auto_pick, {}, detected.config).precision.paths;

    for (int test_ctx : {512, 32768}) {
        models::RuntimeConfig rcfg{};
        rcfg.model_path = cp.model_path;
        rcfg.model = detected.config;
        rcfg.facts = facts;
        rcfg.profile.precision.kv = kv_fmt;
        rcfg.profile.precision.paths = paths;
        rcfg.profile.ctx = mem::CtxLimit{mem::CtxMode::fixed, test_ctx};
        rcfg.max_ctx_tokens = test_ctx;
        rcfg.cap_ctx_tokens = test_ctx;
        rcfg.use_cuda_graphs = false;
        rcfg.memory_plan.resolved_spill_mode = SpillMode::hybrid;
        rcfg.memory_plan.expert_backing = mem::ExpertBacking::pinned_ram;
        models::FootprintProbeInput pin{};
        pin.model_path = cp.model_path;
        pin.config = detected.config;
        pin.facts = facts;
        pin.profile = rcfg.profile;
        pin.has_drafter = true;
        const mem::ModelFootprint fp = models::probe_footprint(detected, pin);
        const int spill_slots = std::max(1, std::min(detected.config.top_k,
                                                     detected.config.experts - 1));
        for (const auto& ml : fp.moe_layers) {
            rcfg.memory_plan.expert_layers.push_back(mem::LayerExpertPlan{
                .layer = ml.layer,
                .primary_vram_slots = spill_slots,
                .ram_slots = std::max(0, ml.experts - spill_slots),
            });
        }

        models::nemochonk::Model model(rcfg, {});
        const int kv_pages = math::ceil_div(test_ctx, kernels::attn::k_kv_page_tokens);
        const mem::PoolConfig pool{
            .max_slots = 1,
            .kv = mem::PoolGeometry{
                .page_tokens = kernels::attn::k_kv_page_tokens,
                .reserved_pages = kv_pages,
                .initial_mapped_pages = kv_pages,
                .floor_pages = kv_pages,
            },
        };
        model.init_batch_pool(pool);
        auto drafter = model.make_native_drafter(spec::Kind::mtp, spec::Settings{}, test_ctx);
        SEPPIA_TEST_CHECK(drafter != nullptr);
        model.bind_drafter(drafter.get());

        const std::size_t live_deferred = model.deferred_working_bytes();
        const int tap_count = static_cast<int>(drafter->requested_tap_layers().size());
        const std::size_t est = models::nemochonk::estimate_unstaged_prefill_bytes(
            model.arch(), tap_count, moe::k_spill_max_decode_rows, test_ctx);
        SEPPIA_TEST_CHECK(live_deferred > 0);
        SEPPIA_TEST_CHECK(est >= live_deferred);
        std::printf("  [nc-pf-parity] ctx=%d est=%zu B >= live_deferred=%zu B PASS\n",
                    test_ctx, est, live_deferred);
        model.bind_drafter(nullptr);
    }
}

}  // namespace

int main() {
    return seppia::test::l0::run_gpu("models_moe_prefill_scratch_parity", [] {
        test_three_family_prefill_matrix();
        test_inkling2_zero_phantom_blas_ws();
        test_nemochonk_unstaged_prefill_dominates_measured();
    });
}
