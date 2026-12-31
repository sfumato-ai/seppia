#include "cuda/probe.h"
#include "engine/live.h"
#include "kernels/blas/blas.h"
#include "l0_harness.h"
#include "models/common/registry.h"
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
        int drafter_count;
    };
    constexpr std::array<FamilyCase, 3> k_families = {{
        {models::ArchFamily::qwen4, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}, 3},
        {models::ArchFamily::qwen35, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}, 3},
        {models::ArchFamily::nemochonk, {spec::Kind::none, spec::Kind::suffix, spec::Kind::mtp}, 3},
    }};

    for (const FamilyCase& fc : k_families) {
        const test::synthetic::SyntheticFamily* sf = test::synthetic::find_family(fc.id);
        SEPPIA_TEST_CHECK(sf != nullptr && sf->ready && sf->write_checkpoint != nullptr);
        const models::Family* fam = models::find_family(fc.id);
        SEPPIA_TEST_CHECK(fam != nullptr && fam->caps.has_runtime);

        test::TempDir tmp(std::string("seppia_740_pf_") + std::string(sf->name));
        test::synthetic::BuildOptions bopts{};
        bopts.with_native_drafter = true;
        bopts.with_lora = false;
        bopts.with_vision = false;
        const test::synthetic::CheckpointPaths cp = sf->write_checkpoint(tmp.path(), bopts);
        const models::DetectedModel det = models::detect_model(cp.model_path);
        const int vocab = std::max(det.config.vocab_size, 256);
        const kv::Format kv_fmt = pick_kv_format(fam->caps, facts);

        const auto p_short = test::synthetic::make_prompt_tokens(cp, vocab, 16, 0x7401u);
        const auto p_edge = test::synthetic::make_prompt_tokens(cp, vocab, 32, 0x7402u);
        const auto p_long = test::synthetic::make_prompt_tokens(cp, vocab, 96, 0x7403u);

        for (int di = 0; di < fc.drafter_count; ++di) {
            const spec::Kind dk = fc.drafters[static_cast<std::size_t>(di)];
            if (dk != spec::Kind::none && !fam->caps.supports_drafter(dk)) continue;
            if (dk == spec::Kind::mtp && !cp.drafter_path.has_value()) continue;

            for (SpillMode sm : {SpillMode::auto_pick, SpillMode::hybrid}) {
                Options opt{};
                opt.model_path = cp.model_path;
                opt.use_cuda_graphs = false;
                opt.kv_grow = false;
                opt.preset = mem::Preset::auto_pick;
                opt.spill_mode = sm;
                opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 512};
                opt.overrides.kv = kv_fmt;
                opt.overrides.drafter = dk;
                opt.overrides.vision_preference = gpu::VisionPreference::off;
                if (dk == spec::Kind::mtp) opt.drafter.weights_path = cp.drafter_path;

                auto eng = open_engine(opt);
                const LiveStats st = eng->live_stats();
                SEPPIA_TEST_CHECK(st.total_layers > 0);
                SEPPIA_TEST_CHECK(st.resident_layers <= st.total_layers);

                const auto g_short = run_greedy(*eng, p_short, 2);
                const auto g_edge = run_greedy(*eng, p_edge, 2);
                const auto g_long = run_greedy(*eng, p_long, 2);
                SEPPIA_TEST_EQ(g_short.size(), std::size_t{2});
                SEPPIA_TEST_EQ(g_edge.size(), std::size_t{2});
                SEPPIA_TEST_EQ(g_long.size(), std::size_t{2});
            }
        }
        std::printf("  [740-models] family=%s PASS\n", std::string(sf->name).c_str());
    }
}

void test_inkling2_zero_phantom_blas_ws() {
    engine::register_builtin_models();
    const gpu::Facts facts = gpu::read(0);

    const test::synthetic::SyntheticFamily* sf =
        test::synthetic::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(sf != nullptr && sf->ready && sf->write_checkpoint != nullptr);
    const models::Family* fam = models::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(fam != nullptr && fam->caps.has_runtime);

    test::TempDir tmp("seppia_740_inkling2");
    test::synthetic::BuildOptions bopts{};
    bopts.with_native_drafter = false;
    bopts.with_lora = false;
    bopts.with_vision = false;
    const test::synthetic::CheckpointPaths cp = sf->write_checkpoint(tmp.path(), bopts);
    const models::DetectedModel det = models::detect_model(cp.model_path);
    const gpu::Paths paths =
        mem::pick(facts, mem::Preset::auto_pick, {}, det.config).precision.paths;

    const int tokens = 64;
    const kernels::moe::Shape shape = nn::moe_shape(det.config);
    const Bf16 dummy_router_w{};
    nn::MoE moe{};
    moe.experts.w13_format = weights::QuantFormat::bf16;
    moe.experts.w2_format = weights::QuantFormat::bf16;
    moe.router_w = &dummy_router_w;
    moe.facts = &facts;
    moe.paths = &paths;
    moe.shape = shape;
    moe.blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    nn::Ctx m_precomputed = nn::Ctx::measure();
    auto pre_logits = m_precomputed.alloc<float>(tokens, shape.experts);
    moe.prefill(m_precomputed, nn::MoePrefillArgs{
                                   .x = {nullptr, tokens, shape.hidden},
                                   .router_logits = pre_logits,
                                   .out = {nullptr, tokens, shape.hidden},
                               });

    nn::Ctx m_internal_router = nn::Ctx::measure();
    moe.prefill(m_internal_router, nn::MoePrefillArgs{
                                       .x = {nullptr, tokens, shape.hidden},
                                       .out = {nullptr, tokens, shape.hidden},
                                   });

    SEPPIA_TEST_CHECK(m_precomputed.total_bytes() < kernels::blas::k_default_workspace_bytes);
    SEPPIA_TEST_CHECK(m_internal_router.total_bytes() >=
                      m_precomputed.total_bytes() + kernels::blas::k_default_workspace_bytes / 2u);

    Options opt{};
    opt.model_path = cp.model_path;
    opt.use_cuda_graphs = false;
    opt.kv_grow = false;
    opt.preset = mem::Preset::auto_pick;
    opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 512};
    opt.overrides.kv = pick_kv_format(fam->caps, facts);
    opt.overrides.drafter = spec::Kind::none;
    opt.overrides.vision_preference = gpu::VisionPreference::off;

    auto eng = open_engine(opt);
    const int vocab = std::max(det.config.vocab_size, 256);
    const auto prompt = test::synthetic::make_prompt_tokens(cp, vocab, 64, 0x7404u);
    const auto out = run_greedy(*eng, prompt, 2);
    SEPPIA_TEST_EQ(out.size(), std::size_t{2});
    std::printf("  [740-models] inkling2 zero-phantom blas_ws PASS (pre=%zu B vs internal=%zu B)\n",
                m_precomputed.total_bytes(), m_internal_router.total_bytes());
}

}  // namespace

int main() {
    return seppia::test::l0::run_gpu("models_moe_prefill_scratch_parity", [] {
        test_three_family_prefill_matrix();
        test_inkling2_zero_phantom_blas_ws();
    });
}
