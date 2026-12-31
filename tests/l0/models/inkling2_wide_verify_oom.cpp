#include "mem/admission.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "l0_harness.h"
#include "models/inkling2/internal.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace {

using namespace seppia;
using namespace seppia::models::inkling2;
using namespace seppia::test::l0;

std::size_t synthetic_scratch_bytes(int max_t, const WideVerifyRuntime&) {
    return static_cast<std::size_t>(max_t) * (std::size_t{2} << 20);
}

void noop_bind_tables(WideVerifyRuntime&, Stream) {}

void test_wide_verify_oom_atomic_and_unpoisoned(GpuContext& ctx) {
    VramScope vram;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    auto& ledger = cuda::memory_ledger();
    const mem::Resource k_gpu{mem::ResourceKind::device, device};
    const mem::CeilingScope base_budget(ledger, {{k_gpu, std::size_t{0}, {}}});
    ledger.refresh(cuda::observe_memory, false, {&k_gpu, 1});
    const auto snap = ledger.probe(k_gpu);
    SEPPIA_TEST_CHECK(snap.has_value());
    const std::size_t base_used =
        std::max(snap->account.owned_bytes, snap->account.observed_used_bytes);

    {
        perf::state().reset();
        const mem::CeilingScope tight(
            ledger, {{k_gpu, snap->account.free_bytes, base_used}});
        WideVerifyRuntime wide{};
        const bool ok1 = init_wide_verify_runtime(wide, 128, false, 0, ctx.stream.get(),
                                                  synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(!ok1);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_CHECK(!wide.host_buf);
        SEPPIA_TEST_CHECK(wide.results_host == nullptr);
        SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{1});

        const bool ok2 = init_wide_verify_runtime(wide, 128, false, 0, ctx.stream.get(),
                                                  synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(!ok2);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{1});
    }

    {
        perf::state().reset();
        WideVerifyRuntime wide{};
        SEPPIA_TEST_THROWS(
            (void)init_wide_verify_runtime(
                wide, 16, false, 0, ctx.stream.get(), synthetic_scratch_bytes,
                [](WideVerifyRuntime&, Stream) { throw std::runtime_error("injected upload fail"); }),
            std::runtime_error);
        SEPPIA_TEST_CHECK(!wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 0);
        SEPPIA_TEST_CHECK(!wide.dev_buf);
        SEPPIA_TEST_CHECK(!wide.host_buf);
        SEPPIA_TEST_CHECK(wide.results_host == nullptr);

        const bool recovered = init_wide_verify_runtime(
            wide, 16, false, 0, ctx.stream.get(), synthetic_scratch_bytes, noop_bind_tables);
        SEPPIA_TEST_CHECK(recovered);
        SEPPIA_TEST_CHECK(wide.initialized);
        SEPPIA_TEST_EQ(wide.max_tokens, 16);
        SEPPIA_TEST_CHECK(static_cast<bool>(wide.dev_buf));
        SEPPIA_TEST_CHECK(wide.results_host != nullptr);
    }

    {
        perf::state().reset();
        WideVerifyRuntime wide{};
        const auto probe_need = [&](int cand) {
            WideVerifyRuntime p{};
            const std::size_t sc = synthetic_scratch_bytes(cand, p);
            return sc + static_cast<std::size_t>(cand) * (std::size_t{4} << 20);
        };
        const std::size_t cap_16 = base_used + probe_need(16) + (std::size_t{80} << 20);
        const std::size_t cap_128 = base_used + probe_need(128);
        if (cap_16 < cap_128) {
            const mem::CeilingScope step_down_budget(
                ledger, {{k_gpu, std::size_t{0}, cap_16}});
            const bool ok = init_wide_verify_runtime(
                wide, 128, false, 0, ctx.stream.get(), synthetic_scratch_bytes, noop_bind_tables);
            SEPPIA_TEST_CHECK(ok);
            SEPPIA_TEST_CHECK(wide.initialized);
            SEPPIA_TEST_CHECK(wide.max_tokens >= 16 && wide.max_tokens < 128);
            SEPPIA_TEST_CHECK(static_cast<bool>(wide.dev_buf));
            SEPPIA_TEST_EQ(test::perf_note_count("wide_verify_oom"), std::size_t{0});
        }
    }

    ctx.sync();
    vram.check_clean("inkling2_wide_verify_oom");
}

void test_measure_batch_scratch_dominates_all_buckets() {
    namespace attn = seppia::kernels::attn;
    const int max_top_k = seppia::kernels::head::pruned::k_max_top_k;
    const std::array<std::pair<nn::HeadSamplePath, int>, 3> head_paths = {{
        {nn::HeadSamplePath::dense_logits, 0},
        {nn::HeadSamplePath::pruned_argmax, 1},
        {nn::HeadSamplePath::pruned_topk, max_top_k},
    }};

    for (int sms : {82, 128, 170, 188}) {
        gpu::Facts facts{};
        facts.cc_major = (sms >= 170) ? 12 : 8;
        facts.cc_minor = (sms == 82) ? 6 : (sms == 128 ? 9 : 0);
        facts.sms = sms;
        facts.has_l2_evict_first = true;
        facts.has_pdl = (facts.cc_major >= 9);
        gpu::Paths paths{};
        paths.l2_evict_first = true;
        paths.pdl = facts.has_pdl;

        for (const auto& [max_slots, max_rows] : std::array<std::pair<int, int>, 4>{
                 {{1, 1}, {4, 16}, {8, 48}, {16, 64}}}) {
            Model model(Model::MeasureOnlyTag{}, facts, paths, max_slots, max_rows);
            const std::size_t arena_bytes = model.measure_batch_scratch_bytes(max_rows);
            SEPPIA_TEST_CHECK(arena_bytes >
                              attn::decode_paged_scratch_bytes_for(1, 1, sms, 0));

            for (const auto& [hp, tk] : head_paths) {
                const std::size_t solo_need =
                    model.measure_batch_step_bytes(k_step_batch_solo, hp, tk, false, 1, 1);
                SEPPIA_TEST_CHECK(solo_need <= arena_bytes);
            }

            const int max_nonspec = std::min(max_slots, max_rows);
            for (int b = 1; b <= max_nonspec; ++b) {
                for (const auto& [hp, tk] : head_paths) {
                    const std::size_t need =
                        model.measure_batch_step_bytes(k_step_batch_multi, hp, tk, false, b, b);
                    SEPPIA_TEST_CHECK(need <= arena_bytes);
                }
            }

            for (int r = 1; r <= max_rows; ++r) {
                const std::size_t need_b1 = model.measure_batch_step_bytes(
                    k_step_batch_multi, nn::HeadSamplePath::dense_logits, 0, true, 1, r);
                SEPPIA_TEST_CHECK(need_b1 <= arena_bytes);
                const int b_hi = std::min(max_slots, r);
                if (b_hi > 1) {
                    const std::size_t need_bhi = model.measure_batch_step_bytes(
                        k_step_batch_multi, nn::HeadSamplePath::dense_logits, 0, true, b_hi, r);
                    SEPPIA_TEST_CHECK(need_bhi <= arena_bytes);
                }
            }

            if (sms == 128 && max_slots == 8 && max_rows == 48) {
                for (const auto& [hp, tk] : head_paths) {
                    const std::size_t need_40 =
                        model.measure_batch_step_bytes(k_step_batch_multi, hp, tk, true, 1, 40);
                    SEPPIA_TEST_CHECK(need_40 <= arena_bytes);
                }
            }
        }
    }
}

void test_inkling2_scratch_arena_fixed_ssot(GpuContext& ctx) {
    VramScope vram;
    ModelConfig synth_cfg = ModelConfig::inkling2_mini();
    synth_cfg.num_layers = 8;
    synth_cfg.loop_start = 2;
    synth_cfg.loop_end = 6;
    synth_cfg.loop_passes = 2;
    synth_cfg.hidden = 512;
    synth_cfg.q_heads = 8;
    synth_cfg.kv_heads = 2;
    synth_cfg.head_dim = 64;
    synth_cfg.inter_size = 256;
    synth_cfg.experts = 8;
    synth_cfg.top_k = 2;
    synth_cfg.vocab_size = 4096;
    synth_cfg.vocab_padded = 4096;
    const ArchParams synth_arch = ArchParams::from_config(synth_cfg, {}, 2);
    SEPPIA_TEST_CHECK(!synth_arch.is_prod());

    mem::Profile profile{};
    profile.prefill_chunk_tokens = 256;
    profile.precision.kv = kv::Format::int8;
    profile.precision.paths = ctx.paths;

    for (const ArchParams& arch : {ArchParams::production(), synth_arch}) {
        for (const bool enable_spec : {false, true}) {
            State st{};
            st.arch = arch;
            st.init_layout();
            st.kv.max_ctx = 4096;
            st.kv.format = kv::Format::int8;
            const int max_m = enable_spec ? k_decode_widths.back() : 1;
            const std::size_t dec_bytes = estimate_decode_scratch_bytes(arch, max_m);
            const std::size_t pf_bytes = std::max(dec_bytes, std::size_t{4} << 20);
            auto arena = ScratchArena::create(ctx.facts, profile, st, enable_spec, pf_bytes,
                                              dec_bytes, ctx.stream.get());
            SEPPIA_TEST_CHECK(arena != nullptr);
            SEPPIA_TEST_CHECK(arena->arena.capacity_bytes() >=
                              std::max(pf_bytes, dec_bytes));
            arena.reset();
        }
    }
    ctx.sync();
    vram.check_clean("inkling2_scratch_arena_fixed_ssot");
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return 77;
    }
    return seppia::test::run("inkling2_wide_verify_oom", [] {
        GpuContext ctx;
        test_wide_verify_oom_atomic_and_unpoisoned(ctx);
        test_measure_batch_scratch_dominates_all_buckets();
        test_inkling2_scratch_arena_fixed_ssot(ctx);
    });
}
