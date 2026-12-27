#include "core/admission.h"
#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "l0_harness.h"
#include "models/inkling2/internal.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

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
    const admission::Resource k_gpu{admission::ResourceKind::device, device};
    const admission::Ledger::Budget base_budget(ledger, {{k_gpu, std::size_t{0}, {}}});
    ledger.refresh(cuda::observe_memory, false, {&k_gpu, 1});
    const auto snap = ledger.inspect(k_gpu);
    SEPPIA_TEST_CHECK(snap.has_value());
    const std::size_t base_used =
        std::max(snap->account.owned_bytes, snap->account.observed_used_bytes);

    {
        perf::state().reset();
        const admission::Ledger::Budget tight(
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
            const admission::Ledger::Budget step_down_budget(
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
    });
}
