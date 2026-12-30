#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/stream.h"
#include "core/os.h"
#include "core/perf.h"
#include "l0_harness.h"
#include "seppia/tier.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <vector>

namespace {

using namespace seppia;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_full_snapshot_bytes = 64 * k_mib;

void test_refused_parking_pins_leave_no_pageable_note() {
    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "8192");
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    SEPPIA_TEST_EQ(os::host_mem_info().effective_available_bytes(), 8192 * k_mib);

    cuda::OwnedStream stream = cuda::OwnedStream::create();
    cuda::DeviceBuffer dev_payload(4096);
    CUDA_CHECK(cudaMemsetAsync(dev_payload.data(), 0x5A, dev_payload.bytes(), stream.get()));
    cuda::sync_setup(stream.get());

    perf::state().reset();
    tier::Settings settings{};
    settings.host_mode = tier::HostMode::auto_size;
    settings.planned_host_budget_bytes = 256 * k_mib;
    const auto store = tier::make(settings, tier::Fingerprint{}, k_full_snapshot_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);
    SEPPIA_TEST_EQ(store->stats().host->used_bytes, std::size_t{0});
    {
        test::ScopedEnv low_ram_env("SEPPIA_HOST_RAM_MB", "32");
        const std::array<ConstDeviceSpan, 1> spans{
            ConstDeviceSpan{dev_payload.data(), dev_payload.bytes(), dev_payload.bytes(), 1}};
        const auto id = store->park(tier::Entry{{1, 2, 3}, {}}, spans, stream.get());
        SEPPIA_TEST_CHECK(!id.has_value());
    }
    SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_pin_clamped"), std::size_t{1});
    SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});

    perf::state().reset();
    tier::Settings zero_planned{};
    zero_planned.host_mode = tier::HostMode::auto_size;
    zero_planned.planned_host_budget_bytes = 0;
    const auto zero_store = tier::make(zero_planned, tier::Fingerprint{}, k_full_snapshot_bytes);
    SEPPIA_TEST_CHECK(zero_store == nullptr);
    SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
    SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});
}

}  // namespace

int main() {
    return test::l0::run_gpu("tier_auto_pin_note",
                             [] { test_refused_parking_pins_leave_no_pageable_note(); });
}
