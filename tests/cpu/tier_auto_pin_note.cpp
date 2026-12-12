#include "core/os.h"
#include "core/perf.h"
#include "seppia/tier.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <mutex>
#include <string>

namespace {

using namespace seppia;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_full_snapshot_bytes = 64 * k_mib;

std::string note_reason(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return it == st.notes.end() ? std::string{} : it->second.second;
}

std::size_t note_count(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return it == st.notes.end() ? std::size_t{0} : it->second.first;
}

void test_refused_parking_pins_leave_no_pageable_note() {
    int devices = 0;
    SEPPIA_TEST_CHECK(cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0);
    (void)cudaGetLastError();

    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "1024");
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    if (os::host_mem_info().effective_available_bytes() != 1024 * k_mib) {
        std::printf("SKIP: needs 1 GiB of available memory\n");
        return;
    }

    perf::state().reset();
    tier::Settings settings{};
    settings.host_mode = tier::HostMode::auto_size;
    const auto store = tier::make(settings, tier::Fingerprint{}, k_full_snapshot_bytes);
    SEPPIA_TEST_CHECK(store == nullptr);
    SEPPIA_TEST_EQ(note_count("tier_host_disabled"), std::size_t{1});
    SEPPIA_TEST_CHECK(note_reason("tier_host_disabled").find("cudaHostRegister") !=
                      std::string::npos);
    SEPPIA_TEST_EQ(note_count("host_pin_pageable"), std::size_t{0});
}

}  // namespace

int main() {
    os::set_env("CUDA_VISIBLE_DEVICES", "-1");
    return test::run("tier_auto_pin_note",
                     [] { test_refused_parking_pins_leave_no_pageable_note(); });
}
