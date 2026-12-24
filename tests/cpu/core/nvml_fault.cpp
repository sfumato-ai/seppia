#include "core/os/nvml.h"
#include "core/perf.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::os;

struct MockNvmlState {
    std::atomic<int> init_calls{0};
    std::atomic<int> pci_calls{0};
    std::atomic<int> mem_calls{0};
    std::atomic<int> util_calls{0};
    std::atomic<int> power_calls{0};
    std::atomic<int> temp_calls{0};
    std::atomic<int> proc_calls{0};
    std::atomic<int> ecc_calls{0};
    std::atomic<int> throttle_calls{0};
    std::atomic<NvmlReturn> init_rc{k_nvml_success};
    std::atomic<NvmlReturn> mem_rc{k_nvml_success};
    std::atomic<NvmlReturn> util_rc{k_nvml_success};
    std::atomic<NvmlReturn> power_rc{k_nvml_success};
    std::atomic<NvmlReturn> proc_rc{k_nvml_success};
    std::atomic<NvmlReturn> ecc_rc{k_nvml_err_not_supported};
};

MockNvmlState* g_mock = nullptr;

NvmlReturn mock_init() {
    g_mock->init_calls.fetch_add(1, std::memory_order_relaxed);
    return g_mock->init_rc.load(std::memory_order_acquire);
}

NvmlReturn mock_device_by_pci(const char*, NvmlDevice* out) {
    g_mock->pci_calls.fetch_add(1, std::memory_order_relaxed);
    *out = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1000));
    return k_nvml_success;
}

NvmlReturn mock_memory_info(NvmlDevice, NvmlMemory* out) {
    g_mock->mem_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->mem_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) {
        out->total = 24ULL << 30;
        out->free = 16ULL << 30;
        out->used = 8ULL << 30;
    }
    return rc;
}

NvmlReturn mock_util(NvmlDevice, NvmlUtilization* out) {
    g_mock->util_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->util_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) {
        out->gpu = 42;
        out->memory = 55;
    }
    return rc;
}

NvmlReturn mock_power(NvmlDevice, unsigned int* mw) {
    g_mock->power_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->power_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) *mw = 250000;
    return rc;
}

NvmlReturn mock_temp(NvmlDevice, unsigned int, unsigned int* temp) {
    g_mock->temp_calls.fetch_add(1, std::memory_order_relaxed);
    *temp = 61;
    return k_nvml_success;
}

NvmlReturn mock_procs(NvmlDevice, unsigned int* count, NvmlProcessInfo*) {
    g_mock->proc_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->proc_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_err_insufficient_size) *count = 2;
    return rc;
}

NvmlReturn mock_ecc(NvmlDevice, unsigned int, unsigned int, unsigned long long* out) {
    g_mock->ecc_calls.fetch_add(1, std::memory_order_relaxed);
    *out = 0;
    return g_mock->ecc_rc.load(std::memory_order_acquire);
}

NvmlReturn mock_throttle(NvmlDevice, unsigned long long* mask) {
    g_mock->throttle_calls.fetch_add(1, std::memory_order_relaxed);
    *mask = 0x04ULL;
    return k_nvml_success;
}

NvmlOps make_mock_ops() noexcept {
    NvmlOps ops{};
    ops.init = &mock_init;
    ops.device_by_pci = &mock_device_by_pci;
    ops.memory_info = &mock_memory_info;
    ops.utilization_rates = &mock_util;
    ops.power_usage = &mock_power;
    ops.power_limit = &mock_power;
    ops.temperature = &mock_temp;
    ops.compute_running_processes = &mock_procs;
    ops.total_ecc_errors = &mock_ecc;
    ops.clocks_throttle_reasons = &mock_throttle;
    return ops;
}

void test_healthy_and_non_fatal_errors_do_not_latch() {
    MockNvmlState st{};
    g_mock = &st;
    NvmlClient client(make_mock_ops(), false);
    SEPPIA_TEST_CHECK(client.is_ready());
    SEPPIA_TEST_CHECK(!client.is_faulted());
    SEPPIA_TEST_EQ(st.init_calls.load(), 1);

    NvmlDevice dev = nullptr;
    SEPPIA_TEST_EQ(client.device_by_pci("0000:01:00.0", &dev), k_nvml_success);
    SEPPIA_TEST_CHECK(dev != nullptr);

    NvmlMemory mem{};
    SEPPIA_TEST_EQ(client.memory_info(dev, &mem), k_nvml_success);
    SEPPIA_TEST_EQ(mem.free, 16ULL << 30);

    unsigned long long ecc = 1;
    SEPPIA_TEST_EQ(client.total_ecc_errors(dev, k_nvml_ecc_corrected, k_nvml_volatile_ecc, &ecc),
                   k_nvml_err_not_supported);
    SEPPIA_TEST_CHECK(client.is_ready());
    SEPPIA_TEST_CHECK(!client.is_faulted());

    st.proc_rc.store(k_nvml_err_insufficient_size, std::memory_order_release);
    unsigned int cnt = 0;
    SEPPIA_TEST_EQ(client.compute_running_processes(dev, &cnt, nullptr),
                   k_nvml_err_insufficient_size);
    SEPPIA_TEST_EQ(cnt, 2U);
    SEPPIA_TEST_CHECK(client.is_ready());
    SEPPIA_TEST_CHECK(!client.is_faulted());

    st.power_rc.store(k_nvml_err_no_permission, std::memory_order_release);
    unsigned int mw = 0;
    SEPPIA_TEST_EQ(client.power_usage(dev, &mw), k_nvml_err_no_permission);
    SEPPIA_TEST_CHECK(client.is_ready());
    SEPPIA_TEST_CHECK(!client.is_faulted());
}

void test_gpu_is_lost_latches_and_blocks_all_subsequent_calls() {
    MockNvmlState st{};
    g_mock = &st;
    st.mem_rc.store(k_nvml_err_gpu_is_lost, std::memory_order_release);
    NvmlClient client(make_mock_ops(), true);
    SEPPIA_TEST_CHECK(client.is_ready());

    NvmlDevice dev = nullptr;
    SEPPIA_TEST_EQ(client.device_by_pci("0000:01:00.0", &dev), k_nvml_success);
    const int pci_before = st.pci_calls.load();

    NvmlMemory mem{};
    SEPPIA_TEST_EQ(client.memory_info(dev, &mem), k_nvml_err_gpu_is_lost);
    SEPPIA_TEST_CHECK(client.is_faulted());
    SEPPIA_TEST_CHECK(!client.is_ready());
    SEPPIA_TEST_EQ(client.last_fault_status(), k_nvml_err_gpu_is_lost);
    SEPPIA_TEST_EQ(st.mem_calls.load(), 1);
    SEPPIA_TEST_CHECK(!client.has_memory_info());
    SEPPIA_TEST_CHECK(!client.has_device_by_pci());

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 200; ++i) {
                    NvmlMemory m{};
                    NvmlUtilization u{};
                    unsigned int v = 0;
                    unsigned long long ull = 0;
                    NvmlDevice d = nullptr;
                    if (client.memory_info(dev, &m) != k_nvml_err_gpu_is_lost ||
                        client.utilization_rates(dev, &u) != k_nvml_err_gpu_is_lost ||
                        client.power_usage(dev, &v) != k_nvml_err_gpu_is_lost ||
                        client.temperature(dev, k_nvml_temperature_gpu, &v) !=
                            k_nvml_err_gpu_is_lost ||
                        client.clocks_throttle_reasons(dev, &ull) != k_nvml_err_gpu_is_lost ||
                        client.device_by_pci("0000:01:00.0", &d) != k_nvml_err_gpu_is_lost) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                bad.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();

    SEPPIA_TEST_EQ(bad.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(st.mem_calls.load(), 1);
    SEPPIA_TEST_EQ(st.util_calls.load(), 0);
    SEPPIA_TEST_EQ(st.power_calls.load(), 0);
    SEPPIA_TEST_EQ(st.temp_calls.load(), 0);
    SEPPIA_TEST_EQ(st.throttle_calls.load(), 0);
    SEPPIA_TEST_EQ(st.pci_calls.load(), pci_before);
}

void test_reset_required_and_init_fault_and_concurrent_race() {
    {
        MockNvmlState st{};
        g_mock = &st;
        st.util_rc.store(k_nvml_err_reset_required, std::memory_order_release);
        NvmlClient client(make_mock_ops(), false);
        NvmlDevice dev = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x2000));
        NvmlUtilization u{};
        SEPPIA_TEST_EQ(client.utilization_rates(dev, &u), k_nvml_err_gpu_is_lost);
        SEPPIA_TEST_CHECK(client.is_faulted());
        SEPPIA_TEST_EQ(client.last_fault_status(), k_nvml_err_reset_required);
        SEPPIA_TEST_EQ(st.util_calls.load(), 1);
        SEPPIA_TEST_EQ(client.utilization_rates(dev, &u), k_nvml_err_gpu_is_lost);
        SEPPIA_TEST_EQ(st.util_calls.load(), 1);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.init_rc.store(k_nvml_err_gpu_is_lost, std::memory_order_release);
        NvmlClient client(make_mock_ops(), false);
        SEPPIA_TEST_CHECK(client.is_faulted());
        SEPPIA_TEST_CHECK(!client.is_ready());
        NvmlMemory m{};
        SEPPIA_TEST_EQ(client.memory_info(nullptr, &m), k_nvml_err_gpu_is_lost);
        SEPPIA_TEST_EQ(st.mem_calls.load(), 0);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.mem_rc.store(k_nvml_err_gpu_is_lost, std::memory_order_release);
        NvmlClient client(make_mock_ops(), false);
        NvmlDevice dev = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x3000));
        constexpr int k_threads = 8;
        std::barrier gate(k_threads);
        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&] {
                try {
                    gate.arrive_and_wait();
                    NvmlMemory m{};
                    if (client.memory_info(dev, &m) != k_nvml_err_gpu_is_lost) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                    }
                } catch (...) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_EQ(bad.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(client.is_faulted());
        const int calls_after_race = st.mem_calls.load();
        SEPPIA_TEST_CHECK(calls_after_race >= 1 && calls_after_race <= k_threads);
        NvmlMemory m{};
        SEPPIA_TEST_EQ(client.memory_info(dev, &m), k_nvml_err_gpu_is_lost);
        SEPPIA_TEST_EQ(st.mem_calls.load(), calls_after_race);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_nvml_fault", [] {
        test_healthy_and_non_fatal_errors_do_not_latch();
        test_gpu_is_lost_latches_and_blocks_all_subsequent_calls();
        test_reset_required_and_init_fault_and_concurrent_race();
    });
}
