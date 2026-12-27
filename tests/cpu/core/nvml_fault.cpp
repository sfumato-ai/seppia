#include "core/os/nvml.h"
#include "core/perf.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::os;

struct MockNvmlState {
    std::atomic<int> init_calls{0};
    std::atomic<int> pci_calls{0};
    std::atomic<int> uuid_calls{0};
    std::atomic<int> index_calls{0};
    std::atomic<int> mem_calls{0};
    std::atomic<int> util_calls{0};
    std::atomic<int> power_calls{0};
    std::atomic<int> temp_calls{0};
    std::atomic<int> proc_calls{0};
    std::atomic<int> gfx_proc_calls{0};
    std::atomic<int> ecc_calls{0};
    std::atomic<int> throttle_calls{0};
    std::atomic<NvmlReturn> init_rc{k_nvml_success};
    std::atomic<NvmlReturn> pci_rc{k_nvml_success};
    std::atomic<NvmlReturn> uuid_rc{k_nvml_success};
    std::atomic<NvmlReturn> index_rc{k_nvml_success};
    std::atomic<NvmlReturn> mem_rc{k_nvml_success};
    std::atomic<NvmlReturn> util_rc{k_nvml_success};
    std::atomic<NvmlReturn> power_rc{k_nvml_success};
    std::atomic<NvmlReturn> proc_rc{k_nvml_success};
    std::atomic<NvmlReturn> gfx_proc_rc{k_nvml_success};
    std::atomic<NvmlReturn> ecc_rc{k_nvml_err_not_supported};
    std::vector<NvmlProcessInfo> compute_procs;
    std::vector<NvmlProcessInfo> graphics_procs;
    std::atomic<bool> use_proc_lists{false};
    std::atomic<int> gfx_grow_steps_remaining{0};
    std::atomic<bool> endless_grow{false};
    std::atomic<unsigned int> forced_insufficient_count{0};
};

MockNvmlState* g_mock = nullptr;

NvmlReturn mock_init() {
    g_mock->init_calls.fetch_add(1, std::memory_order_relaxed);
    return g_mock->init_rc.load(std::memory_order_acquire);
}

NvmlReturn mock_device_by_pci(const char*, NvmlDevice* out) {
    g_mock->pci_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->pci_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) *out = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1000));
    return rc;
}

NvmlReturn mock_device_by_uuid(const char*, NvmlDevice* out) {
    g_mock->uuid_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->uuid_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) *out = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1001));
    return rc;
}

NvmlReturn mock_device_by_index(unsigned int, NvmlDevice* out) {
    g_mock->index_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->index_rc.load(std::memory_order_acquire);
    if (rc == k_nvml_success) *out = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1002));
    return rc;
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

NvmlReturn serve_proc_list(const std::vector<NvmlProcessInfo>& list, NvmlReturn rc,
                           unsigned int* count, NvmlProcessInfo* out,
                           std::atomic<int>* extra_grow_steps = nullptr) {
    const unsigned int forced = g_mock->forced_insufficient_count.load(std::memory_order_acquire);
    if (forced != 0U) {
        *count = forced;
        return k_nvml_err_insufficient_size;
    }
    if (g_mock->endless_grow.load(std::memory_order_acquire)) {
        *count = *count + 1U;
        return k_nvml_err_insufficient_size;
    }
    if (rc != k_nvml_success) {
        if (rc == k_nvml_err_insufficient_size) *count = 2;
        return rc;
    }
    if (extra_grow_steps != nullptr && extra_grow_steps->load(std::memory_order_acquire) > 0) {
        if (extra_grow_steps->fetch_sub(1, std::memory_order_acq_rel) > 0) {
            *count = *count + 1U;
            return k_nvml_err_insufficient_size;
        }
    }
    const auto needed = static_cast<unsigned int>(list.size());
    if (*count < needed) {
        *count = needed;
        return k_nvml_err_insufficient_size;
    }
    for (unsigned int i = 0; i < needed; ++i) out[i] = list[i];
    *count = needed;
    return k_nvml_success;
}

NvmlReturn mock_procs(NvmlDevice, unsigned int* count, NvmlProcessInfo* out) {
    g_mock->proc_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->proc_rc.load(std::memory_order_acquire);
    if (g_mock->use_proc_lists.load(std::memory_order_acquire)) {
        return serve_proc_list(g_mock->compute_procs, rc, count, out);
    }
    if (rc == k_nvml_err_insufficient_size) *count = 2;
    return rc;
}

NvmlReturn mock_gfx_procs(NvmlDevice, unsigned int* count, NvmlProcessInfo* out) {
    g_mock->gfx_proc_calls.fetch_add(1, std::memory_order_relaxed);
    const NvmlReturn rc = g_mock->gfx_proc_rc.load(std::memory_order_acquire);
    return serve_proc_list(g_mock->graphics_procs, rc, count, out,
                           &g_mock->gfx_grow_steps_remaining);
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
    ops.device_by_index = &mock_device_by_index;
    ops.device_by_uuid = &mock_device_by_uuid;
    ops.device_by_pci = &mock_device_by_pci;
    ops.memory_info = &mock_memory_info;
    ops.utilization_rates = &mock_util;
    ops.power_usage = &mock_power;
    ops.power_limit = &mock_power;
    ops.temperature = &mock_temp;
    ops.compute_running_processes = &mock_procs;
    ops.graphics_running_processes = &mock_gfx_procs;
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

void test_process_usage_bytes_compute_and_graphics() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr uint64_t k_pid = 4242;
    constexpr unsigned long long k_na = std::numeric_limits<unsigned long long>::max();
    NvmlDevice dev = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x4000));

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.graphics_procs = {
            NvmlProcessInfo{1111U, 128ULL * k_mib, 0, 0},
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 512ULL * k_mib, 0, 0},
        };
        NvmlClient client(make_mock_ops(), false);
        const auto usage = client.process_usage_bytes(dev, k_pid);
        SEPPIA_TEST_CHECK(usage.has_value());
        SEPPIA_TEST_EQ(*usage, 512 * k_mib);
        SEPPIA_TEST_CHECK(st.gfx_proc_calls.load() >= 2);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.graphics_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 512ULL * k_mib, 0, 0},
        };
        NvmlOps ops = make_mock_ops();
        ops.compute_running_processes = nullptr;
        NvmlClient client(ops, false);
        SEPPIA_TEST_CHECK(!client.has_compute_running_processes());
        SEPPIA_TEST_CHECK(client.has_graphics_running_processes());
        const auto usage = client.process_usage_bytes(dev, k_pid);
        SEPPIA_TEST_CHECK(usage.has_value());
        SEPPIA_TEST_EQ(*usage, 512 * k_mib);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.compute_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 256ULL * k_mib, 0, 0},
        };
        st.graphics_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 512ULL * k_mib, 0, 0},
        };
        NvmlClient client(make_mock_ops(), false);
        const auto usage = client.process_usage_bytes(dev, k_pid);
        SEPPIA_TEST_CHECK(usage.has_value());
        SEPPIA_TEST_EQ(*usage, 512 * k_mib);

        st.compute_procs[0].used_gpu_memory = 768ULL * k_mib;
        const auto usage_compute_max = client.process_usage_bytes(dev, k_pid);
        SEPPIA_TEST_CHECK(usage_compute_max.has_value());
        SEPPIA_TEST_EQ(*usage_compute_max, 768 * k_mib);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.gfx_grow_steps_remaining.store(2, std::memory_order_release);
        st.graphics_procs = {
            NvmlProcessInfo{100U, 64ULL * k_mib, 0, 0},
            NvmlProcessInfo{200U, 64ULL * k_mib, 0, 0},
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 384ULL * k_mib, 0, 0},
            NvmlProcessInfo{400U, 64ULL * k_mib, 0, 0},
        };
        NvmlClient client(make_mock_ops(), false);
        const auto usage = client.process_usage_bytes(dev, k_pid);
        SEPPIA_TEST_CHECK(usage.has_value());
        SEPPIA_TEST_EQ(*usage, 384 * k_mib);
        SEPPIA_TEST_CHECK(st.gfx_proc_calls.load() >= 4);
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.compute_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), k_na, 0, 0},
        };
        st.graphics_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), k_na, 0, 0},
        };
        NvmlClient client(make_mock_ops(), false);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());

        st.graphics_procs[0].used_gpu_memory = 512ULL * k_mib;
        SEPPIA_TEST_EQ(client.process_usage_bytes(dev, k_pid).value_or(0), 512 * k_mib);

        st.proc_rc.store(k_nvml_err_not_supported, std::memory_order_release);
        st.gfx_proc_rc.store(k_nvml_err_no_permission, std::memory_order_release);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_CHECK(client.is_ready());
        SEPPIA_TEST_CHECK(!client.is_faulted());

        NvmlOps no_procs = make_mock_ops();
        no_procs.compute_running_processes = nullptr;
        no_procs.graphics_running_processes = nullptr;
        NvmlClient empty_client(no_procs, false);
        SEPPIA_TEST_CHECK(!empty_client.process_usage_bytes(dev, k_pid).has_value());
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.compute_procs = {
            NvmlProcessInfo{static_cast<unsigned int>(k_pid), 256ULL * k_mib, 0, 0},
        };
        st.gfx_proc_rc.store(k_nvml_err_gpu_is_lost, std::memory_order_release);
        NvmlClient client(make_mock_ops(), false);
        constexpr int k_threads = 8;
        std::barrier gate(k_threads);
        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&] {
                try {
                    gate.arrive_and_wait();
                    if (client.process_usage_bytes(dev, k_pid).has_value()) {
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
        SEPPIA_TEST_CHECK(!client.is_ready());
        const int gfx_calls_after = st.gfx_proc_calls.load();
        SEPPIA_TEST_CHECK(gfx_calls_after >= 1 && gfx_calls_after <= k_threads);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_EQ(st.gfx_proc_calls.load(), gfx_calls_after);
    }
}

void test_soft_errors_and_uuid_index_fallback() {
    constexpr uint64_t k_pid = 4242;
    NvmlDevice dev = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x4000));

    for (NvmlReturn soft : {k_nvml_err_uninitialized, k_nvml_err_invalid_argument,
                            k_nvml_err_not_found, k_nvml_err_driver_not_loaded,
                            k_nvml_err_unknown}) {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.proc_rc.store(soft, std::memory_order_release);
        st.gfx_proc_rc.store(soft, std::memory_order_release);
        perf::state().reset();
        NvmlClient client(make_mock_ops(), true);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_CHECK(client.is_ready());
        SEPPIA_TEST_CHECK(!client.is_faulted());
        SEPPIA_TEST_EQ(test::perf_note_count("nvml_unavailable"), std::size_t{1});
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_EQ(test::perf_note_count("nvml_unavailable"), std::size_t{1});
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.pci_rc.store(k_nvml_err_not_found, std::memory_order_release);
        NvmlClient client(make_mock_ops(), false);
        NvmlDevice found = client.lookup_device("0000:01:00.0", "GPU-1234", 0);
        SEPPIA_TEST_EQ(found, reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1001)));
        SEPPIA_TEST_EQ(st.pci_calls.load(), 1);
        SEPPIA_TEST_EQ(st.uuid_calls.load(), 1);
        SEPPIA_TEST_EQ(st.index_calls.load(), 0);

        st.uuid_rc.store(k_nvml_err_not_supported, std::memory_order_release);
        NvmlDevice idx_dev = client.lookup_device("0000:01:00.0", "GPU-1234", 0);
        SEPPIA_TEST_EQ(idx_dev, reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x1002)));
        SEPPIA_TEST_EQ(st.index_calls.load(), 1);

        NvmlDevice blocked = client.lookup_device("0000:01:00.0", "GPU-1234", 0, false);
        SEPPIA_TEST_EQ(blocked, nullptr);
        SEPPIA_TEST_EQ(st.index_calls.load(), 1);

        SEPPIA_TEST_CHECK(!nvml_index_fallback_safe(true, false, 1, 0));
        SEPPIA_TEST_CHECK(!nvml_index_fallback_safe(true, true, 1, 0));
        SEPPIA_TEST_CHECK(nvml_index_fallback_safe(false, false, 1, 0));
        SEPPIA_TEST_CHECK(!nvml_index_fallback_safe(false, false, 1, 1));
        SEPPIA_TEST_CHECK(!nvml_index_fallback_safe(false, false, 2, 0));
        SEPPIA_TEST_CHECK(nvml_index_fallback_safe(false, true, 2, 1));
        SEPPIA_TEST_CHECK(!nvml_index_fallback_safe(false, true, 2, 2));
    }
}

void test_process_usage_retry_cap_and_entry_cap() {
    constexpr uint64_t k_pid = 4242;
    NvmlDevice dev = reinterpret_cast<NvmlDevice>(static_cast<std::uintptr_t>(0x5000));

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.endless_grow.store(true, std::memory_order_release);
        perf::state().reset();
        NvmlClient client(make_mock_ops(), true);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_CHECK(st.proc_calls.load() > 0 && st.proc_calls.load() <= 8);
        SEPPIA_TEST_CHECK(st.gfx_proc_calls.load() > 0 && st.gfx_proc_calls.load() <= 8);
        SEPPIA_TEST_CHECK(client.is_ready());
        SEPPIA_TEST_CHECK(!client.is_faulted());
        SEPPIA_TEST_EQ(test::perf_note_count("nvml_unavailable"), std::size_t{1});
    }

    for (unsigned int huge_count : {65537U, 0xFFFFFFFFU}) {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.forced_insufficient_count.store(huge_count, std::memory_order_release);
        perf::state().reset();
        NvmlClient client(make_mock_ops(), true);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid).has_value());
        SEPPIA_TEST_EQ(st.proc_calls.load(), 1);
        SEPPIA_TEST_EQ(st.gfx_proc_calls.load(), 1);
        SEPPIA_TEST_CHECK(client.is_ready());
        SEPPIA_TEST_CHECK(!client.is_faulted());
        SEPPIA_TEST_EQ(test::perf_note_count("nvml_unavailable"), std::size_t{1});
    }

    {
        MockNvmlState st{};
        g_mock = &st;
        st.use_proc_lists.store(true, std::memory_order_release);
        st.compute_procs = {NvmlProcessInfo{99999U, 18ULL << 30}};
        NvmlClient client(make_mock_ops(), true);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid, 0).has_value());
        const auto single = client.process_usage_bytes(dev, k_pid, 16ULL << 30);
        SEPPIA_TEST_CHECK(single.has_value());
        SEPPIA_TEST_EQ(*single, std::size_t{18} << 30);
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid, 20ULL << 30).has_value());

        st.compute_procs.push_back(NvmlProcessInfo{88888U, 19ULL << 30});
        SEPPIA_TEST_CHECK(!client.process_usage_bytes(dev, k_pid, 16ULL << 30).has_value());
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_nvml_fault", [] {
        test_healthy_and_non_fatal_errors_do_not_latch();
        test_gpu_is_lost_latches_and_blocks_all_subsequent_calls();
        test_reset_required_and_init_fault_and_concurrent_race();
        test_process_usage_bytes_compute_and_graphics();
        test_soft_errors_and_uuid_index_fallback();
        test_process_usage_retry_cap_and_entry_cap();
    });
}
