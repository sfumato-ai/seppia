#include "cuda/probe.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/vmm.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

bool has_cuda_device() noexcept {
    if (!cuda::has_driver()) return false;
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void test_host_grants() {
    using namespace mem;
    auto& ledger = cuda::memory_ledger();
    const auto page = os::page_size_bytes();
    const auto check = [&](std::size_t bytes) {
        for (const auto& limit : ledger.snapshot().limits) {
            const auto& account = limit.account;
            SEPPIA_TEST_EQ(account.pending_bytes, 0u);
            SEPPIA_TEST_EQ(account.pending_owned_bytes, 0u);
            SEPPIA_TEST_EQ(account.owned_bytes, limit.resource.kind == ResourceKind::pin ? 0u : bytes);
        }
    };
    auto source = cuda::PinnedHost::unpinned(page + 1);
    SEPPIA_TEST_THROWS(source.pin(page, 2), std::out_of_range);
    SEPPIA_TEST_THROWS(source.pin(page + 1, 1), std::out_of_range);
    SEPPIA_TEST_THROWS((void)cuda::PinnedHost::unpinned(0), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cuda::PinnedHost::unpinned(std::numeric_limits<std::size_t>::max()),
                       std::overflow_error);
    check(2 * page);
    auto destination = cuda::PinnedHost::unpinned(1);
    check(3 * page);
    destination = std::move(source);
    SEPPIA_TEST_CHECK(!source);
    check(2 * page);
    destination.unpin();
    check(2 * page);
    for (const auto kind : {ResourceKind::ram, ResourceKind::commit}) {
        const CeilingScope budget(ledger, {{{kind}, 0, 3 * page - 1}});
        SEPPIA_TEST_THROWS((void)cuda::PinnedHost::unpinned(1), Exhausted);
        check(2 * page);
    }
    destination.reset();
    check(0);
    ledger.verify();
}

void test_try_pin_contract() {
    std::string err;
    SEPPIA_TEST_CHECK(!cuda::try_pin(0, 0, &err).has_value());
    SEPPIA_TEST_CHECK(err.find("0 bytes") != std::string::npos);

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("SEPPIA_HOST_PIN_LIMIT_MB") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, 0, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{1});
        SEPPIA_TEST_EQ(test::perf_note_reason("host_pin_pageable"), std::string("pin_quota"));

        err.clear();
        SEPPIA_TEST_CHECK(buf.device_ptr(&err) == nullptr);
        SEPPIA_TEST_CHECK(err.find("cudaHostGetDevicePointer failed") != std::string::npos);
    }

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
        const std::size_t page_bytes = os::page_size_bytes();
        const std::size_t over_limit_bytes = (std::size_t{1} << 20) + 1;
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(over_limit_bytes, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});

        const std::size_t before_pinned_bytes = cuda::PinnedHost::total_pinned_bytes();
        if (auto mapped = cuda::try_map(128, 0)) {
            SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(),
                           before_pinned_bytes + page_bytes);
            mapped.reset();
        }
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), before_pinned_bytes);

        if (!cuda::has_driver()) {
            err.clear();
            SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
            SEPPIA_TEST_CHECK(err.find("NVIDIA CUDA driver not found") != std::string::npos);
            SEPPIA_TEST_THROWS((void)cuda::DeviceBuffer(64), std::runtime_error);
            SEPPIA_TEST_THROWS((void)cuda::MappedHost(64), std::runtime_error);
        }
    }

    {
        test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, std::size_t{8} << 20, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("headroom") != std::string::npos);

        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(std::size_t{5} << 20, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, std::size_t{8} << 20, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);

        test::ScopedEnv headroom_env("SEPPIA_HOST_PIN_HEADROOM_MB", "8");
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("headroom") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});
    }

    {
        cuda::PinnedHost u1 = cuda::PinnedHost::unpinned(8192);
        SEPPIA_TEST_CHECK(!u1.is_pinned());
        SEPPIA_TEST_CHECK(u1.device_ptr() == nullptr);
        cuda::PinnedHost u2(std::move(u1));
        SEPPIA_TEST_CHECK(u1.data() == nullptr && u2.bytes() == 8192);
        cuda::PinnedHost u3;
        u3 = std::move(u2);
        SEPPIA_TEST_CHECK(u2.data() == nullptr && u3.bytes() == 8192);
        if (has_cuda_device()) {
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
            if (u3.pin(4096, 4096)) {
                SEPPIA_TEST_CHECK(u3.is_pinned());
                SEPPIA_TEST_CHECK(u3.device_ptr() == nullptr);
                u3.unpin();
            }
            if (u3.pin(0, 8192)) {
                void* p_dev = u3.device_ptr();
                cuda::PinnedHost u4(std::move(u3));
                SEPPIA_TEST_CHECK(u3.device_ptr() == nullptr);
                SEPPIA_TEST_EQ(u4.device_ptr(), p_dev);
                cuda::PinnedHost u5;
                u5 = std::move(u4);
                SEPPIA_TEST_CHECK(u4.device_ptr() == nullptr);
                SEPPIA_TEST_EQ(u5.device_ptr(), p_dev);
                u5.reset();
                SEPPIA_TEST_CHECK(u5.data() == nullptr && u5.device_ptr() == nullptr);
            }
        } else {
            u3.reset();
            SEPPIA_TEST_CHECK(u3.data() == nullptr);
        }
    }
}

void test_host_refresh() {
    using namespace mem;
    auto& ledger = cuda::memory_ledger();
    constexpr Resource k_ram{ResourceKind::ram};
    constexpr Resource k_commit{ResourceKind::commit};
    constexpr Resource k_pin{ResourceKind::pin};
    cuda::refresh_host_memory();
    const auto original = ledger.probe(k_pin)->account.cap_bytes;
    const auto page = os::page_size_bytes();
    {
        const CeilingScope budget(ledger, {{k_ram, page, {}}, {k_commit, 2 * page, {}}});
        ledger.refresh(cuda::observe_memory);
        SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.floor_bytes, page);
        SEPPIA_TEST_EQ(ledger.probe(k_commit)->account.floor_bytes, 2 * page);
    }
    SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.floor_bytes, 0u);
    SEPPIA_TEST_EQ(ledger.probe(k_commit)->account.floor_bytes, 0u);
    {
        test::ScopedEnv disabled("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        cuda::refresh_host_memory();
        SEPPIA_TEST_EQ(ledger.probe(k_pin)->account.cap_bytes.value(), 0u);
        SEPPIA_TEST_CHECK(!cuda::try_pin(1));
        SEPPIA_TEST_CHECK(!cuda::try_map(1));
        SEPPIA_TEST_THROWS((void)cuda::MappedHost(1), Exhausted);
        auto pageable = cuda::PinnedHost::unpinned(1);
        SEPPIA_TEST_CHECK(!pageable.pin(0, 1));
        SEPPIA_TEST_EQ(ledger.probe(k_ram)->account.owned_bytes, page);
        SEPPIA_TEST_EQ(ledger.probe(k_pin)->account.owned_bytes, 0u);
    }
    cuda::refresh_host_memory();
    SEPPIA_TEST_CHECK(ledger.probe(k_pin)->account.cap_bytes == original);
    const bool has_cgroup = os::host_capacity().cgroup_available_bytes.has_value();
    SEPPIA_TEST_EQ(ledger.probe({ResourceKind::cgroup}).has_value(), has_cgroup);
    const auto initial = ledger.snapshot();
    SEPPIA_TEST_EQ(initial.limits.size(), has_cgroup ? 4u : 3u);
    for (const auto& scope : initial.limits) {
        const CeilingScope budget(ledger, {{scope.resource, 0, page - 1}});
        try {
            (void)cuda::MappedHost(1);
            SEPPIA_TEST_CHECK(false);
        } catch (const Exhausted& error) {
            SEPPIA_TEST_EQ(error.resource, scope.resource);
            SEPPIA_TEST_EQ(error.shortfall_bytes.value(), 1u);
        }
        SEPPIA_TEST_CHECK(!cuda::try_map(1));
        SEPPIA_TEST_CHECK(!cuda::try_pin(1));
        for (const auto& limit : ledger.snapshot().limits) {
            SEPPIA_TEST_EQ(limit.account.owned_bytes, 0u);
            SEPPIA_TEST_EQ(limit.account.pending_owned_bytes, 0u);
        }
    }
    {
        test::ScopedEnv small_ram("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_limit("SEPPIA_HOST_PIN_LIMIT_MB", "4");
        auto first = cuda::PinnedHost::unpinned(std::size_t{3} << 20);
        cuda::refresh_host_memory();
        SEPPIA_TEST_CHECK(ledger.probe(k_ram)->account.free_bytes <= (std::size_t{1} << 20));
        SEPPIA_TEST_CHECK(!cuda::try_pin(1));
        SEPPIA_TEST_CHECK(!cuda::try_map(1));
    }
    cuda::refresh_host_memory();
    ledger.verify();
}

void check_gpu_roundtrip(void* dev_ptr, std::size_t bytes, uint8_t seed) {
    std::vector<uint8_t> src(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        src[i] = static_cast<uint8_t>((seed + i * 31u) & 0xFFu);
    }
    SEPPIA_TEST_EQ(cudaMemcpy(dev_ptr, src.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    std::vector<uint8_t> dst(bytes, 0);
    SEPPIA_TEST_EQ(cudaMemcpy(dst.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    SEPPIA_TEST_CHECK(dst == src);
}

void test_heap_reserve_policy() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_mib = std::size_t{1} << 20;

    const std::size_t gran = 2 * k_mib;
    const std::size_t floor = 200 * k_mib;
    const std::vector<std::size_t> expected = {
        8 * k_gib, 4 * k_gib, 2 * k_gib, 1 * k_gib, 512 * k_mib, 256 * k_mib, 200 * k_mib, 0,
    };
    std::size_t cur = 16 * k_gib;
    for (const std::size_t want : expected) {
        cur = cuda::next_reserve_retry_bytes(cur, floor, gran);
        SEPPIA_TEST_EQ(cur, want);
    }
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(floor, floor, gran), std::size_t{0});
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(16 * k_gib, floor, 0), std::size_t{0});
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(6 * k_mib, 4 * k_mib, gran), 4 * k_mib);
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(4 * k_mib, 4 * k_mib, gran), std::size_t{0});
}

void test_vmm_supported_probe() {
    SEPPIA_TEST_THROWS((void)cuda::vmm_supported(-2), std::invalid_argument);
    if (has_cuda_device()) {
        const bool ok = cuda::vmm_supported();
        int dev = 0;
        SEPPIA_TEST_EQ(cudaGetDevice(&dev), cudaSuccess);
        SEPPIA_TEST_EQ(ok, cuda::vmm_supported(dev));
    }
}

void test_heap_fallback_slab_alloc() {
    if (!has_cuda_device()) return;

    perf::state().reset();
    cuda::Heap heap = cuda::Heap::make_fallback();
    SEPPIA_TEST_CHECK(heap.is_fallback());

    struct Allocation {
        void* ptr = nullptr;
        std::size_t bytes = 0;
        std::size_t align_bytes = 0;
        uint8_t seed = 0;
    };
    std::vector<Allocation> allocs = {
        {nullptr, 4096, 256, 0x11},
        {nullptr, 1024, 512, 0x22},
        {nullptr, std::size_t{20} << 20, 4096, 0x33},
        {nullptr, 8192, 256, 0x44},
    };
    for (Allocation& a : allocs) {
        a.ptr = heap.alloc(a.bytes, a.align_bytes);
        SEPPIA_TEST_CHECK(a.ptr != nullptr);
        SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(a.ptr) % a.align_bytes, std::size_t{0});
    }
    SEPPIA_TEST_EQ(test::perf_note_count("vmm_fallback"), std::size_t{1});
    SEPPIA_TEST_CHECK(heap.used_bytes() > 0);
    SEPPIA_TEST_CHECK(heap.used_bytes() <= heap.mapped_bytes());
    SEPPIA_TEST_CHECK(heap.mapped_bytes() <= (std::size_t{36} << 20) + 4096);
    SEPPIA_TEST_CHECK(heap.granularity_bytes() > 0);

    for (std::size_t i = 0; i < allocs.size(); ++i) {
        const auto a_lo = reinterpret_cast<std::uintptr_t>(allocs[i].ptr);
        const auto a_hi = a_lo + allocs[i].bytes;
        for (std::size_t j = i + 1; j < allocs.size(); ++j) {
            const auto b_lo = reinterpret_cast<std::uintptr_t>(allocs[j].ptr);
            const auto b_hi = b_lo + allocs[j].bytes;
            SEPPIA_TEST_CHECK(a_hi <= b_lo || b_hi <= a_lo);
        }
    }

    for (const Allocation& a : allocs) {
        check_gpu_roundtrip(a.ptr, std::min<std::size_t>(a.bytes, 4096), a.seed);
    }

    const std::size_t saved_used = heap.used_bytes();
    const std::size_t saved_mapped = heap.mapped_bytes();

    cuda::Heap moved(std::move(heap));
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(moved.used_bytes(), saved_used);
    SEPPIA_TEST_EQ(moved.mapped_bytes(), saved_mapped);

    cuda::Heap assigned;
    assigned = std::move(moved);
    SEPPIA_TEST_EQ(moved.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(moved.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.used_bytes(), saved_used);
    SEPPIA_TEST_EQ(assigned.mapped_bytes(), saved_mapped);

    assigned.trim();
    assigned.shrink(0);
    check_gpu_roundtrip(allocs[0].ptr, 1024, 0x55);

    assigned.release();
    SEPPIA_TEST_EQ(assigned.base(), nullptr);
    SEPPIA_TEST_EQ(assigned.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.granularity_bytes(), std::size_t{0});
    SEPPIA_TEST_CHECK(assigned.is_fallback());

    SEPPIA_TEST_CHECK(assigned.detach_tail_chunks(0, 4096).empty());
    cuda::VmmChunk empty_chunk{};
    SEPPIA_TEST_CHECK(empty_chunk.handle == 0 && empty_chunk.bytes == 0);
    cuda::VmmChunk moved_chunk(std::move(empty_chunk));
    SEPPIA_TEST_CHECK(moved_chunk.handle == 0);
    std::vector<cuda::VmmChunk> bad_chunks;
    bad_chunks.push_back(std::move(moved_chunk));
    SEPPIA_TEST_THROWS(assigned.attach_tail_chunks(std::move(bad_chunks)), std::logic_error);

    void* reused = assigned.alloc(4096, 256);
    SEPPIA_TEST_CHECK(reused != nullptr);
    check_gpu_roundtrip(reused, 4096, 0x66);
    assigned.release();
}

void test_heap_fallback_contiguous_reserve() {
    if (!has_cuda_device()) return;

    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_total = 4 * k_mib;

    cuda::Heap heap = cuda::Heap::make_fallback();
    heap.reserve(k_total);
    SEPPIA_TEST_CHECK(heap.base() != nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_CHECK(heap.granularity_bytes() > 0);

    void* slice_a = heap.reserve_slice(1 * k_mib, 256);
    void* slice_b = heap.reserve_slice(2 * k_mib, 512);
    SEPPIA_TEST_EQ(slice_a, heap.base());
    const auto base_addr = reinterpret_cast<std::uintptr_t>(heap.base());
    const auto b_addr = reinterpret_cast<std::uintptr_t>(slice_b);
    SEPPIA_TEST_CHECK(b_addr >= base_addr + 1 * k_mib);
    SEPPIA_TEST_CHECK(b_addr + 2 * k_mib <= base_addr + k_total);
    SEPPIA_TEST_EQ(b_addr % 512, std::size_t{0});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

    heap.grow(1 * k_mib);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), 1 * k_mib);
    heap.grow(k_total);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), k_total);

    bool threw_bad_alloc = false;
    try {
        heap.grow(k_total + 1);
    } catch (const std::bad_alloc&) {
        threw_bad_alloc = true;
    }
    SEPPIA_TEST_CHECK(threw_bad_alloc);

    check_gpu_roundtrip(slice_a, 4096, 0x77);
    check_gpu_roundtrip(slice_b, 4096, 0x88);

    heap.release();
    SEPPIA_TEST_EQ(heap.base(), nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});

    heap.reserve(k_mib);
    void* fixed_a = heap.alloc(4096, 256);
    void* fixed_b = heap.alloc(8192, 512);
    SEPPIA_TEST_EQ(fixed_a, heap.base());
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(fixed_b) % 512, std::size_t{0});
    SEPPIA_TEST_CHECK(heap.mapped_bytes() >= 4096 + 8192);
    check_gpu_roundtrip(fixed_a, 4096, 0x91);
    check_gpu_roundtrip(fixed_b, 4096, 0x92);
    heap.release();
}

void test_heap_vmm_lifecycle() {
    if (!has_cuda_device() || !cuda::vmm_supported()) return;

    cuda::Heap heap;
    SEPPIA_TEST_CHECK(!heap.is_fallback());
    void* p1 = heap.alloc(4096, 256);
    SEPPIA_TEST_CHECK(p1 != nullptr);
    SEPPIA_TEST_CHECK(heap.base() != nullptr);
    const std::size_t gran = heap.granularity_bytes();
    SEPPIA_TEST_CHECK(gran > 0);
    SEPPIA_TEST_CHECK(heap.mapped_bytes() >= gran);
    check_gpu_roundtrip(p1, 4096, 0x99);

    heap.grow(gran * 3, gran);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran * 3);
    heap.shrink(gran);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);
    heap.trim();
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);
    check_gpu_roundtrip(p1, 4096, 0xAA);

    bool threw_bad_alloc = false;
    try {
        heap.grow(std::numeric_limits<std::size_t>::max());
    } catch (const std::bad_alloc&) {
        threw_bad_alloc = true;
    }
    SEPPIA_TEST_CHECK(threw_bad_alloc);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);

    heap.release();
    SEPPIA_TEST_EQ(heap.base(), nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});
}

void test_try_map_and_try_pin_concurrent_cap_tsan() {
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
    test::ScopedEnv headroom_env("SEPPIA_HOST_PIN_HEADROOM_MB", "0");
    constexpr std::size_t k_cap_bytes = std::size_t{1} << 20;
    const std::size_t before = cuda::PinnedHost::total_pinned_bytes();
    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> cap_violations{0};
    std::atomic<int> succeeded{0};
    std::vector<std::exception_ptr> errors(k_threads);
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int iter = 0; iter < 64; ++iter) {
                    if ((t + iter) % 2 == 0) {
                        auto p = cuda::try_pin(std::size_t{256} << 10, 0);
                        if (p) succeeded.fetch_add(1, std::memory_order_relaxed);
                        if (cuda::PinnedHost::total_pinned_bytes() > before + k_cap_bytes) {
                            cap_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        p.reset();
                    } else {
                        auto m = cuda::try_map(std::size_t{256} << 10, 0);
                        if (m) succeeded.fetch_add(1, std::memory_order_relaxed);
                        if (cuda::PinnedHost::total_pinned_bytes() > before + k_cap_bytes) {
                            cap_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        m.reset();
                    }
                }
            } catch (...) {
                errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    for (const auto& err : errors) {
        if (err) std::rethrow_exception(err);
    }
    if (has_cuda_device()) {
        SEPPIA_TEST_CHECK(succeeded.load(std::memory_order_acquire) > 0);
    }
    SEPPIA_TEST_EQ(cap_violations.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), before);
}

void test_pinned_host_rollback_and_upfront_floor() {
    const std::size_t page = os::page_size_bytes();
    {
        test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "4");
        SEPPIA_TEST_THROWS((void)cuda::PinnedHost(page, std::size_t{8} << 20),
                           mem::Exhausted);
        cuda::memory_ledger().verify();
    }
    if (!has_cuda_device()) return;
    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
        test::ScopedEnv headroom_env("SEPPIA_HOST_PIN_HEADROOM_MB", "0");
        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(std::size_t{2} << 20);
        SEPPIA_TEST_CHECK(buf.pin(0, page, 0));
        SEPPIA_TEST_CHECK(buf.is_pinned());
        void* const orig_dev = buf.device_ptr();
        std::string err;
        SEPPIA_TEST_CHECK(!buf.pin(0, std::size_t{2} << 20, 0, nullptr, &err));
        SEPPIA_TEST_CHECK(buf.is_pinned());
        SEPPIA_TEST_EQ(buf.device_ptr(), orig_dev);
        buf.reset();
        cuda::memory_ledger().verify();
    }
}

void test_vmm_grow_rollback_and_transfer_batched_sync() {
    if (!has_cuda_device() || !cuda::vmm_supported()) return;
    const std::size_t gran = cuda::vmm_granularity_bytes();
    SEPPIA_TEST_CHECK(gran > 0);

    {
        cuda::Heap heap;
        heap.reserve(gran * 4);
        heap.grow(gran, gran);
        const mem::Resource dev{mem::ResourceKind::device, heap.device()};
        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory, false, std::span(&dev, 1));
        const std::size_t cur_owned = ledger.probe(dev)->account.owned_bytes;
        const mem::CeilingScope tight(ledger, {{dev, 0, cur_owned + gran}});
        SEPPIA_TEST_THROWS(heap.grow(gran * 3, gran), mem::Exhausted);
        SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);
        heap.release();
    }

    {
        cuda::Heap donor;
        cuda::Heap recv0;
        cuda::Heap recv1;
        donor.reserve(gran * 4);
        recv0.reserve(gran * 4);
        recv1.reserve(gran * 4);
        donor.grow(gran * 2, gran);

        std::vector<cuda::VmmChunk> pool;
        std::array<cuda::Heap*, 3> heaps{&donor, &recv0, &recv1};
        std::array<cuda::VmmTarget, 3> targets{{
            cuda::VmmTarget{.bytes = 0, .donated = 2},
            cuda::VmmTarget{.bytes = gran, .borrowed = {0}},
            cuda::VmmTarget{.bytes = gran, .borrowed = {1}},
        }};
        const uint64_t syncs_before = cuda::detail::wddm_sync_count();
        cuda::transfer_vmm(heaps, targets, pool);
        const uint64_t syncs_after = cuda::detail::wddm_sync_count();
        const uint64_t expected_syncs = cuda::detail::is_wddm_device(donor.device()) ? 1u : 0u;
        SEPPIA_TEST_EQ(syncs_after - syncs_before, expected_syncs);
        SEPPIA_TEST_EQ(donor.mapped_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(recv0.mapped_bytes(), gran);
        SEPPIA_TEST_EQ(recv1.mapped_bytes(), gran);
        donor.release();
        recv0.release();
        recv1.release();
        pool.clear();
    }
    cuda::memory_ledger().verify();
}

void test_headroom_overflow_no_exception_leak() {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    std::string err;

    for (std::size_t huge_headroom : {k_max, k_max - 1024}) {
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, huge_headroom, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});

        SEPPIA_TEST_CHECK(!cuda::try_map(4096, huge_headroom).has_value());

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(
            !buf.pin(0, 4096, huge_headroom, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_reason("host_pin_pageable"), std::string("low_host_ram"));
        buf.reset();

        SEPPIA_TEST_THROWS((void)cuda::PinnedHost(4096, huge_headroom), mem::Exhausted);
        SEPPIA_TEST_THROWS((void)cuda::MappedHost(4096, huge_headroom), mem::Exhausted);
    }

    cuda::memory_ledger().verify();
}

void test_transfer_vmm_happy_path_erases_tombstones() {
    if (!has_cuda_device() || !cuda::vmm_supported(0)) return;
    const std::size_t gran = cuda::vmm_granularity_bytes(0);
    SEPPIA_TEST_CHECK(gran > 0);

    cuda::Heap donor;
    cuda::Heap receiver;
    donor.reserve(2 * gran);
    donor.grow(2 * gran, gran, true);
    receiver.reserve(2 * gran);

    std::vector<cuda::VmmChunk> pool;
    pool.emplace_back(gran, 0);
    pool.emplace_back(gran, 0);

    const std::array<cuda::Heap* const, 2> heaps{&donor, &receiver};
    std::array<cuda::VmmTarget, 2> targets{};
    targets[0].bytes = gran;
    targets[0].donated = 1;
    targets[1].bytes = gran;
    targets[1].borrowed = {0};

    cuda::transfer_vmm(heaps, targets, pool);
    SEPPIA_TEST_EQ(donor.mapped_bytes(), gran);
    SEPPIA_TEST_EQ(receiver.mapped_bytes(), gran);
    SEPPIA_TEST_EQ(pool.size(), std::size_t{2});
    for (const cuda::VmmChunk& chunk : pool) {
        SEPPIA_TEST_CHECK(static_cast<bool>(chunk));
        SEPPIA_TEST_EQ(chunk.bytes, gran);
    }

    donor.release();
    receiver.release();
    pool.clear();
    cuda::memory_ledger().verify();
}

void test_pinned_host_reset_unregister_failure_preserves_ram_accounting() {
    if (!has_cuda_device()) return;
    if (seppia::env::flag("SEPPIA_UNDER_SANITIZER").value_or(false)) return;
    using namespace mem;
    auto& ledger = cuda::memory_ledger();
    constexpr Resource k_ram{ResourceKind::ram};
    constexpr Resource k_commit{ResourceKind::commit};
    constexpr Resource k_pin{ResourceKind::pin};
    const std::size_t page = os::page_size_bytes();

    auto buf = cuda::try_pin(page, 0);
    SEPPIA_TEST_CHECK(buf.has_value());
    SEPPIA_TEST_CHECK(buf->is_pinned());
    void* const raw_ptr = buf->data();
    SEPPIA_TEST_CHECK(raw_ptr != nullptr);

    const auto ram_before = ledger.probe(k_ram)->account;
    const auto commit_before = ledger.probe(k_commit)->account;
    const auto pin_before = ledger.probe(k_pin)->account;
    SEPPIA_TEST_CHECK(ram_before.owned_bytes >= page);
    SEPPIA_TEST_CHECK(commit_before.owned_bytes >= page);
    SEPPIA_TEST_CHECK(pin_before.owned_bytes >= page);

    SEPPIA_TEST_EQ(cudaHostUnregister(raw_ptr), cudaSuccess);

    buf->reset();
    (void)cudaGetLastError();

    SEPPIA_TEST_CHECK(buf->data() == nullptr);
    SEPPIA_TEST_CHECK(!buf->is_pinned());
    SEPPIA_TEST_CHECK(!ledger.snapshot().healthy);

    const auto ram_after = ledger.probe(k_ram)->account;
    const auto commit_after = ledger.probe(k_commit)->account;
    const auto pin_after = ledger.probe(k_pin)->account;
    SEPPIA_TEST_EQ(ram_after.owned_bytes, ram_before.owned_bytes);
    SEPPIA_TEST_EQ(ram_after.returned_bytes, ram_before.returned_bytes);
    SEPPIA_TEST_EQ(commit_after.owned_bytes, commit_before.owned_bytes);
    SEPPIA_TEST_EQ(commit_after.returned_bytes, commit_before.returned_bytes);
    SEPPIA_TEST_EQ(pin_after.owned_bytes, pin_before.owned_bytes);
    SEPPIA_TEST_EQ(pin_after.returned_bytes, pin_before.returned_bytes);

    SEPPIA_TEST_CHECK(os::free_host(raw_ptr, page));
}

}  // namespace

int main() {
    return seppia::test::run("core_cuda_memory", [] {
        test_host_grants();
        test_try_pin_contract();
        test_headroom_overflow_no_exception_leak();
        test_try_map_and_try_pin_concurrent_cap_tsan();
        test_host_refresh();
        test_heap_reserve_policy();
        test_vmm_supported_probe();
        test_heap_fallback_slab_alloc();
        test_heap_fallback_contiguous_reserve();
        test_heap_vmm_lifecycle();
        test_pinned_host_rollback_and_upfront_floor();
        test_vmm_grow_rollback_and_transfer_batched_sync();
        test_transfer_vmm_happy_path_erases_tombstones();
        test_pinned_host_reset_unregister_failure_preserves_ram_accounting();
    });
}
