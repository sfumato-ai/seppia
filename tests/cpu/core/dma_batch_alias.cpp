#include "core/dma_batch_host.h"
#include "core/perf.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::cuda;

struct MockRegion {
    std::uintptr_t host_base = 0;
    std::size_t bytes = 0;
    std::uintptr_t dev_base = 0;
    DmaPtrKind kind = DmaPtrKind::host_registered;
};

struct MockCudaEnv {
    std::atomic<int> current_device{0};
    std::atomic<int> can_use_host_ptr_val{0};
    std::atomic<int> attr_query_count{0};
    std::atomic<int> ptr_query_count{0};
    std::mutex regions_mu;
    std::vector<MockRegion> regions;

    static int get_device(void* user) noexcept {
        return static_cast<MockCudaEnv*>(user)->current_device.load(std::memory_order_acquire);
    }

    static int can_use_host_ptr(int, void* user) noexcept {
        auto* self = static_cast<MockCudaEnv*>(user);
        self->attr_query_count.fetch_add(1, std::memory_order_relaxed);
        return self->can_use_host_ptr_val.load(std::memory_order_acquire);
    }

    static DmaPtrAttrs query_ptr(const void* ptr, void* user) noexcept {
        auto* self = static_cast<MockCudaEnv*>(user);
        self->ptr_query_count.fetch_add(1, std::memory_order_relaxed);
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(self->regions_mu);
        for (const MockRegion& reg : self->regions) {
            if (addr >= reg.host_base && addr < reg.host_base + reg.bytes) {
                const std::uintptr_t offset = addr - reg.host_base;
                return DmaPtrAttrs{reg.kind, reinterpret_cast<void*>(reg.dev_base + offset)};
            }
        }
        return DmaPtrAttrs{DmaPtrKind::unregistered, nullptr};
    }

    DmaAliasOps ops() noexcept {
        return DmaAliasOps{&get_device, &can_use_host_ptr, &query_ptr, this};
    }
};

void test_base_interior_pageable_and_mixed_batch() {
    MockCudaEnv env;
    DmaDeviceAliasCache cache;
    const DmaAliasOps ops = env.ops();

    std::vector<std::byte> host_buf(16384);
    std::vector<std::byte> dev_alias_buf(16384);
    std::vector<std::byte> device_buf(16384);
    std::vector<std::byte> pageable_buf(4096);

    {
        std::lock_guard<std::mutex> lock(env.regions_mu);
        env.regions.push_back(MockRegion{
            reinterpret_cast<std::uintptr_t>(host_buf.data()),
            host_buf.size(),
            reinterpret_cast<std::uintptr_t>(dev_alias_buf.data()),
            DmaPtrKind::host_registered,
        });
        env.regions.push_back(MockRegion{
            reinterpret_cast<std::uintptr_t>(device_buf.data()),
            device_buf.size(),
            reinterpret_cast<std::uintptr_t>(device_buf.data()),
            DmaPtrKind::device,
        });
    }

    const bool needs_alias = cache.needs_device_alias(ops);
    SEPPIA_TEST_CHECK(needs_alias);
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);
    SEPPIA_TEST_CHECK(cache.needs_device_alias(ops));
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);

    bool is_pageable = true;
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(host_buf.data()), needs_alias, ops,
                                       &is_pageable),
                   static_cast<void*>(dev_alias_buf.data()));
    SEPPIA_TEST_CHECK(!is_pageable);

    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(host_buf.data() + 4096), needs_alias, ops,
                                       &is_pageable),
                   static_cast<void*>(dev_alias_buf.data() + 4096));
    SEPPIA_TEST_CHECK(!is_pageable);

    perf::state().reset();
    const DmaCopy pageable_op{device_buf.data(), pageable_buf.data(), 512};
    const DmaResolvedWave pageable_wave =
        build_dma_wave(std::span<const DmaCopy>(&pageable_op, 1), 0, needs_alias, ops);
    SEPPIA_TEST_EQ(pageable_wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(pageable_wave.dsts[0], static_cast<void*>(device_buf.data()));
    SEPPIA_TEST_EQ(pageable_wave.srcs[0], static_cast<const void*>(pageable_buf.data()));
    SEPPIA_TEST_CHECK(pageable_wave.saw_pageable_src);
    SEPPIA_TEST_CHECK(!pageable_wave.saw_pageable_dst);
    SEPPIA_TEST_EQ(test::perf_note_count("pageable_h2d"), std::size_t{1});

    const DmaCopy pageable_dst_op{pageable_buf.data(), device_buf.data(), 512};
    const DmaResolvedWave pageable_dst_wave =
        build_dma_wave(std::span<const DmaCopy>(&pageable_dst_op, 1), 0, needs_alias, ops);
    SEPPIA_TEST_CHECK(!pageable_dst_wave.saw_pageable_src);
    SEPPIA_TEST_CHECK(pageable_dst_wave.saw_pageable_dst);

    perf::state().reset();
    std::vector<DmaCopy> mixed(64);
    for (std::size_t i = 0; i < 64; ++i) {
        const std::size_t off = i * 128;
        if ((i & 1u) == 0u) {
            mixed[i] = DmaCopy{device_buf.data() + off, host_buf.data() + off, 128};
        } else {
            mixed[i] = DmaCopy{host_buf.data() + off, device_buf.data() + off, 128};
        }
    }
    const DmaResolvedWave mixed_wave = build_dma_wave(mixed, 0, needs_alias, ops);
    SEPPIA_TEST_EQ(mixed_wave.count, std::size_t{64});
    SEPPIA_TEST_EQ(mixed_wave.next_offset, std::size_t{64});
    SEPPIA_TEST_CHECK(!mixed_wave.saw_pageable_src);
    SEPPIA_TEST_EQ(test::perf_note_count("pageable_h2d"), std::size_t{0});
    for (std::size_t i = 0; i < 64; ++i) {
        const std::size_t off = i * 128;
        if ((i & 1u) == 0u) {
            SEPPIA_TEST_EQ(mixed_wave.dsts[i], static_cast<void*>(device_buf.data() + off));
            SEPPIA_TEST_EQ(mixed_wave.srcs[i],
                           static_cast<const void*>(dev_alias_buf.data() + off));
        } else {
            SEPPIA_TEST_EQ(mixed_wave.dsts[i], static_cast<void*>(dev_alias_buf.data() + off));
            SEPPIA_TEST_EQ(mixed_wave.srcs[i], static_cast<const void*>(device_buf.data() + off));
        }
        SEPPIA_TEST_EQ(mixed_wave.sizes[i], std::size_t{128});
    }
}

void test_aba_pointer_reuse_no_stale_alias() {
    MockCudaEnv env;
    const DmaAliasOps ops = env.ops();

    std::vector<std::byte> shared_va(8192);
    std::vector<std::byte> dev_alias_a(8192);
    std::vector<std::byte> dev_alias_b(8192);

    {
        std::lock_guard<std::mutex> lock(env.regions_mu);
        env.regions.push_back(MockRegion{
            reinterpret_cast<std::uintptr_t>(shared_va.data()),
            shared_va.size(),
            reinterpret_cast<std::uintptr_t>(dev_alias_a.data()),
            DmaPtrKind::host_registered,
        });
    }
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true, ops),
                   static_cast<void*>(dev_alias_a.data() + 2048));

    {
        std::lock_guard<std::mutex> lock(env.regions_mu);
        env.regions.clear();
    }
    bool pageable_after_unpin = false;
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true, ops,
                                       &pageable_after_unpin),
                   static_cast<void*>(shared_va.data() + 2048));
    SEPPIA_TEST_CHECK(pageable_after_unpin);

    {
        std::lock_guard<std::mutex> lock(env.regions_mu);
        env.regions.push_back(MockRegion{
            reinterpret_cast<std::uintptr_t>(shared_va.data()),
            shared_va.size(),
            reinterpret_cast<std::uintptr_t>(dev_alias_b.data()),
            DmaPtrKind::host_registered,
        });
    }
    bool pageable_after_realloc = true;
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true, ops,
                                       &pageable_after_realloc),
                   static_cast<void*>(dev_alias_b.data() + 2048));
    SEPPIA_TEST_CHECK(!pageable_after_realloc);
}

void test_direct_host_ptr_skips_pointer_queries() {
    MockCudaEnv env;
    env.can_use_host_ptr_val.store(1, std::memory_order_release);
    DmaDeviceAliasCache cache;
    const DmaAliasOps ops = env.ops();

    std::vector<std::byte> host_buf(256);
    std::vector<std::byte> dev_buf(256);
    const bool needs_alias = cache.needs_device_alias(ops);
    SEPPIA_TEST_CHECK(!needs_alias);
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);

    const DmaCopy op{dev_buf.data(), host_buf.data(), 256};
    const DmaResolvedWave wave =
        build_dma_wave(std::span<const DmaCopy>(&op, 1), 0, needs_alias, ops);
    SEPPIA_TEST_EQ(wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(wave.dsts[0], static_cast<void*>(dev_buf.data()));
    SEPPIA_TEST_EQ(wave.srcs[0], static_cast<const void*>(host_buf.data()));
    SEPPIA_TEST_EQ(env.ptr_query_count.load(), 0);
}

void test_concurrent_device_attr_cache_single_query() {
    constexpr int k_threads = 8;
    MockCudaEnv env;
    env.can_use_host_ptr_val.store(0, std::memory_order_release);
    DmaDeviceAliasCache cache;
    const DmaAliasOps ops = env.ops();

    std::barrier sync(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&] {
            try {
                sync.arrive_and_wait();
                for (int i = 0; i < 128; ++i) {
                    if (!cache.needs_device_alias(ops)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(), 0);
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);
}

}  // namespace

int main() {
    return seppia::test::run("core_dma_batch_alias", [] {
        test_base_interior_pageable_and_mixed_batch();
        test_aba_pointer_reuse_no_stale_alias();
        test_direct_host_ptr_skips_pointer_queries();
        test_concurrent_device_attr_cache_single_query();
    });
}
