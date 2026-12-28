#include "core/dma_wave.h"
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
using namespace seppia::dma;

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

    int query_can_use_host_ptr(int) noexcept {
        attr_query_count.fetch_add(1, std::memory_order_relaxed);
        return can_use_host_ptr_val.load(std::memory_order_acquire);
    }

    DmaPtrAttrs query_ptr(const void* ptr) noexcept {
        ptr_query_count.fetch_add(1, std::memory_order_relaxed);
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(regions_mu);
        for (const MockRegion& reg : regions) {
            if (addr >= reg.host_base && addr < reg.host_base + reg.bytes) {
                const std::uintptr_t offset = addr - reg.host_base;
                return DmaPtrAttrs{reg.kind, reinterpret_cast<void*>(reg.dev_base + offset)};
            }
        }
        return DmaPtrAttrs{DmaPtrKind::unregistered, nullptr};
    }
};

void test_base_interior_pageable_and_mixed_batch() {
    MockCudaEnv env;
    DmaDeviceAliasCache cache;
    auto can_use = [&](int dev) noexcept { return env.query_can_use_host_ptr(dev); };
    auto query = [&](const void* p) noexcept { return env.query_ptr(p); };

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

    const bool needs_alias = cache.needs_device_alias(env.current_device.load(), can_use);
    SEPPIA_TEST_CHECK(needs_alias);
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);
    SEPPIA_TEST_CHECK(cache.needs_device_alias(env.current_device.load(), can_use));
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);

    bool is_pageable = true;
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(host_buf.data()), needs_alias,
                                       query(host_buf.data()), &is_pageable),
                   static_cast<void*>(dev_alias_buf.data()));
    SEPPIA_TEST_CHECK(!is_pageable);

    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(host_buf.data() + 4096), needs_alias,
                                       query(host_buf.data() + 4096), &is_pageable),
                   static_cast<void*>(dev_alias_buf.data() + 4096));
    SEPPIA_TEST_CHECK(!is_pageable);

    const DmaCopy pageable_op{device_buf.data(), pageable_buf.data(), 512};
    const DmaResolvedWave pageable_wave =
        plan_dma_wave(std::span<const DmaCopy>(&pageable_op, 1), 0, needs_alias, query);
    SEPPIA_TEST_EQ(pageable_wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(pageable_wave.dsts[0], static_cast<void*>(device_buf.data()));
    SEPPIA_TEST_EQ(pageable_wave.srcs[0], static_cast<const void*>(pageable_buf.data()));
    SEPPIA_TEST_CHECK(pageable_wave.saw_pageable_src);
    SEPPIA_TEST_CHECK(!pageable_wave.saw_pageable_dst);

    const DmaCopy pageable_dst_op{pageable_buf.data(), device_buf.data(), 512};
    const DmaResolvedWave pageable_dst_wave =
        plan_dma_wave(std::span<const DmaCopy>(&pageable_dst_op, 1), 0, needs_alias, query);
    SEPPIA_TEST_CHECK(!pageable_dst_wave.saw_pageable_src);
    SEPPIA_TEST_CHECK(pageable_dst_wave.saw_pageable_dst);

    std::vector<DmaCopy> mixed(64);
    for (std::size_t i = 0; i < 64; ++i) {
        const std::size_t off = i * 128;
        if ((i & 1u) == 0u) {
            mixed[i] = DmaCopy{device_buf.data() + off, host_buf.data() + off, 128};
        } else {
            mixed[i] = DmaCopy{host_buf.data() + off, device_buf.data() + off, 128};
        }
    }
    const DmaResolvedWave mixed_wave = plan_dma_wave(mixed, 0, needs_alias, query);
    SEPPIA_TEST_EQ(mixed_wave.count, std::size_t{64});
    SEPPIA_TEST_EQ(mixed_wave.next_offset, std::size_t{64});
    SEPPIA_TEST_CHECK(!mixed_wave.saw_pageable_src);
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
    auto query = [&](const void* p) noexcept { return env.query_ptr(p); };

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
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true,
                                       query(shared_va.data() + 2048)),
                   static_cast<void*>(dev_alias_a.data() + 2048));

    {
        std::lock_guard<std::mutex> lock(env.regions_mu);
        env.regions.clear();
    }
    bool pageable_after_unpin = false;
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true,
                                       query(shared_va.data() + 2048), &pageable_after_unpin),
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
    SEPPIA_TEST_EQ(resolve_dma_operand(static_cast<void*>(shared_va.data() + 2048), true,
                                       query(shared_va.data() + 2048), &pageable_after_realloc),
                   static_cast<void*>(dev_alias_b.data() + 2048));
    SEPPIA_TEST_CHECK(!pageable_after_realloc);
}

void test_direct_host_ptr_skips_pointer_queries() {
    MockCudaEnv env;
    env.can_use_host_ptr_val.store(1, std::memory_order_release);
    DmaDeviceAliasCache cache;
    auto can_use = [&](int dev) noexcept { return env.query_can_use_host_ptr(dev); };
    auto query = [&](const void* p) noexcept { return env.query_ptr(p); };

    std::vector<std::byte> host_buf(256);
    std::vector<std::byte> dev_buf(256);
    const bool needs_alias = cache.needs_device_alias(env.current_device.load(), can_use);
    SEPPIA_TEST_CHECK(!needs_alias);
    SEPPIA_TEST_EQ(env.attr_query_count.load(), 1);

    const DmaCopy op{dev_buf.data(), host_buf.data(), 256};
    const DmaResolvedWave wave =
        plan_dma_wave(std::span<const DmaCopy>(&op, 1), 0, needs_alias, query);
    SEPPIA_TEST_EQ(wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(wave.dsts[0], static_cast<void*>(dev_buf.data()));
    SEPPIA_TEST_EQ(wave.srcs[0], static_cast<const void*>(host_buf.data()));
    SEPPIA_TEST_EQ(env.ptr_query_count.load(), 0);
}

void test_overlapping_src_splits_wave() {
    MockCudaEnv env;
    auto query = [&](const void* p) noexcept { return env.query_ptr(p); };

    std::vector<std::byte> src_buf(4096);
    std::vector<std::byte> dst_buf(16384);
    const std::vector<DmaCopy> broadcast{
        {dst_buf.data() + 0, src_buf.data(), 1024},
        {dst_buf.data() + 1024, src_buf.data(), 1024},
        {dst_buf.data() + 2048, src_buf.data() + 512, 1024},
        {dst_buf.data() + 3072, src_buf.data() + 2048, 1024},
    };

    const DmaResolvedWave w0 = plan_dma_wave(broadcast, 0, false, query);
    SEPPIA_TEST_EQ(w0.count, std::size_t{1});
    SEPPIA_TEST_EQ(w0.next_offset, std::size_t{1});

    const DmaResolvedWave w1 = plan_dma_wave(broadcast, w0.next_offset, false, query);
    SEPPIA_TEST_EQ(w1.count, std::size_t{1});
    SEPPIA_TEST_EQ(w1.next_offset, std::size_t{2});

    const DmaResolvedWave w2 = plan_dma_wave(broadcast, w1.next_offset, false, query);
    SEPPIA_TEST_EQ(w2.count, std::size_t{2});
    SEPPIA_TEST_EQ(w2.next_offset, std::size_t{4});

    const auto* top_ptr = reinterpret_cast<const void*>(std::numeric_limits<std::uintptr_t>::max());
    SEPPIA_TEST_CHECK(ranges_overlap(top_ptr, 1, top_ptr, 1));
    SEPPIA_TEST_CHECK(!ranges_overlap(top_ptr, 1, nullptr, 1));

    std::vector<std::byte> buf_a(4096);
    std::vector<std::byte> buf_b(4096);
    std::vector<std::byte> buf_c(4096);
    const std::array<DmaCopy, 2> raw_ops{
        DmaCopy{buf_b.data(), buf_a.data(), 1024},
        DmaCopy{buf_c.data(), buf_b.data() + 512, 512},
    };
    const DmaResolvedWave raw_wave = plan_dma_wave(raw_ops, 0, false, query);
    SEPPIA_TEST_EQ(raw_wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(raw_wave.next_offset, std::size_t{1});

    const std::array<DmaCopy, 2> war_ops{
        DmaCopy{buf_b.data(), buf_a.data(), 1024},
        DmaCopy{buf_a.data() + 512, buf_c.data(), 512},
    };
    const DmaResolvedWave war_wave = plan_dma_wave(war_ops, 0, false, query);
    SEPPIA_TEST_EQ(war_wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(war_wave.next_offset, std::size_t{1});

    const std::array<DmaCopy, 2> waw_ops{
        DmaCopy{buf_b.data(), buf_a.data(), 1024},
        DmaCopy{buf_b.data() + 512, buf_c.data(), 512},
    };
    const DmaResolvedWave waw_wave = plan_dma_wave(waw_ops, 0, false, query);
    SEPPIA_TEST_EQ(waw_wave.count, std::size_t{1});
    SEPPIA_TEST_EQ(waw_wave.next_offset, std::size_t{1});
}

void test_concurrent_device_attr_cache_single_query() {
    constexpr int k_threads = 8;
    MockCudaEnv env;
    env.can_use_host_ptr_val.store(0, std::memory_order_release);
    DmaDeviceAliasCache cache;
    auto can_use = [&](int dev) noexcept { return env.query_can_use_host_ptr(dev); };

    std::barrier sync(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&] {
            try {
                sync.arrive_and_wait();
                for (int i = 0; i < 128; ++i) {
                    if (!cache.needs_device_alias(0, can_use)) {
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
        test_overlapping_src_splits_wave();
        test_concurrent_device_attr_cache_single_query();
    });
}
