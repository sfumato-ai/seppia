#include "models/common/kv_mirror.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia::model;

struct FakeSlabDriver {
    struct Entry {
        std::unique_ptr<std::byte[]> storage;
        std::uint64_t dev_addr = 0;
        std::size_t bytes = 0;
    };

    std::mutex mu;
    std::vector<Entry> live_slabs;
    std::vector<std::uint64_t> published_d_chunks;
    std::atomic<int> alloc_calls{0};
    std::atomic<int> pin_grants_live{0};
    std::atomic<std::size_t> pin_bytes_live{0};
    std::atomic<std::uint64_t> next_dev_addr{0x100000000ULL};

    int fail_alloc_on_call = -1;
    int null_dev_ptr_on_call = -1;
    int fail_pin_on_call = -1;
    bool fail_publish = false;
    std::atomic<int> pin_calls{0};

    int ensure_pages(KvMirror& mirror, int target_pages) {
        const KvSlabGrowPlan plan = mirror.admit_grow(target_pages);
        if (plan.new_slabs == 0) return 0;

        std::vector<Entry> staged;
        std::vector<KvSlab> descs;
        std::vector<std::uint64_t> addrs;
        staged.reserve(static_cast<std::size_t>(plan.new_slabs));
        descs.reserve(static_cast<std::size_t>(plan.new_slabs));
        addrs.reserve(static_cast<std::size_t>(plan.new_slabs));

        int staged_pins = 0;
        std::size_t staged_pin_bytes = 0;
        try {
            for (int i = 0; i < plan.new_slabs; ++i) {
                const int p_call = pin_calls.fetch_add(1, std::memory_order_relaxed) + 1;
                if (fail_pin_on_call > 0 && p_call == fail_pin_on_call) {
                    throw std::runtime_error("simulated host pin ledger exhaustion");
                }
                pin_grants_live.fetch_add(1, std::memory_order_relaxed);
                pin_bytes_live.fetch_add(plan.slab_bytes, std::memory_order_relaxed);
                ++staged_pins;
                staged_pin_bytes += plan.slab_bytes;

                const int a_call = alloc_calls.fetch_add(1, std::memory_order_relaxed) + 1;
                if (fail_alloc_on_call > 0 && a_call == fail_alloc_on_call) {
                    throw std::runtime_error("simulated slab allocation failure");
                }
                auto buf = std::make_unique<std::byte[]>(plan.slab_bytes);
                std::memset(buf.get(), 0, plan.slab_bytes);
                const std::uint64_t dev =
                    (null_dev_ptr_on_call > 0 && a_call == null_dev_ptr_on_call)
                        ? std::uint64_t{0}
                        : next_dev_addr.fetch_add(std::uint64_t{0x10000000ULL},
                                                  std::memory_order_relaxed);
                if (dev == 0) {
                    throw std::runtime_error("simulated null WDDM device pointer");
                }
                descs.push_back(KvSlab{buf.get(), dev, plan.slab_bytes});
                addrs.push_back(dev);
                staged.push_back(Entry{std::move(buf), dev, plan.slab_bytes});
            }
            if (fail_publish) {
                throw std::runtime_error("simulated d_chunks publish failure");
            }
            {
                std::lock_guard lock(mu);
                const std::size_t need = static_cast<std::size_t>(plan.start_slab) + addrs.size();
                if (published_d_chunks.size() < need) published_d_chunks.resize(need, 0);
                for (std::size_t i = 0; i < addrs.size(); ++i) {
                    published_d_chunks[static_cast<std::size_t>(plan.start_slab) + i] = addrs[i];
                }
                for (Entry& e : staged) live_slabs.push_back(std::move(e));
            }
            mirror.commit_grow(descs);
            return plan.new_slabs;
        } catch (...) {
            pin_grants_live.fetch_sub(staged_pins, std::memory_order_relaxed);
            pin_bytes_live.fetch_sub(staged_pin_bytes, std::memory_order_relaxed);
            mirror.rollback_grow();
            throw;
        }
    }

    void reset(KvMirror& mirror) noexcept {
        mirror.reset();
        std::lock_guard lock(mu);
        for (const Entry& e : live_slabs) {
            pin_grants_live.fetch_sub(1, std::memory_order_relaxed);
            pin_bytes_live.fetch_sub(e.bytes, std::memory_order_relaxed);
        }
        live_slabs.clear();
        published_d_chunks.clear();
    }

    int live_slab_count() {
        std::lock_guard lock(mu);
        return static_cast<int>(live_slabs.size());
    }

    std::vector<std::uint64_t> published_snapshot() {
        std::lock_guard lock(mu);
        return published_d_chunks;
    }
};

void test_asymmetric_layer_offsets_and_slab_math() {
    const std::array<KvResidentPlaneSpec, 4> planes{{
        {16384, 16384, 0},
        {8192, 8192, 256},
        {8192, 4096, 512},
        {4096, 6144, 192},
    }};
    const KvMirrorLayout layout =
        plan_kv_mirror_layout(2000, planes, k_kv_resident_slab_pages, 256);
    SEPPIA_TEST_EQ(layout.slab_pages, 512);
    SEPPIA_TEST_EQ(layout.max_pages, 2000);
    SEPPIA_TEST_EQ(layout.max_slabs, 4);
    SEPPIA_TEST_EQ(static_cast<int>(layout.layers.size()), 4);
    SEPPIA_TEST_EQ(layout.slab_bytes % 256u, std::size_t{0});

    struct Interval {
        std::size_t lo;
        std::size_t hi;
    };
    std::vector<Interval> spans;
    for (int l = 0; l < 4; ++l) {
        const KvResidentLayerLayout& lay = layout.layers[static_cast<std::size_t>(l)];
        SEPPIA_TEST_EQ(lay.k_slab_offset_bytes % 256u, std::size_t{0});
        SEPPIA_TEST_EQ(lay.v_slab_offset_bytes % 256u, std::size_t{0});
        spans.push_back({lay.k_slab_offset_bytes,
                         lay.k_slab_offset_bytes + std::size_t{512} * lay.k_page_stride_bytes});
        spans.push_back({lay.v_slab_offset_bytes,
                         lay.v_slab_offset_bytes + std::size_t{512} * lay.v_page_stride_bytes});
        if (lay.aux_page_stride_bytes > 0) {
            SEPPIA_TEST_EQ(lay.aux_slab_offset_bytes % 256u, std::size_t{0});
            spans.push_back(
                {lay.aux_slab_offset_bytes,
                 lay.aux_slab_offset_bytes + std::size_t{512} * lay.aux_page_stride_bytes});
        } else {
            SEPPIA_TEST_EQ(lay.aux_slab_offset_bytes, std::size_t{0});
        }
    }
    std::sort(spans.begin(), spans.end(),
              [](const Interval& a, const Interval& b) { return a.lo < b.lo; });
    for (std::size_t i = 0; i < spans.size(); ++i) {
        SEPPIA_TEST_CHECK(spans[i].hi <= layout.slab_bytes);
        if (i + 1 < spans.size()) {
            SEPPIA_TEST_CHECK(spans[i].hi <= spans[i + 1].lo);
        }
    }

    FakeSlabDriver drv;
    KvMirror mirror(2000, planes, k_kv_resident_slab_pages, 256);
    SEPPIA_TEST_EQ(drv.ensure_pages(mirror, 1025), 3);
    SEPPIA_TEST_EQ(mirror.slab_count(), 3);
    SEPPIA_TEST_EQ(mirror.mapped_pages(), 1536);

    SEPPIA_TEST_CHECK(mirror.host_aux_ptr(0, 0) == nullptr);
    SEPPIA_TEST_CHECK(mirror.host_aux_ptr(1, 511) != nullptr);
    SEPPIA_TEST_CHECK(mirror.host_aux_ptr(3, 1024) != nullptr);

    const std::ptrdiff_t k_diff = mirror.host_k_ptr(2, 1) - mirror.host_k_ptr(2, 0);
    const std::ptrdiff_t v_diff = mirror.host_v_ptr(2, 1) - mirror.host_v_ptr(2, 0);
    const std::ptrdiff_t a_diff = mirror.host_aux_ptr(3, 513) - mirror.host_aux_ptr(3, 512);
    SEPPIA_TEST_EQ(k_diff, static_cast<std::ptrdiff_t>(8192));
    SEPPIA_TEST_EQ(v_diff, static_cast<std::ptrdiff_t>(4096));
    SEPPIA_TEST_EQ(a_diff, static_cast<std::ptrdiff_t>(192));

    SEPPIA_TEST_EQ(mirror.slab_index(511), 0);
    SEPPIA_TEST_EQ(mirror.page_in_slab(511), 511);
    SEPPIA_TEST_EQ(mirror.slab_index(512), 1);
    SEPPIA_TEST_EQ(mirror.page_in_slab(512), 0);
    SEPPIA_TEST_EQ(mirror.slab_index(1024), 2);
    SEPPIA_TEST_EQ(mirror.page_in_slab(1024), 0);

    drv.reset(mirror);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 0);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), std::size_t{0});
}

void test_chunk3_failure_atomic_rollback() {
    const std::array<KvResidentPlaneSpec, 2> planes{{{1024, 1024, 64}, {1024, 512, 0}}};
    FakeSlabDriver drv;
    drv.fail_alloc_on_call = 3;

    KvMirror mirror(2560, planes, 512);
    SEPPIA_TEST_EQ(drv.ensure_pages(mirror, 512), 1);
    SEPPIA_TEST_EQ(mirror.slab_count(), 1);
    const auto d_chunks_before = drv.published_snapshot();
    SEPPIA_TEST_EQ(d_chunks_before.size(), std::size_t{1});

    SEPPIA_TEST_THROWS(drv.ensure_pages(mirror, 2048), std::runtime_error);
    SEPPIA_TEST_EQ(mirror.slab_count(), 1);
    SEPPIA_TEST_EQ(mirror.mapped_pages(), 512);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 1);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 1);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), mirror.slab_bytes());
    SEPPIA_TEST_CHECK(drv.published_snapshot() == d_chunks_before);
    SEPPIA_TEST_CHECK(mirror.device_addrs_snapshot() == d_chunks_before);

    drv.fail_alloc_on_call = -1;
    SEPPIA_TEST_EQ(drv.ensure_pages(mirror, 1536), 2);
    SEPPIA_TEST_EQ(mirror.slab_count(), 3);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 3);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 3);

    drv.reset(mirror);
    SEPPIA_TEST_EQ(mirror.slab_count(), 0);
    SEPPIA_TEST_EQ(mirror.mapped_pages(), 0);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 0);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), std::size_t{0});
}

void test_wddm_null_device_ptr_and_publish_rollback() {
    const std::array<KvResidentPlaneSpec, 2> planes{{{2048, 2048, 128}, {2048, 2048, 128}}};
    FakeSlabDriver drv;
    drv.null_dev_ptr_on_call = 3;

    KvMirror mirror(2048, planes, 512);
    SEPPIA_TEST_EQ(drv.ensure_pages(mirror, 100), 1);
    const auto d_chunks_before = drv.published_snapshot();
    std::byte* const p0 = mirror.host_k_ptr(0, 17);
    *p0 = std::byte{0x5A};

    SEPPIA_TEST_THROWS(drv.ensure_pages(mirror, 1536), std::runtime_error);
    SEPPIA_TEST_EQ(mirror.slab_count(), 1);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 1);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 1);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), mirror.slab_bytes());
    SEPPIA_TEST_CHECK(drv.published_snapshot() == d_chunks_before);
    SEPPIA_TEST_EQ(*mirror.host_k_ptr(0, 17), std::byte{0x5A});

    drv.null_dev_ptr_on_call = -1;
    drv.fail_publish = true;
    SEPPIA_TEST_THROWS(drv.ensure_pages(mirror, 1536), std::runtime_error);
    SEPPIA_TEST_EQ(mirror.slab_count(), 1);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 1);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 1);
    SEPPIA_TEST_CHECK(drv.published_snapshot() == d_chunks_before);

    drv.fail_publish = false;
    drv.fail_pin_on_call = drv.pin_calls.load() + 2;
    SEPPIA_TEST_THROWS(drv.ensure_pages(mirror, 1536), std::runtime_error);
    SEPPIA_TEST_EQ(mirror.slab_count(), 1);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 1);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 1);
    SEPPIA_TEST_CHECK(drv.published_snapshot() == d_chunks_before);

    drv.reset(mirror);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 0);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), std::size_t{0});
}

void test_concurrent_8thread_slab_growth() {
    constexpr int k_threads = 8;
    const std::array<KvResidentPlaneSpec, 3> planes{
        {{512, 512, 32}, {512, 256, 0}, {1024, 1024, 64}}};
    FakeSlabDriver drv;
    KvMirror mirror(2048, planes, 512);

    std::barrier start_barrier(k_threads);
    std::array<std::exception_ptr, k_threads> errs{};
    std::atomic<int> total_added{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                start_barrier.arrive_and_wait();
                const int target = 256 * (t + 1);
                const int added = drv.ensure_pages(mirror, target);
                total_added.fetch_add(added, std::memory_order_relaxed);
                const int hpid = target - 1;
                std::byte* const k_ptr = mirror.host_k_ptr(0, hpid);
                std::byte* const v_ptr = mirror.host_v_ptr(2, hpid);
                SEPPIA_TEST_CHECK(k_ptr != nullptr && v_ptr != nullptr);
                k_ptr[0] = static_cast<std::byte>(t + 1);
                v_ptr[0] = static_cast<std::byte>(0x80 + t);
            } catch (...) {
                errs[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers) w.join();
    for (std::exception_ptr& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }

    SEPPIA_TEST_EQ(total_added.load(), 4);
    SEPPIA_TEST_EQ(mirror.slab_count(), 4);
    SEPPIA_TEST_EQ(mirror.mapped_pages(), 2048);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 4);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 4);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), std::size_t{4} * mirror.slab_bytes());
    SEPPIA_TEST_EQ(mirror.device_addrs_snapshot().size(), std::size_t{4});

    for (int t = 0; t < k_threads; ++t) {
        const int hpid = 256 * (t + 1) - 1;
        SEPPIA_TEST_EQ(mirror.host_k_ptr(0, hpid)[0], static_cast<std::byte>(t + 1));
        SEPPIA_TEST_EQ(mirror.host_v_ptr(2, hpid)[0], static_cast<std::byte>(0x80 + t));
    }

    drv.reset(mirror);
    SEPPIA_TEST_EQ(mirror.slab_count(), 0);
    SEPPIA_TEST_EQ(mirror.mapped_pages(), 0);
    SEPPIA_TEST_EQ(mirror.total_pinned_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(drv.live_slab_count(), 0);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(drv.pin_bytes_live.load(), std::size_t{0});

    SEPPIA_TEST_EQ(drv.ensure_pages(mirror, 600), 2);
    SEPPIA_TEST_EQ(mirror.slab_count(), 2);
    drv.reset(mirror);
    SEPPIA_TEST_EQ(drv.live_slab_count(), 0);
    SEPPIA_TEST_EQ(drv.pin_grants_live.load(), 0);
}

void test_moved_from_safety_and_commit_throw_wakes_waiter() {
    const std::array<KvResidentPlaneSpec, 2> planes{{{1024, 1024, 64}, {1024, 512, 0}}};
    KvMirror source(1024, planes, 512);
    KvMirror moved(std::move(source));

    SEPPIA_TEST_EQ(source.slab_count(), 0);
    SEPPIA_TEST_EQ(source.mapped_pages(), 0);
    SEPPIA_TEST_EQ(source.total_pinned_bytes(), std::size_t{0});
    SEPPIA_TEST_CHECK(source.device_addrs_snapshot().empty());
    SEPPIA_TEST_THROWS((void)source.admit_grow(1), std::runtime_error);
    const std::array<KvSlab, 1> dummy_slab{KvSlab{nullptr, 0, 0}};
    SEPPIA_TEST_THROWS(source.commit_grow(dummy_slab), std::runtime_error);
    SEPPIA_TEST_THROWS((void)source.host_k_ptr(0, 0), std::runtime_error);

    const KvSlabGrowPlan plan = moved.admit_grow(512);
    SEPPIA_TEST_EQ(plan.new_slabs, 1);

    std::atomic<bool> waiter_done{false};
    std::atomic<int> waiter_new_slabs{-1};
    std::thread waiter([&] {
        const KvSlabGrowPlan waiter_plan = moved.admit_grow(512);
        waiter_new_slabs.store(waiter_plan.new_slabs, std::memory_order_release);
        moved.rollback_grow();
        waiter_done.store(true, std::memory_order_release);
    });

    const std::array<KvSlab, 1> bad_slab{KvSlab{nullptr, 0, 0}};
    SEPPIA_TEST_THROWS(moved.commit_grow(bad_slab), std::runtime_error);
    waiter.join();
    SEPPIA_TEST_CHECK(waiter_done.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(waiter_new_slabs.load(std::memory_order_acquire), 1);
}

}  // namespace

int main() {
    return seppia::test::run("models_kv_resident_mirror", [] {
        test_asymmetric_layer_offsets_and_slab_math();
        test_chunk3_failure_atomic_rollback();
        test_wddm_null_device_ptr_and_publish_rollback();
        test_concurrent_8thread_slab_growth();
        test_moved_from_safety_and_commit_throw_wakes_waiter();
    });
}
