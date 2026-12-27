#include "models/common/kv_resident_host.h"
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

struct FakeSlabPool {
    struct Entry {
        std::unique_ptr<std::byte[]> storage;
        std::uint64_t dev_addr = 0;
        std::size_t bytes = 0;
    };

    std::mutex mu;
    std::vector<Entry> live_slabs;
    std::vector<std::uint64_t> published_d_chunks;
    std::atomic<int> alloc_calls{0};
    std::atomic<int> free_calls{0};
    std::atomic<int> pin_grants_live{0};
    std::atomic<std::size_t> pin_bytes_live{0};
    std::atomic<std::uint64_t> next_token{1};
    std::atomic<std::uint64_t> next_dev_addr{0x100000000ULL};

    int fail_alloc_on_call = -1;
    int null_dev_ptr_on_call = -1;
    int fail_pin_on_call = -1;
    bool fail_publish = false;
    std::atomic<int> pin_calls{0};

    KvResidentSlabOps make_ops() {
        KvResidentSlabOps ops{};
        ops.reserve_pin = [this](std::size_t bytes) -> KvResidentPinGrant {
            const int call = pin_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (fail_pin_on_call > 0 && call == fail_pin_on_call) {
                throw std::runtime_error("simulated host pin ledger exhaustion");
            }
            const std::uint64_t tok = next_token.fetch_add(1, std::memory_order_relaxed);
            pin_grants_live.fetch_add(1, std::memory_order_relaxed);
            pin_bytes_live.fetch_add(bytes, std::memory_order_relaxed);
            return KvResidentPinGrant{bytes, tok, true};
        };
        ops.release_pin = [this](KvResidentPinGrant grant) noexcept {
            if (!grant.active) return;
            pin_grants_live.fetch_sub(1, std::memory_order_relaxed);
            pin_bytes_live.fetch_sub(grant.bytes, std::memory_order_relaxed);
        };
        ops.alloc_slab = [this](std::size_t bytes) -> KvResidentSlab {
            const int call = alloc_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (fail_alloc_on_call > 0 && call == fail_alloc_on_call) {
                throw std::runtime_error("simulated slab allocation failure");
            }
            auto buf = std::make_unique<std::byte[]>(bytes);
            std::memset(buf.get(), 0, bytes);
            std::byte* raw = buf.get();
            const std::uint64_t dev =
                (null_dev_ptr_on_call > 0 && call == null_dev_ptr_on_call)
                    ? std::uint64_t{0}
                    : next_dev_addr.fetch_add(std::uint64_t{0x10000000ULL},
                                              std::memory_order_relaxed);
            {
                std::lock_guard lock(mu);
                live_slabs.push_back(Entry{std::move(buf), dev, bytes});
            }
            return KvResidentSlab{raw, dev, bytes, {}};
        };
        ops.free_slab = [this](KvResidentSlab& slab) noexcept {
            if (slab.host_ptr == nullptr) return;
            free_calls.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock(mu);
            const auto it = std::find_if(live_slabs.begin(), live_slabs.end(),
                                         [&](const Entry& e) {
                                             return e.storage.get() == slab.host_ptr;
                                         });
            if (it != live_slabs.end()) live_slabs.erase(it);
        };
        ops.publish_device_addrs = [this](int first_slab_idx,
                                          std::span<const std::uint64_t> addrs, seppia::Stream) {
            if (fail_publish) {
                throw std::runtime_error("simulated d_chunks publish failure");
            }
            std::lock_guard lock(mu);
            const std::size_t need = static_cast<std::size_t>(first_slab_idx) + addrs.size();
            if (published_d_chunks.size() < need) published_d_chunks.resize(need, 0);
            for (std::size_t i = 0; i < addrs.size(); ++i) {
                published_d_chunks[static_cast<std::size_t>(first_slab_idx) + i] = addrs[i];
            }
        };
        return ops;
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
    KvResidentMirrorConfig cfg{};
    cfg.slab_pages = k_kv_resident_slab_pages;
    cfg.max_pages = 2000;
    cfg.plane_align_bytes = 256;

    const KvResidentMirrorLayout layout = compute_kv_resident_layout(cfg, planes);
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

    FakeSlabPool pool;
    KvResidentMirrorCore core(cfg, planes, pool.make_ops());
    SEPPIA_TEST_EQ(core.ensure_pages(1025), 3);
    SEPPIA_TEST_EQ(core.slab_count(), 3);
    SEPPIA_TEST_EQ(core.mapped_pages(), 1536);

    SEPPIA_TEST_CHECK(core.host_aux_ptr(0, 0) == nullptr);
    SEPPIA_TEST_CHECK(core.host_aux_ptr(1, 511) != nullptr);
    SEPPIA_TEST_CHECK(core.host_aux_ptr(3, 1024) != nullptr);

    const std::ptrdiff_t k_diff = core.host_k_ptr(2, 1) - core.host_k_ptr(2, 0);
    const std::ptrdiff_t v_diff = core.host_v_ptr(2, 1) - core.host_v_ptr(2, 0);
    const std::ptrdiff_t a_diff = core.host_aux_ptr(3, 513) - core.host_aux_ptr(3, 512);
    SEPPIA_TEST_EQ(k_diff, static_cast<std::ptrdiff_t>(8192));
    SEPPIA_TEST_EQ(v_diff, static_cast<std::ptrdiff_t>(4096));
    SEPPIA_TEST_EQ(a_diff, static_cast<std::ptrdiff_t>(192));

    SEPPIA_TEST_EQ(core.slab_index(511), 0);
    SEPPIA_TEST_EQ(core.page_in_slab(511), 511);
    SEPPIA_TEST_EQ(core.slab_index(512), 1);
    SEPPIA_TEST_EQ(core.page_in_slab(512), 0);
    SEPPIA_TEST_EQ(core.slab_index(1024), 2);
    SEPPIA_TEST_EQ(core.page_in_slab(1024), 0);

    core.reset();
    SEPPIA_TEST_EQ(pool.live_slab_count(), 0);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), std::size_t{0});
}

void test_chunk3_failure_atomic_rollback() {
    const std::array<KvResidentPlaneSpec, 2> planes{{{1024, 1024, 64}, {1024, 512, 0}}};
    KvResidentMirrorConfig cfg{};
    cfg.slab_pages = 512;
    cfg.max_pages = 2560;

    FakeSlabPool pool;
    pool.fail_alloc_on_call = 3;

    KvResidentMirrorCore core(cfg, planes, pool.make_ops());
    SEPPIA_TEST_EQ(core.ensure_pages(512), 1);
    SEPPIA_TEST_EQ(core.slab_count(), 1);
    const auto d_chunks_before = pool.published_snapshot();
    SEPPIA_TEST_EQ(d_chunks_before.size(), std::size_t{1});

    SEPPIA_TEST_THROWS(core.ensure_pages(2048), std::runtime_error);
    SEPPIA_TEST_EQ(core.slab_count(), 1);
    SEPPIA_TEST_EQ(core.mapped_pages(), 512);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 1);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 1);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), core.slab_bytes());
    SEPPIA_TEST_CHECK(pool.published_snapshot() == d_chunks_before);
    SEPPIA_TEST_CHECK(core.device_addrs_snapshot() == d_chunks_before);

    pool.fail_alloc_on_call = -1;
    SEPPIA_TEST_EQ(core.ensure_pages(1536), 2);
    SEPPIA_TEST_EQ(core.slab_count(), 3);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 3);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 3);

    core.reset();
    SEPPIA_TEST_EQ(core.slab_count(), 0);
    SEPPIA_TEST_EQ(core.mapped_pages(), 0);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 0);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), std::size_t{0});
}

void test_wddm_null_device_ptr_and_publish_rollback() {
    const std::array<KvResidentPlaneSpec, 2> planes{{{2048, 2048, 128}, {2048, 2048, 128}}};
    KvResidentMirrorConfig cfg{};
    cfg.slab_pages = 512;
    cfg.max_pages = 2048;

    FakeSlabPool pool;
    pool.null_dev_ptr_on_call = 3;

    KvResidentMirrorCore core(cfg, planes, pool.make_ops());
    SEPPIA_TEST_EQ(core.ensure_pages(100), 1);
    const auto d_chunks_before = pool.published_snapshot();
    std::byte* const p0 = core.host_k_ptr(0, 17);
    *p0 = std::byte{0x5A};

    SEPPIA_TEST_THROWS(core.ensure_pages(1536), std::runtime_error);
    SEPPIA_TEST_EQ(core.slab_count(), 1);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 1);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 1);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), core.slab_bytes());
    SEPPIA_TEST_CHECK(pool.published_snapshot() == d_chunks_before);
    SEPPIA_TEST_EQ(*core.host_k_ptr(0, 17), std::byte{0x5A});

    pool.null_dev_ptr_on_call = -1;
    pool.fail_publish = true;
    SEPPIA_TEST_THROWS(core.ensure_pages(1536), std::runtime_error);
    SEPPIA_TEST_EQ(core.slab_count(), 1);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 1);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 1);
    SEPPIA_TEST_CHECK(pool.published_snapshot() == d_chunks_before);

    pool.fail_publish = false;
    pool.fail_pin_on_call = pool.pin_calls.load() + 2;
    SEPPIA_TEST_THROWS(core.ensure_pages(1536), std::runtime_error);
    SEPPIA_TEST_EQ(core.slab_count(), 1);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 1);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 1);
    SEPPIA_TEST_CHECK(pool.published_snapshot() == d_chunks_before);

    core.reset();
    SEPPIA_TEST_EQ(pool.live_slab_count(), 0);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), std::size_t{0});
}

void test_concurrent_8thread_slab_growth() {
    constexpr int k_threads = 8;
    const std::array<KvResidentPlaneSpec, 3> planes{
        {{512, 512, 32}, {512, 256, 0}, {1024, 1024, 64}}};
    KvResidentMirrorConfig cfg{};
    cfg.slab_pages = 512;
    cfg.max_pages = 2048;

    FakeSlabPool pool;
    KvResidentMirrorCore core(cfg, planes, pool.make_ops());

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
                const int added = core.ensure_pages(target);
                total_added.fetch_add(added, std::memory_order_relaxed);
                const int hpid = target - 1;
                std::byte* const k_ptr = core.host_k_ptr(0, hpid);
                std::byte* const v_ptr = core.host_v_ptr(2, hpid);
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
    SEPPIA_TEST_EQ(core.slab_count(), 4);
    SEPPIA_TEST_EQ(core.mapped_pages(), 2048);
    SEPPIA_TEST_EQ(pool.live_slab_count(), 4);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 4);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), std::size_t{4} * core.slab_bytes());
    SEPPIA_TEST_EQ(core.device_addrs_snapshot().size(), std::size_t{4});

    for (int t = 0; t < k_threads; ++t) {
        const int hpid = 256 * (t + 1) - 1;
        SEPPIA_TEST_EQ(core.host_k_ptr(0, hpid)[0], static_cast<std::byte>(t + 1));
        SEPPIA_TEST_EQ(core.host_v_ptr(2, hpid)[0], static_cast<std::byte>(0x80 + t));
    }

    core.reset();
    SEPPIA_TEST_EQ(core.slab_count(), 0);
    SEPPIA_TEST_EQ(core.mapped_pages(), 0);
    SEPPIA_TEST_EQ(core.total_pinned_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(pool.live_slab_count(), 0);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 0);
    SEPPIA_TEST_EQ(pool.pin_bytes_live.load(), std::size_t{0});

    SEPPIA_TEST_EQ(core.ensure_pages(600), 2);
    SEPPIA_TEST_EQ(core.slab_count(), 2);
    core.reset();
    SEPPIA_TEST_EQ(pool.live_slab_count(), 0);
    SEPPIA_TEST_EQ(pool.pin_grants_live.load(), 0);
}

}  // namespace

int main() {
    return seppia::test::run("models_kv_resident_mirror", [] {
        test_asymmetric_layer_offsets_and_slab_math();
        test_chunk3_failure_atomic_rollback();
        test_wddm_null_device_ptr_and_publish_rollback();
        test_concurrent_8thread_slab_growth();
    });
}
