#include "cuda/buffer.h"
#include "core/perf.h"
#include "seppia/mem.h"
#include "tier/budget.h"
#include "tier/chunked_slab.h"
#include "tier/disk.h"
#include "tier/slab.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <latch>
#include <limits>
#include <mutex>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), {}};
}

void test_auto_host_budget_resolution() {
    using namespace seppia::tier::detail;

    constexpr std::size_t k_page_bytes = 4096;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const seppia::HostMemInfo linux_mem{
        .total_bytes = 64 * k_gib,
        .available_bytes = 40 * k_gib,
        .commit_available_bytes = 40 * k_gib,
        .reclaimable_ws_bytes = 0,
    };
    constexpr std::size_t k_pin_limit = 32 * k_gib;
    constexpr std::size_t k_embed_pinned = 4 * k_gib;
    constexpr std::size_t k_stale_planned = 30 * k_gib;

    const std::size_t resolved = plan_auto_host_budget(AutoHostBudgetInput{
        .mem = linux_mem,
        .currently_pinned_bytes = k_embed_pinned,
        .pin_limit_bytes = k_pin_limit,
        .pin_headroom_bytes = std::size_t{512} << 20,
        .page_bytes = k_page_bytes,
        .full_snapshot_bytes = 2 * k_gib,
        .planned_budget_bytes = k_stale_planned,
        .has_pin_limit_override = false,
        .is_windows = false,
    });
    SEPPIA_TEST_EQ(resolved, k_pin_limit - k_embed_pinned);
    SEPPIA_TEST_CHECK(seppia::cuda::detail::fits_pin_quota(resolved, k_embed_pinned, k_pin_limit,
                                                           k_page_bytes));

    const std::size_t zero_planned = plan_auto_host_budget(AutoHostBudgetInput{
        .mem = linux_mem,
        .currently_pinned_bytes = k_embed_pinned,
        .pin_limit_bytes = k_pin_limit,
        .pin_headroom_bytes = std::size_t{512} << 20,
        .page_bytes = k_page_bytes,
        .full_snapshot_bytes = 2 * k_gib,
        .planned_budget_bytes = std::size_t{0},
        .has_pin_limit_override = false,
        .is_windows = false,
    });
    SEPPIA_TEST_EQ(zero_planned, std::size_t{0});

    const std::size_t exhausted = plan_auto_host_budget(AutoHostBudgetInput{
        .mem = linux_mem,
        .currently_pinned_bytes = k_pin_limit,
        .pin_limit_bytes = k_pin_limit,
        .pin_headroom_bytes = std::size_t{512} << 20,
        .page_bytes = k_page_bytes,
        .full_snapshot_bytes = 2 * k_gib,
        .planned_budget_bytes = k_stale_planned,
        .has_pin_limit_override = false,
        .is_windows = false,
    });
    SEPPIA_TEST_EQ(exhausted, std::size_t{0});
}

std::vector<std::byte> make_pattern(std::size_t len, uint8_t seed) {
    std::vector<std::byte> buf(len);
    for (std::size_t i = 0; i < len; ++i) {
        buf[i] = static_cast<std::byte>((seed + i * 31u + (i >> 8)) & 0xFFu);
    }
    return buf;
}

seppia::tier::AllocChunkFn make_cpu_chunk_allocator(std::atomic<int>* calls_out = nullptr,
                                                    int fail_at_call = -1) {
    return [calls_out, fail_at_call](std::size_t bytes,
                                     std::string* err_out) -> std::optional<seppia::tier::ChunkBuffer> {
        const int call_idx =
            calls_out ? calls_out->fetch_add(1, std::memory_order_acq_rel) : 0;
        if (fail_at_call >= 0 && call_idx >= fail_at_call) {
            if (err_out) *err_out = "injected chunk allocation failure";
            return std::nullopt;
        }
        auto vec = std::make_shared<std::vector<std::byte>>(bytes);
        return seppia::tier::ChunkBuffer{vec->data(), vec->size(), std::move(vec)};
    };
}

void test_chunked_slab_lazy_alloc_and_3chunk_rw() {
    using namespace seppia::tier;
    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr std::size_t k_chunk = 64 * k_kib;
    constexpr std::size_t k_budget = 256 * k_kib;

    SEPPIA_TEST_EQ(pick_host_chunk_bytes(0, 4096), std::size_t{0});
    SEPPIA_TEST_EQ(pick_host_chunk_bytes(std::size_t{32} << 20, 4096), std::size_t{32} << 20);
    SEPPIA_TEST_EQ(pick_host_chunk_bytes(std::size_t{128} << 20, 4096), std::size_t{64} << 20);
    SEPPIA_TEST_EQ(pick_host_chunk_bytes(std::size_t{64} << 30, 4096), std::size_t{64} << 20);

    std::atomic<int> alloc_calls{0};
    HostRam store(k_budget, k_chunk, make_cpu_chunk_allocator(&alloc_calls));
    SEPPIA_TEST_EQ(store.allocated_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(alloc_calls.load(std::memory_order_acquire), 0);

    const auto p1 = make_pattern(10 * k_kib, 0x11);
    const auto id1 = store.park_bytes(make_entry({1, 2, 3}), p1);
    SEPPIA_TEST_CHECK(id1.has_value());
    SEPPIA_TEST_EQ(store.allocated_bytes(), 1 * k_chunk);
    SEPPIA_TEST_EQ(alloc_calls.load(std::memory_order_acquire), 1);

    const auto p2 = make_pattern(90 * k_kib, 0x22);
    const auto id2 = store.park_bytes(make_entry({4, 5, 6}), p2);
    SEPPIA_TEST_CHECK(id2.has_value());
    SEPPIA_TEST_EQ(store.allocated_bytes(), 2 * k_chunk);

    const auto p3 = make_pattern(150 * k_kib, 0x33);
    int write_slices = 0;
    const auto id3 = store.park_chunked(
        make_entry({7, 8, 9}), p3.size(),
        [&](std::size_t off, std::size_t len, std::byte* dst, bool pinned, seppia::Stream) {
            SEPPIA_TEST_CHECK(pinned);
            ++write_slices;
            std::memcpy(dst, p3.data() + off, len);
            return true;
        },
        nullptr);
    SEPPIA_TEST_CHECK(id3.has_value());
    SEPPIA_TEST_CHECK(write_slices >= 3);
    SEPPIA_TEST_EQ(store.allocated_bytes(), 4 * k_chunk);

    std::vector<std::byte> out1(p1.size());
    std::vector<std::byte> out2(p2.size());
    std::vector<std::byte> out3(p3.size());
    SEPPIA_TEST_CHECK(store.restore_bytes(*id1, out1));
    SEPPIA_TEST_CHECK(store.restore_bytes(*id2, out2));
    SEPPIA_TEST_EQ(out1, p1);
    SEPPIA_TEST_EQ(out2, p2);

    int read_slices = 0;
    SEPPIA_TEST_CHECK(store.restore_chunked(
        *id3, p3.size(),
        [&](std::size_t off, std::size_t len, const std::byte* src, bool pinned, seppia::Stream) {
            SEPPIA_TEST_CHECK(pinned);
            ++read_slices;
            std::memcpy(out3.data() + off, src, len);
            return true;
        },
        nullptr));
    SEPPIA_TEST_CHECK(read_slices >= 3);
    SEPPIA_TEST_EQ(out3, p3);
}

void test_chunked_slab_mid_chunk_oom_pinned_shrink_and_disk_spill() {
    using namespace seppia::tier;
    constexpr std::size_t k_kib = std::size_t{1} << 10;

    {
        std::atomic<int> calls{0};
        seppia::perf::state().reset();
        HostRam store(1024 * k_kib, 256 * k_kib, make_cpu_chunk_allocator(&calls, 2));
        const auto a = make_pattern(100 * k_kib, 0xA1);
        const auto hole = make_pattern(100 * k_kib, 0xA2);
        const auto b = make_pattern(200 * k_kib, 0xA3);
        const auto id_a = store.park_bytes(make_entry({10, 11}), a);
        const auto id_hole = store.park_bytes(make_entry({12, 13}), hole);
        const auto id_b = store.park_bytes(make_entry({14, 15}), b);
        SEPPIA_TEST_CHECK(id_a && id_hole && id_b);
        store.remove(*id_hole);
        SEPPIA_TEST_EQ(store.allocated_bytes(), 512 * k_kib);

        const auto c = make_pattern(150 * k_kib, 0xA4);
        const auto id_c = store.park_bytes(make_entry({16, 17}), c);
        SEPPIA_TEST_CHECK(id_c.has_value());
        SEPPIA_TEST_CHECK(store.is_pin_clamped());
        SEPPIA_TEST_EQ(store.allocated_bytes(), 512 * k_kib);
        SEPPIA_TEST_EQ(seppia::test::perf_engine_note_count("tier_host_pin_clamped"), std::size_t{1});

        std::vector<std::byte> out_c(c.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_c, out_c));
        SEPPIA_TEST_EQ(out_c, c);

        const auto d = make_pattern(600 * k_kib, 0xA5);
        SEPPIA_TEST_CHECK(!store.park_bytes(make_entry({18, 19}), d).has_value());
        SEPPIA_TEST_EQ(seppia::test::perf_engine_note_count("tier_host_pin_clamped"), std::size_t{1});
    }

    {
        std::atomic<int> calls{0};
        HostRam store(1024 * k_kib, 256 * k_kib, make_cpu_chunk_allocator(&calls));
        const auto slot_a = make_pattern(300 * k_kib, 0xB1);
        const auto slot_b = make_pattern(200 * k_kib, 0xB2);
        const auto id_a = store.park_bytes(make_entry({1, 2}), slot_a);
        const auto id_b = store.park_bytes(make_entry({5, 6}), slot_b);
        SEPPIA_TEST_CHECK(id_a && id_b);
        SEPPIA_TEST_EQ(store.allocated_bytes(), 512 * k_kib);

        const auto superseding = make_pattern(600 * k_kib, 0xB3);
        const auto id_sup = store.park_bytes(make_entry({5, 6}), superseding);
        SEPPIA_TEST_CHECK(id_sup.has_value());
        SEPPIA_TEST_CHECK(store.meta(*id_a) != nullptr);
        SEPPIA_TEST_CHECK(store.allocated_bytes() >= 900 * k_kib);
        std::vector<std::byte> out_sup(superseding.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_sup, out_sup));
        SEPPIA_TEST_EQ(out_sup, superseding);
    }

    {
        seppia::test::TempDir tmp("seppia_chunked_slab_spill");
        auto disk = disk::open(tmp.path(), 4 * 1024 * k_kib, Fingerprint{});
        std::atomic<int> calls{0};
        seppia::perf::state().reset();
        HostRam store(512 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls, 2),
                               std::move(disk));
        const auto live = make_pattern(100 * k_kib, 0xC1);
        const auto id_live = store.park_bytes(make_entry({21, 22, 23}), live);
        SEPPIA_TEST_CHECK(id_live.has_value());
        SEPPIA_TEST_EQ(store.allocated_bytes(), 128 * k_kib);

        const auto big = make_pattern(180 * k_kib, 0xC2);
        const auto id_big = store.park_bytes(make_entry({31, 32, 33}), big);
        SEPPIA_TEST_CHECK(id_big.has_value());
        SEPPIA_TEST_CHECK(store.is_pin_clamped());
        SEPPIA_TEST_EQ(store.meta(*id_big)->resident, Location::disk);
        SEPPIA_TEST_CHECK(store.meta(*id_live) != nullptr);

        std::vector<std::byte> out_live(live.size());
        std::vector<std::byte> out_big(big.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_live, out_live));
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_big, out_big));
        SEPPIA_TEST_EQ(out_live, live);
        SEPPIA_TEST_EQ(out_big, big);

        SEPPIA_TEST_EQ(store.flush_to_disk(), std::size_t{1});
        auto hit = store.find_prefix(std::vector<int32_t>{21, 22, 23, 24}, 2);
        SEPPIA_TEST_CHECK(hit.has_value());
    }

    {
        seppia::test::TempDir tmp("seppia_chunked_zero_chunk");
        auto disk = disk::open(tmp.path(), 1024 * k_kib, Fingerprint{});
        std::atomic<int> calls{0};
        HostRam no_spill(256 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls, 0));
        const auto p = make_pattern(32 * k_kib, 0xD1);
        SEPPIA_TEST_CHECK(!no_spill.park_bytes(make_entry({1, 2}), p).has_value());

        std::atomic<int> calls2{0};
        HostRam with_spill(256 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls2, 0),
                                    std::move(disk));
        const auto spilled_id = with_spill.park_bytes(make_entry({1, 2}), p);
        SEPPIA_TEST_CHECK(spilled_id.has_value());
        SEPPIA_TEST_EQ(with_spill.meta(*spilled_id)->resident, Location::disk);
        std::vector<std::byte> out_p(p.size());
        SEPPIA_TEST_CHECK(with_spill.restore_bytes(*spilled_id, out_p));
        SEPPIA_TEST_EQ(out_p, p);
    }

    {
        Slab s(512 * k_kib, 256);
        const auto a = s.alloc(make_entry({1, 2}), 200 * k_kib);
        SEPPIA_TEST_CHECK(a.has_value());
        SEPPIA_TEST_CHECK(!s.shrink_budget(100 * k_kib));
        SEPPIA_TEST_EQ(s.budget_bytes(), 512 * k_kib);
        SEPPIA_TEST_CHECK(s.shrink_budget(256 * k_kib));
        SEPPIA_TEST_EQ(s.budget_bytes(), 256 * k_kib);

        std::atomic<int> calls{0};
        ChunkedSlab cs(256 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls, 2), 256);
        std::unique_lock lk(cs.mutex());
        Entry e1 = make_entry({1, 2});
        const auto a1 = cs.ensure_backing_and_alloc_locked(lk, e1, 90 * k_kib);
        SEPPIA_TEST_CHECK(a1.has_value());
        SlabPin pin(cs.slab(), a1->id);
        SEPPIA_TEST_CHECK(static_cast<bool>(pin));
        Entry e2 = make_entry({3, 4});
        const auto a2 = cs.ensure_backing_and_alloc_locked(lk, e2, 100 * k_kib);
        SEPPIA_TEST_CHECK(!a2.has_value());
        SEPPIA_TEST_EQ(cs.slab().budget_bytes(), 128 * k_kib);
        SEPPIA_TEST_CHECK(cs.slab().meta(a1->id) != nullptr);
    }

    {
        std::atomic<int> calls{0};
        HostRam store(256 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls));
        int chunk_n = 0;
        const auto cancelled = store.park_chunked(
            make_entry({41, 42}), 150 * k_kib,
            [&](std::size_t, std::size_t, std::byte*, bool, seppia::Stream) {
                return (++chunk_n) < 2;
            },
            nullptr);
        SEPPIA_TEST_CHECK(!cancelled.has_value());
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 0);

        int throw_n = 0;
        SEPPIA_TEST_THROWS(
            (void)store.park_chunked(
                make_entry({43, 44}), 150 * k_kib,
                [&](std::size_t, std::size_t, std::byte*, bool, seppia::Stream) -> bool {
                    if (++throw_n == 2) throw std::runtime_error("mid-chunk throw");
                    return true;
                },
                nullptr),
            std::runtime_error);
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 0);
    }

    {
        seppia::test::TempDir tmp("seppia_chunked_3chunk_flush");
        auto disk = disk::open(tmp.path(), 4 * 1024 * k_kib, Fingerprint{});
        std::atomic<int> calls{0};
        HostRam store(256 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls),
                               std::move(disk));
        const auto payload = make_pattern(160 * k_kib, 0xE7);
        const auto id1 = store.park_bytes(make_entry({71, 72, 73}), payload);
        SEPPIA_TEST_CHECK(id1.has_value());
        SEPPIA_TEST_EQ(store.flush_to_disk(), std::size_t{1});

        const auto payload2 = make_pattern(160 * k_kib, 0xE8);
        const auto id2 = store.park_bytes(make_entry({81, 82, 83}), payload2);
        SEPPIA_TEST_CHECK(id2.has_value());

        const auto disk_hit = store.find_prefix(std::vector<int32_t>{71, 72, 73, 74}, 2);
        SEPPIA_TEST_CHECK(disk_hit.has_value());
        SEPPIA_TEST_EQ(disk_hit->resident, Location::disk);
        std::vector<std::byte> out(payload.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(disk_hit->id, out));
        SEPPIA_TEST_EQ(out, payload);

        std::vector<std::byte> out_promo(payload.size());
        SEPPIA_TEST_CHECK(store.restore_chunked(
            disk_hit->id, payload.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, seppia::Stream) {
                std::memcpy(out_promo.data() + off, src, len);
                return true;
            },
            nullptr));
        SEPPIA_TEST_EQ(out_promo, payload);
    }
}

void test_choose_host_stage_bg_park_and_vram_bounce() {
    using namespace seppia::tier::detail;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();

    SEPPIA_TEST_EQ(pick_host_stage_bytes(0, 4 * k_gib), std::size_t{0});
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 0), std::size_t{0});
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 8 * k_mib), 4 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 2 * k_mib), 2 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 512 * k_mib), 16 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 3 * k_gib), 64 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 4 * k_gib), 128 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, 16 * k_gib), 256 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(1 * k_gib, k_max), 256 * k_mib);
    SEPPIA_TEST_EQ(pick_host_stage_bytes(32 * k_mib, 16 * k_gib), 32 * k_mib);

    SEPPIA_TEST_EQ(pick_bg_park_budget_bytes(0), 256 * k_mib);
    SEPPIA_TEST_EQ(pick_bg_park_budget_bytes(2 * k_gib), 256 * k_mib);
    SEPPIA_TEST_EQ(pick_bg_park_budget_bytes(8 * k_gib), 512 * k_mib);
    SEPPIA_TEST_EQ(pick_bg_park_budget_bytes(16 * k_gib), 1 * k_gib);
    SEPPIA_TEST_EQ(pick_bg_park_budget_bytes(128 * k_gib), 1 * k_gib);

    const std::size_t avail_before = 8 * k_gib;
    const std::size_t blob_bytes = 512 * k_mib;
    const std::size_t avail_after = avail_before - blob_bytes;
    SEPPIA_TEST_CHECK(pick_bg_park_budget_bytes(avail_after) < blob_bytes);
    SEPPIA_TEST_EQ(pick_bg_park_budget_after_alloc_bytes(avail_after, blob_bytes), 512 * k_mib);
    SEPPIA_TEST_CHECK(blob_bytes <=
                      pick_bg_park_budget_after_alloc_bytes(avail_after, blob_bytes));
    const std::size_t external_drop_avail = 4 * k_gib;
    SEPPIA_TEST_CHECK(blob_bytes >
                      pick_bg_park_budget_after_alloc_bytes(external_drop_avail, blob_bytes));

    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(0, 16 * k_gib), std::size_t{0});
    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(8 * k_mib, 16 * k_gib), 8 * k_mib);
    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(1 * k_gib, 512 * k_mib), 16 * k_mib);
    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(1 * k_gib, 2 * k_gib), 32 * k_mib);
    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(1 * k_gib, 16 * k_gib), 64 * k_mib);
    SEPPIA_TEST_EQ(seppia::mem::pick_vram_park_bounce_bytes(1 * k_gib, 96 * k_gib), 64 * k_mib);
}

void test_chunked_slab_8thread_tsan() {
    using namespace seppia::tier;
    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr int k_threads = 8;

    std::atomic<int> calls{0};
    HostRam store(512 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&calls, 5));
    std::barrier gate(k_threads);
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 40; ++iter) {
                const int32_t key = t * 100 + (iter % 4);
                const std::size_t len = (24 + ((t + iter) % 5) * 20) * k_kib;
                const auto blob = make_pattern(len, static_cast<uint8_t>((t * 17 + iter) & 0xFF));
                const auto id = store.park_bytes(make_entry({key, key + 1, key + 2}), blob);
                if (id.has_value()) {
                    std::vector<std::byte> restored(len);
                    if (store.restore_chunked(
                            *id, len,
                            [&](std::size_t off, std::size_t n, const std::byte* src, bool,
                                seppia::Stream) {
                                std::memcpy(restored.data() + off, src, n);
                                return true;
                            },
                            nullptr)) {
                        if (restored != blob) mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                    if ((iter % 7) == 0) store.remove(*id);
                }
                (void)store.find_prefix(std::vector<int32_t>{key, key + 1, key + 2, 999}, 2);
                if (t == 0 && (iter % 15) == 0) store.clear(TierMask::l2_ram);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(mismatches.load(std::memory_order_acquire), 0);
}

void test_slab_churn_longest_prefix_and_bounds() {
    using namespace seppia::tier;

    {
        Slab zero_slab(0, 256);
        Entry e = make_entry({1, 2, 3});
        SEPPIA_TEST_CHECK(!zero_slab.alloc(e, 1).has_value());
        SEPPIA_TEST_EQ(e.tokens.size(), std::size_t{3});
        SEPPIA_TEST_EQ(zero_slab.usage().slots_used, 0);
        SEPPIA_TEST_EQ(zero_slab.usage().used_bytes, std::size_t{0});
    }

    {
        Slab slab(2048, 256);
        SEPPIA_TEST_THROWS((void)Slab(1024, 300), std::invalid_argument);
        Entry overflow_entry = make_entry({9, 9});
        SEPPIA_TEST_CHECK(
            !slab.alloc(overflow_entry, std::numeric_limits<std::size_t>::max()).has_value());
        SEPPIA_TEST_EQ(overflow_entry.tokens.size(), std::size_t{2});

        const auto p3 = slab.alloc(make_entry({1, 2, 3}), 256);
        const auto p6 = slab.alloc(make_entry({1, 2, 3, 4, 5, 6}), 256);
        SEPPIA_TEST_CHECK(p3.has_value() && p6.has_value());
        SEPPIA_TEST_CHECK(slab.meta(p3->id) != nullptr);

        const auto branch_a = slab.alloc(make_entry({1, 2, 3, 4, 5, 6, 7, 8, 9}), 256);
        const auto branch_b = slab.alloc(make_entry({1, 2, 3, 99, 100}), 256);
        SEPPIA_TEST_CHECK(branch_a.has_value() && branch_b.has_value());

        const std::vector<int32_t> query_long{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const auto hit_long = slab.find_prefix(query_long, 3);
        SEPPIA_TEST_CHECK(hit_long.has_value());
        SEPPIA_TEST_EQ(hit_long->id, branch_a->id);
        SEPPIA_TEST_EQ(hit_long->matched_tokens, 9);

        const std::vector<int32_t> query_branch{1, 2, 3, 99, 100, 101};
        const auto hit_branch = slab.find_prefix(query_branch, 3);
        SEPPIA_TEST_CHECK(hit_branch.has_value());
        SEPPIA_TEST_EQ(hit_branch->id, branch_b->id);
        SEPPIA_TEST_EQ(hit_branch->matched_tokens, 5);

        Entry img_entry = make_entry({50, 51, 52, 53});
        img_entry.image_digests.push_back(ImageDigest{1, 2, {1ULL, 2ULL, 3ULL, 4ULL}});
        const auto img_alloc = slab.alloc(img_entry, 256);
        SEPPIA_TEST_CHECK(img_alloc.has_value());
        const std::vector<int32_t> img_query{50, 51, 52, 53, 54};
        SEPPIA_TEST_CHECK(!slab.find_prefix(img_query, 2).has_value());
        const ImageDigest wrong_img{1, 2, {9ULL, 8ULL, 7ULL, 6ULL}};
        SEPPIA_TEST_CHECK(
            !slab.find_prefix(img_query, 2, 0, std::span<const ImageDigest>(&wrong_img, 1))
                 .has_value());
        const ImageDigest right_img{1, 2, {1ULL, 2ULL, 3ULL, 4ULL}};
        const auto img_hit =
            slab.find_prefix(img_query, 2, 0, std::span<const ImageDigest>(&right_img, 1));
        SEPPIA_TEST_CHECK(img_hit.has_value() && img_hit->id == img_alloc->id);
    }

    {
        Slab churn(2048, 256);
        std::vector<uint64_t> live_ids;
        for (int step = 0; step < 64; ++step) {
            const std::size_t payload_bytes = 128u + static_cast<std::size_t>((step % 4) * 192u);
            Entry e = make_entry({1000 + step, 2000 + step, 3000 + step});
            std::vector<SlabEvicted> evicted;
            const auto alloc = churn.alloc(e, payload_bytes, &evicted);
            SEPPIA_TEST_CHECK(alloc.has_value());
            SEPPIA_TEST_CHECK(alloc->offset_bytes % 256u == 0u);
            SEPPIA_TEST_CHECK(alloc->offset_bytes + alloc->aligned_bytes <= churn.budget_bytes());
            SEPPIA_TEST_CHECK(churn.usage().used_bytes <= churn.budget_bytes());

            live_ids.push_back(alloc->id);
            for (const SlabEvicted& ev : evicted) {
                live_ids.erase(std::remove(live_ids.begin(), live_ids.end(), ev.id),
                               live_ids.end());
            }

            if ((step % 5) == 0 && !live_ids.empty()) {
                churn.touch(live_ids.front());
                const auto mru = churn.list_mru();
                SEPPIA_TEST_CHECK(!mru.empty());
                SEPPIA_TEST_EQ(mru.front().id, live_ids.front());
            }

            const auto mru = churn.list_mru();
            std::vector<std::pair<std::size_t, std::size_t>> ranges;
            ranges.reserve(mru.size());
            std::size_t sum_bytes = 0;
            for (const SlabAllocation& a : mru) {
                ranges.emplace_back(a.offset_bytes, a.offset_bytes + a.aligned_bytes);
                sum_bytes += a.aligned_bytes;
            }
            SEPPIA_TEST_EQ(sum_bytes, churn.usage().used_bytes);
            std::sort(ranges.begin(), ranges.end());
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                SEPPIA_TEST_CHECK(ranges[i - 1].second <= ranges[i].first);
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("tier_host", [] {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    SEPPIA_TEST_CHECK(a.has_value());
    SEPPIA_TEST_CHECK(a->offset_bytes == 0);
    SEPPIA_TEST_CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    SEPPIA_TEST_CHECK(b.has_value());
    SEPPIA_TEST_CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    SEPPIA_TEST_CHECK(c.has_value());
    SEPPIA_TEST_CHECK(c->offset_bytes == 512);
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 3);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    SEPPIA_TEST_CHECK(freed_b.has_value());
    SEPPIA_TEST_CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    SEPPIA_TEST_CHECK(d.has_value());
    SEPPIA_TEST_CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        const auto em = slab.find_prefix(exact_prompt, 2);
        SEPPIA_TEST_CHECK(em.has_value());
        SEPPIA_TEST_CHECK(em->id == a->id);
        SEPPIA_TEST_CHECK(em->matched_tokens == 3);

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        SEPPIA_TEST_CHECK(m->id == a->id);
        SEPPIA_TEST_CHECK(m->matched_tokens == 3);

        SEPPIA_TEST_CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_ext.has_value());
        SEPPIA_TEST_CHECK(slab.meta(a->id) != nullptr);

        evicted.clear();
        const auto a_exact = slab.alloc(make_entry({1, 2, 3}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_exact.has_value());
        SEPPIA_TEST_EQ(evicted.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(evicted[0].id == a->id);
        SEPPIA_TEST_CHECK(evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(a->id) == nullptr);
        SEPPIA_TEST_CHECK(slab.meta(a_ext->id) != nullptr);
        SEPPIA_TEST_CHECK(a_exact->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        SEPPIA_TEST_CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        SEPPIA_TEST_CHECK(big.has_value());
        SEPPIA_TEST_CHECK(!evicted.empty());
        SEPPIA_TEST_CHECK(evicted[0].id == d->id);
        SEPPIA_TEST_CHECK(!evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        Entry oversize{{9, 8, 7, 6}, {42, 43}};
        SEPPIA_TEST_CHECK(!slab.alloc(oversize, 2048).has_value());
        SEPPIA_TEST_EQ(oversize.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(oversize.tokens[0], 9);
        SEPPIA_TEST_EQ(oversize.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(oversize.drafter_context[0], 42);
        SEPPIA_TEST_CHECK(slab.usage().slots_used == before.slots_used);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes == before.used_bytes);

        seppia::test::TempDir spill_tmp("seppia_test_tier_spill");
        {
            Fingerprint fp{};
            fp.model_hash = 0x1234u;
            fp.policy_hash = 0x5678u;
            auto disk = disk::open(spill_tmp.path(), 64 * 1024, fp);
            std::vector<std::byte> payload(2048, std::byte{0x5A});
            const auto disk_id = disk->park_bytes(std::move(oversize), payload);
            SEPPIA_TEST_CHECK(disk_id.has_value());
            const auto meta = disk->meta(*disk_id);
            SEPPIA_TEST_CHECK(meta != nullptr);
            SEPPIA_TEST_EQ(meta->entry.tokens.size(), std::size_t{4});
            SEPPIA_TEST_EQ(meta->entry.tokens[3], 6);
            SEPPIA_TEST_EQ(meta->entry.drafter_context.size(), std::size_t{2});
            SEPPIA_TEST_EQ(meta->entry.drafter_context[1], 43);
            std::vector<std::byte> restored(payload.size());
            SEPPIA_TEST_CHECK(disk->restore_bytes(*disk_id, restored));
            SEPPIA_TEST_CHECK(restored == payload);
        }
    }

    {
        Slab prot_slab(1024, 256);
        const auto s1 = prot_slab.alloc(make_entry({1, 2}), 256);
        const auto s2 = prot_slab.alloc(make_entry({3, 4}), 256);
        const auto s3 = prot_slab.alloc(make_entry({5, 6}), 256);
        SEPPIA_TEST_CHECK(s1.has_value() && s2.has_value() && s3.has_value());

        std::vector<SlabEvicted> ev;
        const auto s4 = prot_slab.alloc(make_entry({7, 8}), 512, &ev, s1->id);
        SEPPIA_TEST_CHECK(s4.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);
        SEPPIA_TEST_CHECK(prot_slab.meta(s2->id) == nullptr);

        ev.clear();
        const auto sup = prot_slab.alloc(make_entry({1, 2, 3, 4}), 256, &ev, s1->id);
        SEPPIA_TEST_CHECK(sup.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);

        Slab frag_slab(1024, 256);
        const auto f1 = frag_slab.alloc(make_entry({10, 11}), 256);
        const auto f2 = frag_slab.alloc(make_entry({20, 21}), 256);
        const auto f3 = frag_slab.alloc(make_entry({30, 31}), 256);
        SEPPIA_TEST_CHECK(f1.has_value() && f2.has_value() && f3.has_value());
        ev.clear();
        const auto too_wide = frag_slab.alloc(make_entry({40, 41}), 768, &ev, f2->id);
        SEPPIA_TEST_CHECK(!too_wide.has_value());
        SEPPIA_TEST_CHECK(ev.empty());
        SEPPIA_TEST_CHECK(frag_slab.meta(f1->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f2->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f3->id) != nullptr);
    }

    const auto all_cleared = slab.clear();
    SEPPIA_TEST_CHECK(!all_cleared.empty());
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 0);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 0);

    {
        Slab tenant_slab(1024, 256);
        Entry t1 = make_entry({10, 20, 30, 40});
        t1.tenant_ns = 111;
        Entry t2 = make_entry({10, 20, 30, 40});
        t2.tenant_ns = 222;
        const auto a1 = tenant_slab.alloc(t1, 256);
        const auto a2 = tenant_slab.alloc(t2, 256);
        SEPPIA_TEST_CHECK(a1.has_value() && a2.has_value());
        const std::vector<int32_t> q{10, 20, 30, 40, 50};
        const auto m1 = tenant_slab.find_prefix(q, 2, 111);
        const auto m2 = tenant_slab.find_prefix(q, 2, 222);
        const auto m0 = tenant_slab.find_prefix(q, 2, 0);
        SEPPIA_TEST_CHECK(m1.has_value() && m1->id == a1->id);
        SEPPIA_TEST_CHECK(m2.has_value() && m2->id == a2->id);
        SEPPIA_TEST_CHECK(!m0.has_value());
    }

    test_auto_host_budget_resolution();
    test_chunked_slab_lazy_alloc_and_3chunk_rw();
    test_chunked_slab_mid_chunk_oom_pinned_shrink_and_disk_spill();
    test_choose_host_stage_bg_park_and_vram_bounce();
    test_chunked_slab_8thread_tsan();
    test_slab_churn_longest_prefix_and_bounds();

    {
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l1_vram"), seppia::tier::TierMask::l1_vram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l2_ram"), seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l3_disk"), seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("all"), seppia::tier::TierMask::all);
        SEPPIA_TEST_CHECK(!seppia::tier::parse_tier_mask("bogus").has_value());

        seppia::test::TempDir mask_tmp("seppia_tier_mask_test");
        auto disk =
            seppia::tier::disk::open(mask_tmp.path(), std::size_t{4} << 20, seppia::tier::Fingerprint{});
        const std::vector<std::byte> payload(4096, std::byte{0x42});
        const auto id = disk->park_bytes(make_entry({1, 2, 3, 4}), payload, 0);
        SEPPIA_TEST_CHECK(id.has_value());
        disk->clear(seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_CHECK(disk->stats().disk.has_value());
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 1);
        disk->clear(seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 0);
    }

    {
        std::mutex mu;
        Slab pin_slab(1024, 256);
        std::vector<uint64_t> ids;
        for (int i = 0; i < 4; ++i) {
            const auto slot = pin_slab.alloc(make_entry({100 + i, 200 + i}), 256);
            SEPPIA_TEST_CHECK(slot.has_value());
            ids.push_back(slot->id);
        }
        {
            SlabPin guard(pin_slab, ids[0]);
            SEPPIA_TEST_CHECK(static_cast<bool>(guard));
            SEPPIA_TEST_EQ(pin_slab.pin_count(ids[0]), uint32_t{1});
            SEPPIA_TEST_CHECK(!pin_slab.free(ids[0]));
            const auto cleared = pin_slab.clear();
            SEPPIA_TEST_EQ(pin_slab.usage().slots_used, 1);
            SEPPIA_TEST_CHECK(pin_slab.meta(ids[0]) != nullptr);
            SEPPIA_TEST_EQ(cleared.size(), std::size_t{3});
        }
        SEPPIA_TEST_EQ(pin_slab.pin_count(ids[0]), uint32_t{0});
        SEPPIA_TEST_CHECK(pin_slab.free(ids[0]));
        SEPPIA_TEST_EQ(pin_slab.usage().slots_used, 0);

        std::atomic<int> violations{0};
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                for (int i = 0; i < 120; ++i) {
                    if ((t & 1) == 0) {
                        uint64_t pinned_id = 0;
                        {
                            std::lock_guard lk(mu);
                            auto m = pin_slab.find_prefix(
                                std::vector<int32_t>{10 + (i % 4), 20 + (i % 4), 30}, 2);
                            if (m.has_value() && pin_slab.pin(m->id)) pinned_id = m->id;
                        }
                        if (pinned_id != 0) {
                            std::this_thread::yield();
                            std::lock_guard lk(mu);
                            if (pin_slab.meta(pinned_id) == nullptr) {
                                violations.fetch_add(1, std::memory_order_relaxed);
                            }
                            pin_slab.unpin(pinned_id);
                        }
                    } else {
                        std::lock_guard lk(mu);
                        const int k = i % 4;
                        std::vector<SlabEvicted> ev;
                        (void)pin_slab.alloc(make_entry({10 + k, 20 + k}), 256, &ev);
                        if ((i % 19) == 0) (void)pin_slab.clear();
                    }
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(violations.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(!pin_slab.has_pinned_slots());
    }

    {
        using namespace seppia::tier;
        class FaultSpillStore final : public Store {
          public:
            explicit FaultSpillStore(bool throw_on_park, std::vector<std::byte> seed_blob = {})
                : throw_on_park_(throw_on_park), blob_(std::move(seed_blob)) {
                if (!blob_.empty()) {
                    entry_meta_ = std::make_shared<const Meta>(
                        Meta{77, make_entry({50, 51, 52}), blob_.size(), Location::disk});
                }
            }

            Kind kind() const noexcept override { return Kind::disk; }
            std::optional<PrefixMatch> find_prefix(std::span<const int32_t>, int, uint64_t,
                                                   std::span<const ImageDigest>) const override {
                if (!entry_meta_) return std::nullopt;
                return PrefixMatch{entry_meta_->id,
                                   static_cast<int>(entry_meta_->entry.tokens.size()),
                                   Location::disk};
            }
            std::shared_ptr<const Meta> meta(uint64_t id) const override {
                return (entry_meta_ && entry_meta_->id == id) ? entry_meta_ : nullptr;
            }
            std::optional<uint64_t> park(Entry, std::span<const seppia::ConstDeviceSpan>,
                                         seppia::Stream, uint64_t) override {
                return std::nullopt;
            }
            bool restore(uint64_t, std::span<const seppia::DeviceSpan>, seppia::Stream) override {
                return false;
            }
            std::optional<uint64_t> park_bytes(Entry, std::span<const std::byte>,
                                               uint64_t) override {
                if (throw_on_park_) throw std::runtime_error("injected L3 spill failure");
                return std::nullopt;
            }
            std::optional<uint64_t> park_chunks(Entry, std::span<const std::span<const std::byte>>,
                                                uint64_t) override {
                if (throw_on_park_) throw std::runtime_error("injected L3 spill failure");
                return std::nullopt;
            }
            bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
                if (!entry_meta_ || entry_meta_->id != id || out_blob.size() != blob_.size()) {
                    return false;
                }
                std::memcpy(out_blob.data(), blob_.data(), blob_.size());
                entry_meta_.reset();
                return true;
            }
            bool restore_chunked(uint64_t id, std::size_t total_bytes,
                                 const ChunkReader& read_chunk, seppia::Stream stream,
                                 seppia::CancelToken, bool) override {
                if (!entry_meta_ || entry_meta_->id != id || total_bytes != blob_.size()) {
                    return false;
                }
                const bool ok = read_chunk(0, blob_.size(), blob_.data(), false, stream);
                entry_meta_.reset();
                return ok;
            }
            void remove(uint64_t) override { entry_meta_.reset(); }
            void clear(TierMask) override { entry_meta_.reset(); }
            Stats stats() const override { return {}; }

          private:
            bool throw_on_park_ = false;
            std::vector<std::byte> blob_;
            std::shared_ptr<const Meta> entry_meta_;
        };

        constexpr std::size_t k_kib = std::size_t{1} << 10;
        std::atomic<int> alloc_calls{0};
        HostRam store(64 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&alloc_calls),
                               std::make_unique<FaultSpillStore>(true));
        const auto pat_a = make_pattern(48 * k_kib, 0xA1);
        const auto pat_b = make_pattern(48 * k_kib, 0xB2);
        const auto id_a = store.park_bytes(make_entry({11, 12, 13}), pat_a);
        SEPPIA_TEST_CHECK(id_a.has_value());

        SEPPIA_TEST_THROWS((void)store.park_bytes(make_entry({21, 22, 23}), pat_b),
                           std::runtime_error);
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 1);
        SEPPIA_TEST_CHECK(store.meta(*id_a) != nullptr);
        SEPPIA_TEST_CHECK(!store.find_prefix(std::vector<int32_t>{21, 22, 23, 24}, 2).has_value());

        SEPPIA_TEST_THROWS(
            (void)store.park_chunked(
                make_entry({31, 32, 33}), pat_b.size(),
                [&](std::size_t off, std::size_t len, std::byte* dst, bool, seppia::Stream) {
                    std::memcpy(dst, pat_b.data() + off, len);
                    return true;
                },
                nullptr),
            std::runtime_error);
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 1);
        SEPPIA_TEST_CHECK(store.meta(*id_a) != nullptr);
        SEPPIA_TEST_CHECK(!store.find_prefix(std::vector<int32_t>{31, 32, 33, 34}, 2).has_value());

        const auto disk_blob = make_pattern(32 * k_kib, 0x5C);
        HostRam promo_store(64 * k_kib, 64 * k_kib, make_cpu_chunk_allocator(&alloc_calls),
                                     std::make_unique<FaultSpillStore>(false, disk_blob));
        const auto hit = promo_store.find_prefix(std::vector<int32_t>{50, 51, 52, 53}, 2);
        SEPPIA_TEST_CHECK(hit.has_value() && hit->resident == Location::disk);
        std::vector<std::byte> out(disk_blob.size());
        SEPPIA_TEST_CHECK(promo_store.restore_chunked(
            hit->id, disk_blob.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, seppia::Stream) {
                std::memcpy(out.data() + off, src, len);
                return true;
            },
            nullptr));
        SEPPIA_TEST_EQ(out, disk_blob);
        SEPPIA_TEST_EQ(promo_store.stats().host->slots_used, 1);

        HostRam direct_store(16 * k_kib, 16 * k_kib, make_cpu_chunk_allocator(&alloc_calls),
                                      std::make_unique<FaultSpillStore>(false, disk_blob));
        const auto hit2 = direct_store.find_prefix(std::vector<int32_t>{50, 51, 52, 53}, 2);
        SEPPIA_TEST_CHECK(hit2.has_value() && hit2->resident == Location::disk);
        std::vector<std::byte> out2(disk_blob.size());
        SEPPIA_TEST_CHECK(direct_store.restore_chunked(
            hit2->id, disk_blob.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, seppia::Stream) {
                std::memcpy(out2.data() + off, src, len);
                return true;
            },
            nullptr));
        SEPPIA_TEST_EQ(out2, disk_blob);
    }

    {
        seppia::test::TempDir spill_tmp("chunked_host_m2_spill_tsan");
        auto disk = seppia::tier::disk::open(spill_tmp.path(), std::size_t{4} << 20,
                                             seppia::tier::Fingerprint{});
        std::atomic<bool> fail_next_alloc{false};
        auto alloc_fn = [&](std::size_t bytes, std::string*) -> std::optional<ChunkBuffer> {
            if (fail_next_alloc.exchange(false, std::memory_order_acq_rel)) return std::nullopt;
            auto mem = std::make_shared<std::vector<std::byte>>(bytes, std::byte{0});
            std::byte* ptr = mem->data();
            return ChunkBuffer{
                .data = ptr,
                .bytes = bytes,
                .owner = std::move(mem),
            };
        };

        HostRam store(/*budget_bytes=*/4096, /*chunk_bytes=*/1024, alloc_fn,
                               std::move(disk), 256, std::chrono::milliseconds{0});
        const std::vector<std::byte> b1(1536, std::byte{0x11});
        const std::vector<std::byte> b2(1536, std::byte{0x22});
        const std::vector<std::byte> b3(1536, std::byte{0x33});
        const auto id1 = store.park_bytes(make_entry({1, 2, 3}), b1);
        const auto id2 = store.park_bytes(make_entry({4, 5, 6}), b2);
        SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());
        SEPPIA_TEST_CHECK(store.stats().host.has_value());
        SEPPIA_TEST_EQ(store.stats().host->allocated_bytes, store.allocated_bytes());
        SEPPIA_TEST_CHECK(store.stats().host->allocated_bytes <= store.stats().host->budget_bytes);

        const auto id3 = store.park_bytes(make_entry({7, 8, 9}), b3);
        SEPPIA_TEST_CHECK(id3.has_value());
        SEPPIA_TEST_CHECK(store.stats().disk.has_value());
        SEPPIA_TEST_CHECK(store.stats().disk->slots_used >= 1);

        const auto m1 = store.find_prefix(std::array<int32_t, 3>{1, 2, 3}, 1);
        SEPPIA_TEST_CHECK(m1.has_value());
        std::vector<std::byte> out1(b1.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(m1->id, out1));
        SEPPIA_TEST_CHECK(out1 == b1);

        fail_next_alloc.store(true, std::memory_order_release);
        store.clear(TierMask::l2_ram);
        SEPPIA_TEST_EQ(store.allocated_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(store.stats().host->allocated_bytes, std::size_t{0});
        SEPPIA_TEST_CHECK(store.park_bytes(make_entry({10, 11, 12}), b1).has_value() ||
                          store.is_pin_clamped());
        const auto after_cooldown = store.park_bytes(make_entry({13, 14, 15}), b1);
        SEPPIA_TEST_CHECK(after_cooldown.has_value());
        SEPPIA_TEST_CHECK(!store.is_pin_clamped());

        std::binary_semaphore restore_in_flight{0};
        std::binary_semaphore release_restore{0};
        std::atomic<bool> restore_ok{false};
        std::thread reader([&] {
            std::vector<std::byte> buf(b1.size());
            bool signaled = false;
            const bool ok = store.restore_chunked(
                *after_cooldown, b1.size(),
                [&](std::size_t off, std::size_t len, const std::byte* src, bool, seppia::Stream) {
                    std::memcpy(buf.data() + off, src, len);
                    if (!signaled) {
                        signaled = true;
                        restore_in_flight.release();
                        release_restore.acquire();
                    }
                    return true;
                },
                nullptr);
            restore_ok.store(ok && buf == b1, std::memory_order_release);
        });
        restore_in_flight.acquire();
        std::thread clearer([&] { store.clear(TierMask::l2_ram); });
        release_restore.release();
        reader.join();
        clearer.join();
        SEPPIA_TEST_CHECK(restore_ok.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(store.allocated_bytes(), std::size_t{0});
    }

    {
        auto unpinned_alloc = [](std::size_t bytes, std::string*) -> std::optional<ChunkBuffer> {
            auto mem = std::make_shared<std::vector<std::byte>>(bytes, std::byte{0});
            std::byte* ptr = mem->data();
            return ChunkBuffer{
                .data = ptr,
                .bytes = bytes,
                .owner = std::move(mem),
                .is_pinned = false,
            };
        };
        HostRam store(/*budget_bytes=*/4096, /*chunk_bytes=*/1024, unpinned_alloc,
                               nullptr, 256, std::chrono::milliseconds{0});
        const std::vector<std::byte> payload(1536, std::byte{0x5A});
        int write_calls = 0;
        const auto id = store.park_chunked(
            make_entry({21, 22, 23}), payload.size(),
            [&](std::size_t off, std::size_t len, std::byte* dst, bool is_pinned, seppia::Stream) {
                SEPPIA_TEST_EQ(is_pinned, false);
                ++write_calls;
                std::memcpy(dst, payload.data() + off, len);
                return true;
            },
            nullptr);
        SEPPIA_TEST_CHECK(id.has_value());
        SEPPIA_TEST_CHECK(write_calls >= 2);
        std::vector<std::byte> out(payload.size());
        int read_calls = 0;
        SEPPIA_TEST_CHECK(store.restore_chunked(
            *id, payload.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool is_pinned,
                seppia::Stream) {
                SEPPIA_TEST_EQ(is_pinned, false);
                ++read_calls;
                std::memcpy(out.data() + off, src, len);
                return true;
            },
            nullptr));
        SEPPIA_TEST_CHECK(read_calls >= 2);
        SEPPIA_TEST_EQ(out, payload);
    }

    {
        constexpr std::size_t k_kib = 1024;
        seppia::test::TempDir tmp("seppia_c3_l2_oversize_l3_spill");
        auto disk = disk::open(tmp.path(), 4 * 1024 * k_kib, Fingerprint{});
        std::atomic<int> calls{0};
        HostRam store(/*budget_bytes=*/512 * k_kib, /*chunk_bytes=*/128 * k_kib,
                               make_cpu_chunk_allocator(&calls), std::move(disk));
        const auto small = make_pattern(128 * k_kib, 0x31);
        const auto id_small = store.park_bytes(make_entry({101, 102}), small);
        SEPPIA_TEST_CHECK(id_small.has_value());
        SEPPIA_TEST_EQ(store.meta(*id_small)->resident, Location::host_ram);

        const auto oversize_bytes = make_pattern(768 * k_kib, 0x42);
        const auto id_over_b = store.park_bytes(make_entry({201, 202}), oversize_bytes);
        SEPPIA_TEST_CHECK(id_over_b.has_value());
        SEPPIA_TEST_EQ(store.meta(*id_over_b)->resident, Location::disk);
        SEPPIA_TEST_CHECK(store.meta(*id_small) != nullptr);
        SEPPIA_TEST_EQ(store.meta(*id_small)->resident, Location::host_ram);

        const auto oversize_chunked = make_pattern(768 * k_kib, 0x53);
        const auto id_over_c = store.park_chunked(
            make_entry({301, 302}), oversize_chunked.size(),
            [&](std::size_t off, std::size_t len, std::byte* dst, bool, seppia::Stream) {
                std::memcpy(dst, oversize_chunked.data() + off, len);
                return true;
            },
            nullptr);
        SEPPIA_TEST_CHECK(id_over_c.has_value());
        SEPPIA_TEST_EQ(store.meta(*id_over_c)->resident, Location::disk);
        SEPPIA_TEST_CHECK(store.meta(*id_small) != nullptr);

        std::vector<std::byte> out_b(oversize_bytes.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_over_b, out_b));
        SEPPIA_TEST_EQ(out_b, oversize_bytes);

        std::vector<std::byte> out_c(oversize_chunked.size());
        SEPPIA_TEST_CHECK(store.restore_chunked(
            *id_over_c, oversize_chunked.size(),
            [&](std::size_t off, std::size_t len, const std::byte* src, bool, seppia::Stream) {
                std::memcpy(out_c.data() + off, src, len);
                return true;
            },
            nullptr));
        SEPPIA_TEST_EQ(out_c, oversize_chunked);

        std::vector<std::byte> out_s(small.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(*id_small, out_s));
        SEPPIA_TEST_EQ(out_s, small);
    }

    {
        constexpr std::size_t k_kib = 1024;
        std::atomic<int> calls{0};
        HostRam store(/*budget_bytes=*/512 * k_kib, /*chunk_bytes=*/128 * k_kib,
                               make_cpu_chunk_allocator(&calls));
        const auto kept = make_pattern(128 * k_kib, 0x71);
        const auto id_kept = store.park_bytes(make_entry({401, 402}), kept);
        SEPPIA_TEST_CHECK(id_kept.has_value());

        bool threw = false;
        try {
            (void)store.park_chunked(
                make_entry({403, 404}), 256 * k_kib,
                [](std::size_t, std::size_t, std::byte*, bool, seppia::Stream) -> bool {
                    throw std::runtime_error("simulated staging write failure");
                },
                nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        SEPPIA_TEST_CHECK(!store.find_prefix(std::array<int32_t, 2>{403, 404}, 1).has_value());
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 1);
        SEPPIA_TEST_CHECK(store.meta(*id_kept) != nullptr);
    }

    });
}
