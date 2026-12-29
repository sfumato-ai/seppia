#include "l0_harness.h"

#include "cuda/arena.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/dma.h"
#include "cuda/graph.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/vmm.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/moe/cache.h"
#include "kernels/rope/rope.h"
#include "models/common/elastic.h"
#include "models/common/graph.h"
#include "models/common/spill_moe.h"
#include "models/common/step_graph.h"
#include "models/common/reclaim.h"
#include "models/inkling2/internal.h"
#include "seppia/kv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

constexpr std::size_t k_mib = std::size_t{1} << 20;

void test_remapped_recovery(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    namespace cache = kernels::moe::cache;
    using mem::Ledger;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const mem::Resource resource{mem::ResourceKind::device, device};
    auto& ledger = cuda::memory_ledger();
    constexpr int experts = 4;
    for (int target = 1; target <= experts; ++target) {
        cuda::Arena arena(cache::bytes(experts, experts, 0));
        auto table = cache::bind(arena.data(), experts, experts, 0, 1);
        models::MoeCache bank;
        bank.layers.push_back({0, 1, experts, 1});
        bank.tables.push_back(&table);
        bank.layer_live_slots.push_back(1);
        bank.layer_max_slots.push_back(experts);
        auto& plane = bank.planes.emplace_back();
        const auto unit = cuda::vmm_granularity_bytes();
        SEPPIA_TEST_CHECK(unit > 0);
        plane.layer_index = 0;
        plane.max_slots = experts;
        plane.stride_bytes = plane.chunk_bytes = unit;
        plane.heap.reserve(experts * unit);
        plane.heap.grow(unit, unit);
        bank.floor_slots = bank.live_slots = 1;
        bank.max_slots = experts;
        cache::seed(table, ctx.stream.get());
        ctx.sync();
        ledger.refresh(cuda::observe_memory);
        const auto acc = ledger.probe(resource)->account;
        const auto owned = acc.owned_bytes;
        const auto base_used = std::max(acc.owned_bytes, acc.observed_used_bytes);
        const auto after_owned = owned + unit * (target - 1);
        const auto after_cap = base_used + unit * (target - 1);
        std::optional<mem::Budget> budget;
        int attempts = 0;
        int rollbacks = 0;
        bank.fill(device, ctx.stream.get(), [&](bool direct, bool trim_inactive) {
            if (direct) {
                ++attempts;
                SEPPIA_TEST_CHECK(!trim_inactive);
                SEPPIA_TEST_EQ(table.live_slots, experts);
                budget.emplace(ledger, std::vector<mem::Ceiling>{{resource, 0, after_cap}});
                throw mem::Exhausted(resource, "injected direct capture pressure", 1);
            }
            SEPPIA_TEST_CHECK(trim_inactive);
            ++rollbacks;
        });
        SEPPIA_TEST_EQ(attempts, 1);
        SEPPIA_TEST_EQ(rollbacks, 1);
        SEPPIA_TEST_CHECK(table.active());
        SEPPIA_TEST_EQ(table.live_slots, target);
        SEPPIA_TEST_EQ(plane.heap.mapped_bytes(), unit * target);
        SEPPIA_TEST_EQ(ledger.probe(resource)->account.owned_bytes, after_owned);
        ledger.verify();
    }
}

void test_elastic_vmm_roundtrip_and_oom_rollback(const GpuContext& ctx, bool skip_oom_inject) {
    if (!cuda::vmm_supported()) return;

    constexpr int k_kv_layers = 4;
    constexpr int k_kv_planes = k_kv_layers * 2;
    constexpr int k_init_pages = 16;
    constexpr int k_grow_pages = 128;
    constexpr int k_max_pages = 256;
    constexpr std::size_t k_page_stride = 256 * std::size_t{1024};

    constexpr int k_moe_layers = 4;
    constexpr int k_moe_experts = 64;
    constexpr int k_moe_max_slots = 64;
    constexpr std::size_t k_moe_slot_stride = 256 * std::size_t{1024};

    std::array<cuda::Heap, k_kv_planes> kv_heaps;
    std::vector<models::KvVmmPlane> kv_planes;
    kv_planes.reserve(k_kv_planes);
    for (int i = 0; i < k_kv_planes; ++i) {
        kv_heaps[static_cast<std::size_t>(i)].reserve(static_cast<std::size_t>(k_max_pages) *
                                                      k_page_stride);
        const std::size_t gran =
            std::max<std::size_t>(kv_heaps[static_cast<std::size_t>(i)].granularity_bytes(),
                                  2 * k_mib);
        kv_heaps[static_cast<std::size_t>(i)].grow(
            static_cast<std::size_t>(k_init_pages) * k_page_stride, gran);
        kv_planes.push_back(models::KvVmmPlane{
            .heap = &kv_heaps[static_cast<std::size_t>(i)],
            .base = kv_heaps[static_cast<std::size_t>(i)].base(),
            .page_stride_bytes = k_page_stride,
        });
    }

    const std::size_t table_bytes = kernels::moe::cache::bytes(k_moe_experts, k_moe_max_slots, 0);
    std::vector<cuda::Arena> table_arenas;
    std::vector<kernels::moe::cache::Table> tables(k_moe_layers);
    models::MoeCache bank{};
    bank.max_slots = k_moe_max_slots;
    bank.live_slots = k_moe_max_slots;
    bank.floor_slots = 8;
    bank.planes.reserve(k_moe_layers * 2);
    bank.tables.reserve(k_moe_layers);
    table_arenas.reserve(k_moe_layers);

    for (int l = 0; l < k_moe_layers; ++l) {
        table_arenas.emplace_back(table_bytes);
        tables[static_cast<std::size_t>(l)] =
            kernels::moe::cache::bind(table_arenas.back().data(), k_moe_experts, k_moe_max_slots, 0);
        kernels::moe::cache::seed(tables[static_cast<std::size_t>(l)], ctx.stream.get());
        bank.tables.push_back(&tables[static_cast<std::size_t>(l)]);
        bank.layers.push_back({l, bank.floor_slots, k_moe_max_slots, 1});
        for (int p = 0; p < 2; ++p) {
            models::MoeCachePlane mp{};
            mp.layer_index = static_cast<std::size_t>(l);
            mp.stride_bytes = k_moe_slot_stride;
            mp.fetch_scratch_slots = 0;
            mp.max_slots = k_moe_max_slots;
            const std::size_t total_b = static_cast<std::size_t>(k_moe_max_slots) * k_moe_slot_stride;
            mp.heap.reserve(total_b);
            mp.chunk_bytes = std::max<std::size_t>(mp.heap.granularity_bytes(), 2 * k_mib);
            mp.heap.grow(total_b, mp.chunk_bytes);
            bank.planes.push_back(std::move(mp));
        }
    }
    ctx.sync();

    std::size_t free_baseline = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_baseline, &total_vram));

    cuda::VmmReservoir reservoir;

    // Write sentinel into initial mapped page 0 and verify it survives grow/shrink/OOM rollback
    const std::size_t sentinel_words = 1024;
    std::vector<uint32_t> sentinel_p0(sentinel_words);
    for (std::size_t i = 0; i < sentinel_words; ++i) {
        sentinel_p0[i] = 0xCAFE0000u + static_cast<uint32_t>(i);
    }
    CUDA_CHECK(cudaMemcpyAsync(kv_planes[0].base, sentinel_p0.data(),
                               sentinel_words * sizeof(uint32_t), cudaMemcpyHostToDevice,
                               ctx.stream.get()));
    ctx.sync();

    // Force MoE cache shrink during grow by setting a tight vram_floor right below current free
    const std::size_t tight_floor = free_baseline > (32 * k_mib) ? (free_baseline - 32 * k_mib) : 0;

    models::ElasticVmmContext gctx{
        .kv_planes = kv_planes,
        .reservoir = &reservoir,
        .moe_cache = &bank,
        .spill_moe = nullptr,
        .stream = ctx.stream.get(),
        .vram_floor_bytes = tight_floor,
        .init_mapped_pages = k_init_pages,
        .max_pages = k_max_pages,
        .current_mapped_pages = k_init_pages,
        .is_initial_map = false,
        .log_prefix = "l0_vmm",
    };

    const auto denied = models::elastic_vmm_grow(gctx, k_grow_pages);
    SEPPIA_TEST_CHECK(denied.oom_clamped);
    SEPPIA_TEST_EQ(denied.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, bank.max_slots);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

    auto& ledger = cuda::memory_ledger();
    const mem::Resource device{mem::ResourceKind::device, 0};
    ledger.refresh(cuda::observe_memory);
    const auto acc = ledger.probe(device).value().account;
    const auto owned = acc.owned_bytes;
    const auto base_used = std::max(acc.owned_bytes, acc.observed_used_bytes);
    constexpr auto growth = k_kv_planes * (k_grow_pages - k_init_pages) * k_page_stride;
    const auto lendable = 2 * k_moe_layers * (k_moe_max_slots - bank.floor_slots) * k_moe_slot_stride;
    const auto expected_owned = owned + growth - lendable;
    const auto cap = base_used + growth - lendable;
    gctx.vram_floor_bytes = free_baseline - growth;
    {
        mem::Budget below(ledger, {{device, 0, cap - 1}});
        const auto short_by_one = models::elastic_vmm_grow(gctx, k_grow_pages);
        SEPPIA_TEST_CHECK(short_by_one.oom_clamped);
        SEPPIA_TEST_EQ(short_by_one.mapped_pages, k_init_pages);
        SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned);
    }
    mem::Budget exact(ledger, {{device, 0, cap}});
    const models::ElasticVmmOutcome gres = models::elastic_vmm_grow(gctx, k_grow_pages);
    SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, expected_owned);
    for (const auto& table : tables) SEPPIA_TEST_EQ(table.live_slots, bank.floor_slots);
    SEPPIA_TEST_CHECK(!gres.oom_clamped);
    SEPPIA_TEST_EQ(gres.mapped_pages, k_grow_pages);
    SEPPIA_TEST_CHECK(bank.live_slots < bank.max_slots);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

    // Touch highest newly mapped page (page 127) and verify sentinel roundtrip
    std::vector<uint32_t> sentinel_hi(sentinel_words);
    for (std::size_t i = 0; i < sentinel_words; ++i) {
        sentinel_hi[i] = 0xBEEF0000u + static_cast<uint32_t>(i);
    }
    auto* hi_ptr = static_cast<std::byte*>(kv_planes[k_kv_planes - 1].base) +
                   static_cast<std::size_t>(k_grow_pages - 1) * k_page_stride;
    CUDA_CHECK(cudaMemcpyAsync(hi_ptr, sentinel_hi.data(), sentinel_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    std::vector<uint32_t> got_hi(sentinel_words, 0);
    CUDA_CHECK(cudaMemcpyAsync(got_hi.data(), hi_ptr, sentinel_words * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(got_hi == sentinel_hi);

    // Shrink back to k_init_pages: MUST restore exact 64/64 (100%) MoE slots & leak 0 MiB VRAM!
    gctx.current_mapped_pages = gres.mapped_pages;
    const models::ElasticVmmOutcome sres = models::elastic_vmm_shrink(gctx, k_init_pages);
    SEPPIA_TEST_EQ(sres.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);
    SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

    std::size_t free_after_shrink = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_shrink, &total_vram));
    const std::size_t leak_delta =
        free_baseline > free_after_shrink ? (free_baseline - free_after_shrink) : 0;
    SEPPIA_TEST_CHECK(leak_delta <= 4 * k_mib);

    // Re-grow after shrink (simulating L1 flush -> large prompt) and verify page 127 is accessible
    gctx.current_mapped_pages = k_init_pages;
    const models::ElasticVmmOutcome gres2 = models::elastic_vmm_grow(gctx, k_grow_pages);
    SEPPIA_TEST_EQ(gres2.mapped_pages, k_grow_pages);
    CUDA_CHECK(cudaMemcpyAsync(hi_ptr, sentinel_hi.data(), sentinel_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.sync();

    gctx.current_mapped_pages = gres2.mapped_pages;
    const models::ElasticVmmOutcome sres2 = models::elastic_vmm_shrink(gctx, k_init_pages);
    SEPPIA_TEST_EQ(sres2.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);

    if (!skip_oom_inject) {
        cuda::Heap oom_heap;
        const std::size_t huge_va = std::max<std::size_t>(total_vram * 2u, std::size_t{64} << 30);
        oom_heap.reserve(huge_va);
        const std::size_t oom_stride = std::size_t{1} << 30;
        const int oom_target_pages = static_cast<int>(huge_va / oom_stride);
        std::vector<models::KvVmmPlane> oom_planes = kv_planes;
        oom_planes.push_back(models::KvVmmPlane{
            .heap = &oom_heap,
            .base = oom_heap.base(),
            .page_stride_bytes = oom_stride,
        });

        perf::Metrics ep;
        {
            perf::RequestScope scope(&ep);
            scope.forward_notes_to_engine = true;
            models::ElasticVmmContext octx = gctx;
            octx.kv_planes = oom_planes;
            octx.max_pages = oom_target_pages;
            octx.current_mapped_pages = k_init_pages;
            const models::ElasticVmmOutcome ores =
                models::elastic_vmm_grow(octx, oom_target_pages);
            SEPPIA_TEST_CHECK(ores.oom_clamped);
            SEPPIA_TEST_EQ(ores.mapped_pages, k_init_pages);
            SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
            for (int i = 0; i < k_kv_planes; ++i) {
                SEPPIA_TEST_EQ(
                    kv_heaps[static_cast<std::size_t>(i)].mapped_bytes(),
                    math::align_up(static_cast<std::size_t>(k_init_pages) * k_page_stride,
                                   kv_heaps[static_cast<std::size_t>(i)].granularity_bytes()));
            }
            SEPPIA_TEST_EQ(oom_heap.mapped_bytes(), std::size_t{0});
        }
        const auto notes = ep.snapshot_fallbacks();
        bool saw_oom_note = false;
        for (const auto& [tag, count] : notes) {
            if (tag == "kv_grow_oom_clamped" && count > 0) saw_oom_note = true;
        }
        SEPPIA_TEST_CHECK(saw_oom_note);
        oom_heap.release();
    }

    // Verify page 0 sentinel survived all grows, shrinks, and OOM rollback intact
    std::vector<uint32_t> got_p0(sentinel_words, 0);
    CUDA_CHECK(cudaMemcpyAsync(got_p0.data(), kv_planes[0].base, sentinel_words * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(got_p0 == sentinel_p0);

    for (auto& h : kv_heaps) h.release();
    for (auto& mp : bank.planes) mp.heap.release();
}

void test_vmm_transfer_rollback(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const auto g = cuda::vmm_granularity_bytes();
    cuda::Heap donor, first, second;
    donor.reserve(3 * g);
    donor.grow(3 * g, g);
    first.reserve(g);
    second.reserve(g);
    const std::array<cuda::Heap*, 3> heaps{&donor, &first, &second};
    std::vector<cuda::VmmChunk> pool;
    auto* data = static_cast<std::byte*>(donor.base());
    for (std::size_t i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemsetAsync(data + i * g, static_cast<int>(i + 1), g, ctx.stream.get()));
    }
    ctx.sync();
    auto& ledger = cuda::memory_ledger();
    const mem::Resource device{mem::ResourceKind::device, 0};
    const auto owned = ledger.probe(device).value().account.owned_bytes;
    const auto verify = [&] {
        SEPPIA_TEST_EQ(donor.mapped_bytes(), 3 * g);
        SEPPIA_TEST_EQ(first.mapped_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(second.mapped_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(pool.empty());
        SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned);
        for (std::size_t i = 0; i < 3; ++i) {
            std::uint8_t value = 0;
            CUDA_CHECK(cudaMemcpy(&value, data + i * g, 1, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_EQ(value, i + 1);
        }
    };
    std::array<cuda::VmmTarget, 3> targets{{
        {.bytes = g, .donated = 2},
        {.bytes = g, .borrowed = {1}},
        {.bytes = g, .borrowed = {2}},
    }};
    SEPPIA_TEST_THROWS(cuda::transfer_vmm(heaps, targets, pool), std::out_of_range);
    verify();
    const auto xfer_acc = ledger.probe(device).value().account;
    const auto xfer_cap = std::max(xfer_acc.owned_bytes, xfer_acc.observed_used_bytes) + g;
    mem::Budget cap(ledger, {{device, 0, xfer_cap}});
    targets[1] = {.bytes = g, .cold = g};
    targets[2] = {.bytes = g, .cold = g};
    SEPPIA_TEST_THROWS(cuda::transfer_vmm(heaps, targets, pool), mem::Exhausted);
    verify();
}

void test_vmm_transfer_zero_cold_succeeds_below_floor(const GpuContext& ctx) {
    const std::size_t g = cuda::vmm_granularity_bytes(0);
    if (g == 0) return;
    cuda::Heap donor;
    cuda::Heap recipient;
    donor.reserve(3 * g);
    recipient.reserve(3 * g);
    donor.grow(3 * g, g);
    auto* donor_ptr = static_cast<std::byte*>(donor.base());
    for (std::size_t i = 0; i < 3; ++i) {
        CUDA_CHECK(
            cudaMemsetAsync(donor_ptr + i * g, static_cast<int>(0x40 + i), g, ctx.stream.get()));
    }
    ctx.sync();

    auto& ledger = cuda::memory_ledger();
    ledger.refresh(cuda::observe_memory);
    const mem::Resource device{mem::ResourceKind::device, 0};
    const auto inspected = ledger.probe(device).value().account;
    const std::size_t owned_before = inspected.owned_bytes;
    const std::size_t impossible_floor = inspected.free_bytes + g;
    mem::Budget below_floor(ledger, {{device, impossible_floor, {}}});

    std::array<cuda::Heap*, 2> heaps{&donor, &recipient};
    std::vector<cuda::VmmChunk> pool;
    std::array<cuda::VmmTarget, 2> swap_targets{{
        {.bytes = g, .donated = 2},
        {.bytes = 2 * g, .borrowed = {0, 1}},
    }};
    cuda::transfer_vmm(heaps, swap_targets, pool);
    SEPPIA_TEST_EQ(donor.mapped_bytes(), g);
    SEPPIA_TEST_EQ(recipient.mapped_bytes(), 2 * g);
    SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned_before);
    auto* recv_ptr = static_cast<std::byte*>(recipient.base());
    std::uint8_t b0 = 0;
    std::uint8_t b1 = 0;
    CUDA_CHECK(cudaMemcpy(&b0, recv_ptr, 1, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&b1, recv_ptr + g, 1, cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(b0, std::uint8_t{0x41});
    SEPPIA_TEST_EQ(b1, std::uint8_t{0x42});

    std::array<cuda::VmmTarget, 2> cold_targets{{
        {.bytes = g},
        {.bytes = 3 * g, .cold = g},
    }};
    SEPPIA_TEST_THROWS(cuda::transfer_vmm(heaps, cold_targets, pool), mem::Exhausted);
    SEPPIA_TEST_EQ(donor.mapped_bytes(), g);
    SEPPIA_TEST_EQ(recipient.mapped_bytes(), 2 * g);
    SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned_before);
}

void test_fallback_heap_grow_and_zero(const GpuContext& ctx) {
    constexpr std::size_t k_page_stride = std::size_t{256} << 10;
    constexpr int k_init_pages = 8;
    constexpr int k_max_pages = 16;
    cuda::Heap fb = cuda::Heap::make_fallback();
    fb.reserve(static_cast<std::size_t>(k_max_pages) * k_page_stride);
    SEPPIA_TEST_CHECK(fb.is_fallback());
    SEPPIA_TEST_EQ(fb.mapped_bytes(), std::size_t{0});

    const std::size_t init_bytes = static_cast<std::size_t>(k_init_pages) * k_page_stride;
    CUDA_CHECK(cudaMemsetAsync(fb.base(), 0xA5, static_cast<std::size_t>(k_max_pages) * k_page_stride,
                               ctx.stream.get()));
    ctx.sync();

    std::vector<models::KvVmmPlane> planes{{&fb, fb.base(), k_page_stride}};
    const models::ElasticVmmContext ectx{
        .kv_planes = planes,
        .reservoir = nullptr,
        .moe_cache = nullptr,
        .spill_moe = nullptr,
        .stream = ctx.stream.get(),
        .vram_floor_bytes = 0,
        .init_mapped_pages = k_init_pages,
        .max_pages = k_max_pages,
        .current_mapped_pages = 0,
        .is_initial_map = true,
        .log_prefix = "fallback_test",
    };
    const models::ElasticVmmOutcome res = models::elastic_vmm_grow(ectx, k_init_pages);
    ctx.sync();
    SEPPIA_TEST_CHECK(!res.oom_clamped);
    SEPPIA_TEST_EQ(res.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(fb.mapped_bytes(), init_bytes);

    std::vector<uint8_t> host_buf(init_bytes, 0xFF);
    CUDA_CHECK(cudaMemcpy(host_buf.data(), fb.base(), init_bytes, cudaMemcpyDeviceToHost));
    for (uint8_t b : host_buf) {
        SEPPIA_TEST_EQ(b, uint8_t{0});
    }
    fb.release();
}

void test_vmm_grow_elastic_partial_attach_oom_rollback(const GpuContext& ctx,
                                                       bool skip_oom_inject) {
    if (skip_oom_inject || !cuda::vmm_supported()) return;
    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

    cuda::Heap donor;
    donor.reserve(16 * k_mib);
    const std::size_t gran = std::max<std::size_t>(donor.granularity_bytes(), 2 * k_mib);
    donor.grow(4 * gran, gran);
    cuda::VmmReservoir reservoir(16 * gran);
    cuda::sync_setup(ctx.stream.get());
    auto detached = donor.detach_tail_chunks(gran, 3 * gran);
    const std::size_t freed = detached.size() * gran;
    reservoir.deposit(std::move(detached));
    SEPPIA_TEST_EQ(freed, 3 * gran);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), 3 * gran);

    cuda::Heap target;
    const std::size_t huge_va =
        math::align_up(std::max<std::size_t>(total_vram * 2u, std::size_t{64} << 30), gran);
    target.reserve(huge_va);
    target.grow(gran, gran);
    SEPPIA_TEST_EQ(target.mapped_bytes(), gran);

    bool threw = false;
    try {
        std::vector<cuda::VmmChunk> pool = reservoir.acquire(0, 3 * gran, gran);
        std::array<cuda::Heap*, 1> heaps{&target};
        std::array<cuda::VmmTarget, 1> targets{cuda::VmmTarget{.bytes = huge_va}};
        cuda::transfer_vmm(heaps, targets, pool);
    } catch (...) {
        (void)cudaGetLastError();
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    SEPPIA_TEST_EQ(target.mapped_bytes(), gran);
    target.release();
    donor.release();
}

void test_inkling2_state_vmm_grow_and_shrink(const GpuContext& ctx, bool skip_oom_inject) {
    if (!cuda::vmm_supported()) return;
    auto st = models::inkling2::State::create(512000, kv::Format::int8, ctx.stream.get());
    st->map_ctx(2048, ctx.stream.get());
    SEPPIA_TEST_EQ(st->kv.mapped_ctx, 2048);
    const std::size_t mapped_init = st->kv.k_heaps[0].mapped_bytes();
    SEPPIA_TEST_CHECK(mapped_init > 0);
    SEPPIA_TEST_EQ(st->kv.k_heaps[0].used_bytes(), std::size_t{0});

    st->map_ctx(65536, ctx.stream.get());
    SEPPIA_TEST_EQ(st->kv.mapped_ctx, 65536);
    const std::size_t mapped_grown = st->kv.k_heaps[0].mapped_bytes();
    SEPPIA_TEST_CHECK(mapped_grown > mapped_init);

    st->shrink_ctx(2048, ctx.stream.get());
    SEPPIA_TEST_EQ(st->kv.mapped_ctx, 2048);
    SEPPIA_TEST_EQ(st->kv.k_heaps[0].mapped_bytes(), mapped_init);

    if (!skip_oom_inject) {
        std::size_t free_vram = 0;
        std::size_t total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t bytes_per_tok =
            (kv::k_bytes(kv::Format::int8, 16, kv_cfg) + kv::v_bytes(kv::Format::int8, 16, kv_cfg)) *
            static_cast<std::size_t>(models::inkling2::k_full_visits) / 16u;
        const int huge_ctx = static_cast<int>(
            math::align_up(std::min<std::size_t>((total_vram * 2u) / std::max<std::size_t>(bytes_per_tok, 1u),
                                                 std::size_t{1} << 29),
                           std::size_t{16}));
        auto oom_st = models::inkling2::State::create(huge_ctx, kv::Format::int8, ctx.stream.get());
        oom_st->map_ctx(2048, ctx.stream.get());
        std::array<std::size_t, models::inkling2::k_full_visits> prev_k{};
        std::array<std::size_t, models::inkling2::k_full_visits> prev_v{};
        for (int i = 0; i < models::inkling2::k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            prev_k[idx] = oom_st->kv.k_heaps[idx].mapped_bytes();
            prev_v[idx] = oom_st->kv.v_heaps[idx].mapped_bytes();
        }
        bool threw = false;
        try {
            oom_st->map_ctx(huge_ctx, ctx.stream.get());
        } catch (...) {
            (void)cudaGetLastError();
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        SEPPIA_TEST_EQ(oom_st->kv.mapped_ctx, 2048);
        for (int i = 0; i < models::inkling2::k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            SEPPIA_TEST_EQ(oom_st->kv.k_heaps[idx].mapped_bytes(), prev_k[idx]);
            SEPPIA_TEST_EQ(oom_st->kv.v_heaps[idx].mapped_bytes(), prev_v[idx]);
        }
    }
}

void test_graphed_kv_replay_across_elastic_shrink_regrow(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    namespace attn = seppia::kernels::attn;

    const attn::GqaShape shape{16, 2, 256};
    constexpr kv::Format k_fmt = kv::Format::fp8;
    constexpr int k_init_pages = 8;
    constexpr int k_grow_pages = 1024;
    constexpr int k_max_pages = 2048;
    constexpr int k_kv_len = 64;
    constexpr int k_active_pages = k_kv_len / attn::k_kv_page_tokens;

    const std::size_t k_stride =
        attn::gqa_k_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
    const std::size_t v_stride =
        attn::gqa_v_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
    const std::size_t aux_stride =
        attn::gqa_aux_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);

    std::array<cuda::Heap, 3> kv_heaps;
    const std::array<std::size_t, 3> strides = {k_stride, v_stride, aux_stride};
    std::vector<models::KvVmmPlane> kv_planes;
    kv_planes.reserve(3);
    for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t gran =
            std::max<std::size_t>(kv_heaps[i].granularity_bytes(), 2 * k_mib);
        kv_heaps[i].reserve(std::max<std::size_t>(static_cast<std::size_t>(k_max_pages) * strides[i], gran));
        kv_heaps[i].grow(static_cast<std::size_t>(k_init_pages) * strides[i], gran);
        kv_planes.push_back(models::KvVmmPlane{
            .heap = &kv_heaps[i],
            .base = kv_heaps[i].base(),
            .page_stride_bytes = strides[i],
        });
    }

    constexpr int k_moe_layers = 2;
    constexpr int k_moe_experts = 64;
    constexpr int k_moe_max_slots = 64;
    constexpr std::size_t k_moe_slot_stride = 256 * std::size_t{1024};

    const std::size_t table_bytes = kernels::moe::cache::bytes(k_moe_experts, k_moe_max_slots, 0);
    std::vector<cuda::Arena> table_arenas;
    std::vector<kernels::moe::cache::Table> tables(k_moe_layers);
    models::MoeCache bank{};
    bank.max_slots = k_moe_max_slots;
    bank.live_slots = k_moe_max_slots;
    bank.floor_slots = 8;
    for (int l = 0; l < k_moe_layers; ++l) {
        table_arenas.emplace_back(table_bytes);
        tables[static_cast<std::size_t>(l)] =
            kernels::moe::cache::bind(table_arenas.back().data(), k_moe_experts, k_moe_max_slots, 0);
        kernels::moe::cache::seed(tables[static_cast<std::size_t>(l)], ctx.stream.get());
        bank.tables.push_back(&tables[static_cast<std::size_t>(l)]);
        bank.layers.push_back({l, bank.floor_slots, k_moe_max_slots, 1});
        for (int p = 0; p < 2; ++p) {
            models::MoeCachePlane mp{};
            mp.layer_index = static_cast<std::size_t>(l);
            mp.stride_bytes = k_moe_slot_stride;
            mp.max_slots = k_moe_max_slots;
            const std::size_t total_b = static_cast<std::size_t>(k_moe_max_slots) * k_moe_slot_stride;
            mp.heap.reserve(total_b);
            mp.chunk_bytes = std::max<std::size_t>(mp.heap.granularity_bytes(), 2 * k_mib);
            mp.heap.grow(total_b, mp.chunk_bytes);
            bank.planes.push_back(std::move(mp));
        }
    }
    ctx.sync();

    Rng rng(0x68A9E123ULL);
    auto make_bf16 = [&](std::size_t n) {
        std::vector<__nv_bfloat16> v(n);
        for (auto& x : v) x = __float2bfloat16_rn(static_cast<float>(0.3 * rng.normal()));
        return v;
    };
    const auto h_k = make_bf16(static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim));
    const auto h_v = make_bf16(static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim));
    const auto h_q = make_bf16(static_cast<std::size_t>(shape.q_heads * shape.head_dim));

    DeviceArray<__nv_bfloat16> d_k(h_k);
    DeviceArray<__nv_bfloat16> d_v(h_v);
    DeviceArray<__nv_bfloat16> d_q(h_q);

    std::vector<int32_t> bt(k_max_pages, -1);
    for (int p = 0; p < k_active_pages; ++p) bt[static_cast<std::size_t>(p)] = p;
    DeviceArray<int32_t> d_bt(bt);

    attn::GqaPackKvPaged pack{};
    pack.format = k_fmt;
    pack.k = d_k.get();
    pack.v = d_v.get();
    pack.tokens = k_kv_len;
    pack.pos0 = 0;
    pack.block_table = d_bt.get();
    pack.max_pages = k_max_pages;
    pack.k_cache = kv_planes[0].base;
    pack.v_cache = kv_planes[1].base;
    pack.aux_cache = kv_planes[2].base;
    pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
    pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
    pack.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
    pack.shape = shape;
    attn::gqa_pack_kv_paged(pack, ctx.stream.get());
    ctx.sync();

    kernels::SlotInput slot{};
    slot.slot_id = 0;
    slot.seq_tokens = k_kv_len - 1;
    slot.offset_rows = 0;
    slot.draft_tokens = 0;
    slot.new_logical_page = -1;
    slot.new_page_id = -1;
    DeviceArray<kernels::SlotInput> d_slot(std::vector<kernels::SlotInput>{slot});

    const std::size_t out_elems = static_cast<std::size_t>(shape.q_heads * shape.head_dim);
    DeviceArray<__nv_bfloat16> d_out(out_elems);
    const std::size_t scratch_b = std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(1, shape), 4096u);
    DeviceArray<uint8_t> d_scratch(scratch_b);

    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    auto launch_decode = [&] {
        attn::GqaDecodePaged args{};
        args.q = d_q.get();
        args.format = k_fmt;
        args.k_cache = kv_planes[0].base;
        args.v_cache = kv_planes[1].base;
        args.aux_cache = kv_planes[2].base;
        args.k_page_stride_bytes = static_cast<int64_t>(k_stride);
        args.v_page_stride_bytes = static_cast<int64_t>(v_stride);
        args.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
        args.block_tables = d_bt.get();
        args.max_pages_per_slot = k_max_pages;
        args.slots_dev = d_slot.get();
        args.bucket_slots = 1;
        args.max_rows = 1;
        args.scale = scale;
        args.scratch = d_scratch.get();
        args.scratch_bytes = scratch_b;
        args.out = d_out.get();
        args.shape = shape;
        args.sms = ctx.facts.sms;
        (void)attn::gqa_decode_paged(args, ctx.stream.get());
    };

    d_out.poison_nan(ctx.stream.get());
    launch_decode();
    ctx.sync();
    const auto eager_baseline = d_out.download();

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), launch_decode);
    graph.instantiate(ctx.stream.get());

    auto assert_graph_matches = [&](const char* phase) {
        d_out.poison_nan(ctx.stream.get());
        d_scratch.poison(0xA5, ctx.stream.get());
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto got = d_out.download();
        SEPPIA_TEST_EQ(
            std::memcmp(got.data(), eager_baseline.data(), got.size() * sizeof(__nv_bfloat16)), 0);
        std::printf("PASS graphed_kv_replay[%s] bit-identical\n", phase);
    };

    assert_graph_matches("before_shrink");

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const std::size_t tight_floor = free_vram;

    cuda::VmmReservoir reservoir;
    models::ElasticVmmContext gctx{
        .kv_planes = kv_planes,
        .reservoir = &reservoir,
        .moe_cache = &bank,
        .spill_moe = nullptr,
        .stream = ctx.stream.get(),
        .vram_floor_bytes = tight_floor,
        .init_mapped_pages = k_init_pages,
        .max_pages = k_max_pages,
        .current_mapped_pages = k_init_pages,
        .is_initial_map = false,
        .log_prefix = "l0_graph_vmm",
    };

    const auto gres = models::elastic_vmm_grow(gctx, k_grow_pages);
    SEPPIA_TEST_CHECK(!gres.oom_clamped);
    SEPPIA_TEST_EQ(gres.mapped_pages, k_grow_pages);
    SEPPIA_TEST_CHECK(bank.live_slots < bank.max_slots);
    assert_graph_matches("while_shrunk");

    gctx.current_mapped_pages = gres.mapped_pages;
    const auto sres = models::elastic_vmm_shrink(gctx, k_init_pages);
    SEPPIA_TEST_EQ(sres.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);
    assert_graph_matches("after_regrow");

    graph.reset();
    for (auto& h : kv_heaps) h.release();
    for (auto& mp : bank.planes) mp.heap.release();
}

void test_graph_capture_oom_unwind_raii(const GpuContext& ctx, bool skip_oom_inject) {
    constexpr int k_tokens = 4;
    constexpr int k_q_heads = 4;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;

    Rng rng(0xC4970011ULL);
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(k_tokens * k_q_heads * k_head_dim));
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(k_tokens * k_kv_heads * k_head_dim));
    for (auto& v : h_q) v = __float2bfloat16_rn(static_cast<float>(0.3 * rng.normal()));
    for (auto& v : h_k) v = __float2bfloat16_rn(static_cast<float>(0.3 * rng.normal()));

    DeviceArray<__nv_bfloat16> d_q(h_q);
    DeviceArray<__nv_bfloat16> d_k(h_k);

    auto launch_rope = [&] {
        kernels::rope::Args args{};
        args.q = d_q.get();
        args.k = d_k.get();
        args.tokens = k_tokens;
        args.q_heads = k_q_heads;
        args.kv_heads = k_kv_heads;
        args.q_row_stride = k_q_heads * k_head_dim;
        args.k_row_stride = k_kv_heads * k_head_dim;
        args.pos_offset = 128;
        args.params.theta = 1000000.0f;
        args.params.head_dim = k_head_dim;
        args.params.rotary_dim = k_head_dim;
        kernels::rope::apply_neox(args, ctx.stream.get());
    };

    launch_rope();
    ctx.sync();
    const auto expected_q = d_q.download();
    d_q.upload(h_q);
    d_k.upload(h_k);

    std::size_t free_before = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();

    {
        auto pinned_guard = cuda::try_pin(std::size_t{1} << 20);
        cuda::Graph failing_graph;
        bool threw = false;
        try {
            failing_graph.capture(ctx.stream.get(), [&] {
                launch_rope();
                if (!skip_oom_inject) {
                    const std::size_t impossible = std::max<std::size_t>(total_vram * 4u, std::size_t{256} << 30);
                    cuda::DeviceBuffer doomed(impossible);
                    (void)doomed;
                } else {
                    throw std::runtime_error("simulated capture unwind");
                }
            });
        } catch (const std::exception&) {
            (void)cudaGetLastError();
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        SEPPIA_TEST_CHECK(!failing_graph.is_ready());
        (void)pinned_guard;
    }

    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusActive;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &cap_status));
    SEPPIA_TEST_CHECK(cap_status == cudaStreamCaptureStatusNone);
    SEPPIA_TEST_EQ(static_cast<int>(cudaGetLastError()), static_cast<int>(cudaSuccess));

    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    const std::size_t leak_delta = free_before > free_after ? (free_before - free_after) : 0;
    SEPPIA_TEST_CHECK(leak_delta <= 4 * k_mib);

    d_q.upload(h_q);
    d_k.upload(h_k);
    cuda::Graph recovery_graph;
    recovery_graph.capture(ctx.stream.get(), launch_rope);
    recovery_graph.instantiate(ctx.stream.get());
    recovery_graph.launch(ctx.stream.get());
    ctx.sync();
    const auto recovered_q = d_q.download();
    SEPPIA_TEST_EQ(
        std::memcmp(recovered_q.data(), expected_q.data(), expected_q.size() * sizeof(__nv_bfloat16)),
        0);
    std::printf("PASS graph_capture_oom_unwind_raii (0 leaked handles, clean recovery)\n");
}

void test_long_ctx_512k_1m_rope_and_kv_offset_overflow(const GpuContext& ctx) {
    namespace attn = seppia::kernels::attn;

    {
        const std::size_t bf16_1m_k = attn::gqa_k_bytes(kv::Format::bf16, 1048576, 8, 256);
        const std::size_t expected_bf16_1m_k =
            std::size_t{1048576} * std::size_t{8} * std::size_t{256} * sizeof(uint16_t);
        SEPPIA_TEST_EQ(bf16_1m_k, expected_bf16_1m_k);
        SEPPIA_TEST_CHECK(bf16_1m_k > static_cast<std::size_t>((std::numeric_limits<int32_t>::max)()));

        const std::size_t fp8_1m_k = attn::gqa_k_bytes(kv::Format::fp8, 1048576, 8, 256);
        const std::size_t expected_fp8_1m_k =
            std::size_t{1048576} * std::size_t{8} * std::size_t{256};
        SEPPIA_TEST_EQ(fp8_1m_k, expected_fp8_1m_k);
        SEPPIA_TEST_CHECK(fp8_1m_k >= (std::size_t{2} << 30));
    }

    {
        constexpr int k_tokens = 4;
        constexpr int k_q_heads = 2;
        constexpr int k_kv_heads = 2;
        constexpr int k_head_dim = 128;
        constexpr int k_rotary_dim = 128;
        constexpr float k_theta = 1000000.0f;
        constexpr std::array<int64_t, 4> k_long_positions = {262144, 524287, 524288, 1048575};

        Rng rng(0x51201024ULL);
        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(k_tokens * k_q_heads * k_head_dim));
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(k_tokens * k_kv_heads * k_head_dim));
        for (auto& v : h_q) v = __float2bfloat16_rn(static_cast<float>(0.4 * rng.normal()));
        for (auto& v : h_k) v = __float2bfloat16_rn(static_cast<float>(0.4 * rng.normal()));

        for (int64_t pos0 : k_long_positions) {
            DeviceArray<__nv_bfloat16> d_q(h_q);
            DeviceArray<__nv_bfloat16> d_k(h_k);

            kernels::rope::Args args{};
            args.q = d_q.get();
            args.k = d_k.get();
            args.tokens = k_tokens;
            args.q_heads = k_q_heads;
            args.kv_heads = k_kv_heads;
            args.q_row_stride = k_q_heads * k_head_dim;
            args.k_row_stride = k_kv_heads * k_head_dim;
            args.pos_offset = pos0;
            args.params.theta = k_theta;
            args.params.head_dim = k_head_dim;
            args.params.rotary_dim = k_rotary_dim;
            args.params.scale = 1.0f;
            kernels::rope::apply_neox(args, ctx.stream.get());
            ctx.sync();

            const auto got_q = d_q.download();
            double worst = 0.0;
            const int half = k_rotary_dim / 2;
            for (int t = 0; t < k_tokens; ++t) {
                const double pos_f64 = static_cast<double>(pos0 + t);
                for (int h = 0; h < k_q_heads; ++h) {
                    const std::size_t base = static_cast<std::size_t>((t * k_q_heads + h) * k_head_dim);
                    for (int i = 0; i < half; ++i) {
                        const double inv_freq =
                            std::pow(static_cast<double>(k_theta),
                                     -static_cast<double>(2 * i) / static_cast<double>(k_rotary_dim));
                        const double ang = pos_f64 * inv_freq;
                        const double c = std::cos(ang);
                        const double s = std::sin(ang);
                        const double x0 = to_f64(h_q[base + static_cast<std::size_t>(i)]);
                        const double x1 = to_f64(h_q[base + static_cast<std::size_t>(i + half)]);
                        const double ref0 = x0 * c - x1 * s;
                        const double ref1 = x0 * s + x1 * c;
                        const double g0 = to_f64(got_q[base + static_cast<std::size_t>(i)]);
                        const double g1 = to_f64(got_q[base + static_cast<std::size_t>(i + half)]);
                        SEPPIA_TEST_CHECK(std::isfinite(g0) && std::isfinite(g1));
                        worst = std::max(worst, std::fabs(g0 - ref0));
                        worst = std::max(worst, std::fabs(g1 - ref1));
                    }
                }
            }
            SEPPIA_TEST_CHECK(worst < 0.05);
        }

        for (int64_t pos0 : {int64_t{524287}, int64_t{1048575}}) {
            DeviceArray<__nv_bfloat16> d_q(h_q);
            DeviceArray<__nv_bfloat16> d_k(h_k);
            kernels::rope::Args args{};
            args.q = d_q.get();
            args.k = d_k.get();
            args.tokens = k_tokens;
            args.q_heads = k_q_heads;
            args.kv_heads = k_kv_heads;
            args.q_row_stride = k_q_heads * k_head_dim;
            args.k_row_stride = k_kv_heads * k_head_dim;
            args.pos_offset = pos0;
            args.params.theta = k_theta;
            args.params.head_dim = k_head_dim;
            args.params.rotary_dim = k_rotary_dim;
            args.params.scale = 4.0f;
            args.params.orig_max_pos = 32768;
            args.params.yarn_beta_fast = 32.0f;
            args.params.yarn_beta_slow = 1.0f;
            args.params.yarn_attn_scale = 1.1f;
            kernels::rope::apply_interleaved(args, ctx.stream.get());
            ctx.sync();

            const auto got_q = d_q.download();
            constexpr double k_two_pi = 6.283185307179586476925286766559;
            const double log_theta = std::log(static_cast<double>(k_theta));
            const int half = k_rotary_dim / 2;
            auto corr_dim = [&](double n_rot) {
                return (static_cast<double>(k_rotary_dim) *
                        std::log(32768.0 / (n_rot * k_two_pi))) /
                       (2.0 * log_theta);
            };
            const double lo = std::max(0.0, std::floor(corr_dim(32.0)));
            const double hi = std::min(static_cast<double>(half - 1), std::ceil(corr_dim(1.0)));
            const double span = (hi > lo) ? (hi - lo) : 1e-3;
            const double inv_scale = 1.0 / 4.0;
            double worst = 0.0;
            for (int t = 0; t < k_tokens; ++t) {
                const double pos_f64 = static_cast<double>(pos0 + t);
                for (int h = 0; h < k_q_heads; ++h) {
                    const std::size_t base = static_cast<std::size_t>((t * k_q_heads + h) * k_head_dim);
                    for (int i = 0; i < half; ++i) {
                        const double base_inv =
                            std::pow(static_cast<double>(k_theta),
                                     -static_cast<double>(2 * i) / static_cast<double>(k_rotary_dim));
                        const double ramp = 1.0 - std::clamp((static_cast<double>(i) - lo) / span, 0.0, 1.0);
                        const double inv_freq = base_inv * (ramp * (1.0 - inv_scale) + inv_scale);
                        const double ang = pos_f64 * inv_freq;
                        const double ce = std::cos(ang) * 1.1;
                        const double se = std::sin(ang) * 1.1;
                        const double x0 = to_f64(h_q[base + static_cast<std::size_t>(2 * i)]);
                        const double x1 = to_f64(h_q[base + static_cast<std::size_t>(2 * i + 1)]);
                        const double g0 = to_f64(got_q[base + static_cast<std::size_t>(2 * i)]);
                        const double g1 = to_f64(got_q[base + static_cast<std::size_t>(2 * i + 1)]);
                        SEPPIA_TEST_CHECK(std::isfinite(g0) && std::isfinite(g1));
                        worst = std::max(worst, std::fabs(g0 - (x0 * ce - x1 * se)));
                        worst = std::max(worst, std::fabs(g1 - (x0 * se + x1 * ce)));
                    }
                }
            }
            SEPPIA_TEST_CHECK(worst < 0.05);
        }
        std::printf("PASS long_ctx_rope_512k_1m (neox + interleaved YaRN pos=262144..1048575 vs FP64 oracle)\n");
    }

    {
        const attn::GqaShape shape{16, 2, 256};
        constexpr kv::Format k_fmt = kv::Format::fp8;
        constexpr int k_max_pages = 65536;
        constexpr int k_phys_pages = 2;
        const std::size_t k_stride =
            attn::gqa_k_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t v_stride =
            attn::gqa_v_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t aux_stride =
            attn::gqa_aux_bytes(k_fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);

        DeviceArray<uint8_t> d_k_cache(static_cast<std::size_t>(k_phys_pages) * k_stride);
        DeviceArray<uint8_t> d_v_cache(static_cast<std::size_t>(k_phys_pages) * v_stride);
        DeviceArray<uint8_t> d_aux_cache(static_cast<std::size_t>(k_phys_pages) * aux_stride);

        std::vector<int32_t> bt(k_max_pages, 0);
        bt[32768] = 1;
        bt[65535] = 1;
        DeviceArray<int32_t> d_bt(bt);

        Rng rng(0x1048576ULL);
        std::vector<__nv_bfloat16> h_kv(
            static_cast<std::size_t>(attn::k_kv_page_tokens * shape.kv_heads * shape.head_dim));
        for (auto& v : h_kv) v = __float2bfloat16_rn(static_cast<float>(0.25 * rng.normal()));
        DeviceArray<__nv_bfloat16> d_kv(h_kv);

        for (int64_t high_pos : {int64_t{0}, int64_t{524288}, int64_t{1048560}}) {
            attn::GqaPackKvPaged pack{};
            pack.format = k_fmt;
            pack.k = d_kv.get();
            pack.v = d_kv.get();
            pack.tokens = attn::k_kv_page_tokens;
            pack.pos0 = high_pos;
            pack.block_table = d_bt.get();
            pack.max_pages = k_max_pages;
            pack.k_cache = d_k_cache.get();
            pack.v_cache = d_v_cache.get();
            pack.aux_cache = d_aux_cache.get();
            pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            pack.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
            pack.shape = shape;
            attn::gqa_pack_kv_paged(pack, ctx.stream.get());
        }
        ctx.sync();

        const auto k_bytes_got = d_k_cache.download();
        SEPPIA_TEST_EQ(
            std::memcmp(k_bytes_got.data(), k_bytes_got.data() + k_stride, k_stride), 0);

        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(shape.q_heads * shape.head_dim));
        for (auto& v : h_q) v = __float2bfloat16_rn(static_cast<float>(0.3 * rng.normal()));
        DeviceArray<__nv_bfloat16> d_q(h_q);
        DeviceArray<__nv_bfloat16> d_out(h_q.size());
        const std::size_t scratch_b =
            std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(1, shape), 4096u);
        DeviceArray<uint8_t> d_scratch(scratch_b);

        for (int32_t seq_pos : {int32_t{524287}, int32_t{1048575}}) {
            kernels::SlotInput slot{};
            slot.slot_id = 0;
            slot.seq_tokens = seq_pos;
            slot.offset_rows = 0;
            slot.draft_tokens = 0;
            slot.new_logical_page = -1;
            slot.new_page_id = -1;
            DeviceArray<kernels::SlotInput> d_slot(std::vector<kernels::SlotInput>{slot});

            d_out.poison_nan(ctx.stream.get());
            attn::GqaDecodePaged args{};
            args.q = d_q.get();
            args.format = k_fmt;
            args.k_cache = d_k_cache.get();
            args.v_cache = d_v_cache.get();
            args.aux_cache = d_aux_cache.get();
            args.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            args.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            args.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
            args.block_tables = d_bt.get();
            args.max_pages_per_slot = k_max_pages;
            args.slots_dev = d_slot.get();
            args.bucket_slots = 1;
            args.max_rows = 1;
            args.scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
            args.scratch = d_scratch.get();
            args.scratch_bytes = scratch_b;
            args.out = d_out.get();
            args.shape = shape;
            args.sms = ctx.facts.sms;
            (void)attn::gqa_decode_paged(args, ctx.stream.get());
            ctx.sync();

            const auto got = d_out.download();
            for (const auto& v : got) SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));
        }
        std::printf("PASS long_ctx_kv_paged_512k_1m (pos=524287,1048575, 0 overflow/NaN)\n");
    }
}

void test_park_async_followed_by_overwrite_and_vmm_shrink(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;

    constexpr int k_init_ctx = 512;
    constexpr int k_grown_ctx = 2048;
    constexpr int k_page_tokens = models::inkling2::k_page_tokens;
    constexpr int k_grown_pages = k_grown_ctx / k_page_tokens;

    auto st = models::inkling2::State::create(k_grown_ctx, kv::Format::int8, ctx.stream.get());
    st->map_ctx(k_grown_ctx, ctx.stream.get());
    st->kv.mapped_pages = k_grown_pages;

    std::vector<int32_t> pids(k_grown_pages);
    for (int i = 0; i < k_grown_pages; ++i) pids[static_cast<std::size_t>(i)] = i;

    const std::size_t kp = st->kv.k_page_bytes;
    const std::size_t vp = st->kv.v_page_bytes;
    const std::size_t ap = st->kv.aux_page_bytes;
    cuda::PackPlan plan;
    for (int f = 0; f < models::inkling2::k_full_visits; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        cuda::append_coalesced_plane_segments(plan, st->kv.k_ptrs[fi], kp, pids,
                                              st->kv.mapped_pages);
        cuda::append_coalesced_plane_segments(plan, st->kv.v_ptrs[fi], vp, pids,
                                              st->kv.mapped_pages);
        if (ap > 0 && st->kv.aux_ptrs[fi] != nullptr) {
            cuda::append_coalesced_plane_segments(plan, st->kv.aux_ptrs[fi], ap, pids,
                                                  st->kv.mapped_pages);
        }
    }
    const std::size_t ring_b =
        static_cast<std::size_t>(st->ring_slot_stride_elems) * sizeof(uint16_t);
    plan.push(st->k_ring_at(0, 0), ring_b);
    plan.push(st->v_ring_at(0, 0), ring_b);

    std::vector<uint8_t> expected_blob(plan.total_bytes);
    for (std::size_t i = 0; i < expected_blob.size(); ++i) {
        expected_blob[i] = static_cast<uint8_t>(((i * 73u) ^ (i >> 8) ^ 0xA5u) & 0xFFu);
    }

    cuda::OwnedStream aux_stream = cuda::OwnedStream::create(true);
    cuda::Event park_src_ready = cuda::Event::create(cudaEventDisableTiming);
    cuda::Event park_read_done = cuda::Event::create(cudaEventDisableTiming);
    cuda::DmaBatch dma;
    constexpr std::size_t k_bounce_bytes = std::size_t{256} << 10;
    cuda::DeviceBuffer bounce(k_bounce_bytes);
    auto pinned = cuda::try_pin(plan.total_bytes);
    SEPPIA_TEST_CHECK(pinned.has_value());

    std::memcpy(pinned->data(), expected_blob.data(), plan.total_bytes);
    {
        cuda::SegmentCursor seed_cur(plan.segments);
        std::vector<dma::Copy> ops;
        for (std::size_t off = 0; off < plan.total_bytes;) {
            const std::size_t take = std::min(k_bounce_bytes, plan.total_bytes - off);
            CUDA_CHECK(cudaMemcpyAsync(bounce.data(), pinned->data() + off, take,
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            SEPPIA_TEST_EQ(seed_cur.next_unpack_ops(bounce.data(), take, ops), take);
            dma.copy_async(ops, ctx.stream.get());
            off += take;
        }
    }
    ctx.sync();
    std::memset(pinned->data(), 0, plan.total_bytes);

    park_src_ready.record(ctx.stream.get());
    park_src_ready.wait(aux_stream.get());
    {
        cuda::SegmentCursor pack_cur(plan.segments);
        std::vector<dma::Copy> ops;
        for (std::size_t off = 0; off < plan.total_bytes;) {
            const std::size_t take = std::min(k_bounce_bytes, plan.total_bytes - off);
            SEPPIA_TEST_EQ(pack_cur.next_pack_ops(bounce.data(), take, ops), take);
            dma.copy_async(ops, aux_stream.get());
            CUDA_CHECK(cudaMemcpyAsync(pinned->data() + off, bounce.data(), take,
                                       cudaMemcpyDeviceToHost, aux_stream.get()));
            off += take;
        }
    }
    park_read_done.record(aux_stream.get());

    park_read_done.wait(ctx.stream.get());
    for (const dma::Segment& seg : plan.segments) {
        CUDA_CHECK(cudaMemsetAsync(seg.ptr, 0x5A, seg.bytes, ctx.stream.get()));
    }
    st->shrink_ctx(k_init_ctx, ctx.stream.get());
    st->map_ctx(k_grown_ctx, ctx.stream.get());
    st->kv.mapped_pages = k_grown_pages;

    park_src_ready.record(ctx.stream.get());
    park_src_ready.wait(aux_stream.get());
    {
        cuda::SegmentCursor restore_cur(plan.segments);
        std::vector<dma::Copy> ops;
        for (std::size_t off = 0; off < plan.total_bytes;) {
            const std::size_t take = std::min(k_bounce_bytes, plan.total_bytes - off);
            CUDA_CHECK(cudaMemcpyAsync(bounce.data(), pinned->data() + off, take,
                                       cudaMemcpyHostToDevice, aux_stream.get()));
            SEPPIA_TEST_EQ(restore_cur.next_unpack_ops(bounce.data(), take, ops), take);
            dma.copy_async(ops, aux_stream.get());
            off += take;
        }
    }
    park_read_done.record(aux_stream.get());
    park_read_done.wait(ctx.stream.get());
    ctx.sync();

    std::vector<uint8_t> restored_blob(plan.total_bytes, 0);
    std::size_t pos = 0;
    for (const dma::Segment& seg : plan.segments) {
        CUDA_CHECK(cudaMemcpy(restored_blob.data() + pos, seg.ptr, seg.bytes,
                              cudaMemcpyDeviceToHost));
        pos += seg.bytes;
    }
    SEPPIA_TEST_EQ(std::memcmp(restored_blob.data(), expected_blob.data(), plan.total_bytes), 0);
    cuda::drain_teardown(aux_stream.get());
    std::printf("PASS test_park_async_followed_by_overwrite_and_vmm_shrink (%zu bytes exact)\n",
                plan.total_bytes);
}

void test_vision_vram_guard_reclaim_order(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    cuda::Heap donor;
    donor.reserve(16 * k_mib);
    const std::size_t gran = std::max<std::size_t>(donor.granularity_bytes(), 2 * k_mib);
    donor.grow(4 * gran, gran);
    cuda::VmmReservoir reservoir(16 * gran);
    cuda::sync_setup(ctx.stream.get());
    reservoir.deposit(donor.detach_tail_chunks(gran, 3 * gran));
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), 3 * gran);

    const std::size_t cur_free_0 = cuda::available_vram_above_floor(-1, 0);
    {
        cuda::Arena scratch(4 * k_mib);
        models::ReclaimTargets vctx{};
        vctx.stream = ctx.stream.get();
        vctx.vram_floor_bytes = cur_free_0 > (512 * k_mib) ? (cur_free_0 - 512 * k_mib) : 0;
        vctx.reservoir = &reservoir;
        vctx.scratch_arenas = {&scratch, nullptr, nullptr, nullptr};
        models::VramLoan g = models::reclaim_vram(vctx, 256 * k_mib);
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), 3 * gran);
        SEPPIA_TEST_EQ(scratch.capacity_bytes(), 4 * k_mib);
        SEPPIA_TEST_CHECK(!g.is_armed());
    }

    {
        cuda::Arena scratch(4 * k_mib);
        const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
        models::ReclaimTargets vctx{};
        vctx.stream = ctx.stream.get();
        vctx.vram_floor_bytes = cur_free;
        vctx.reservoir = &reservoir;
        vctx.scratch_arenas = {&scratch, nullptr, nullptr, nullptr};
        models::VramLoan g = models::reclaim_vram(vctx, gran);
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(scratch.capacity_bytes(), 4 * k_mib);
        SEPPIA_TEST_CHECK(!g.is_armed());
    }

    cuda::sync_setup(ctx.stream.get());
    reservoir.deposit(donor.detach_tail_chunks(0, gran));
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), gran);
    {
        cuda::Arena fake_prefill_scratch(8 * k_mib);
        const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
        models::ReclaimTargets vctx{};
        vctx.stream = ctx.stream.get();
        vctx.vram_floor_bytes = cur_free;
        vctx.reservoir = &reservoir;
        vctx.scratch_arenas = {&fake_prefill_scratch, nullptr, nullptr, nullptr};
        models::VramLoan g = models::reclaim_vram(vctx, gran + 4 * k_mib);
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(fake_prefill_scratch.capacity_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(!g.is_armed());
    }
    {
        const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
        models::ReclaimTargets vctx{};
        vctx.vram_floor_bytes = cur_free + (128 * k_mib);
        vctx.mode = models::ReclaimMode::strict_floor;
        SEPPIA_TEST_THROWS((void)models::reclaim_vram(vctx, 16 * k_mib), std::runtime_error);
        vctx.vram_floor_bytes = cur_free > (32 * k_mib) ? (cur_free - 32 * k_mib) : 0;
        SEPPIA_TEST_CHECK(!models::reclaim_vram(vctx, 16 * k_mib).is_armed());
    }
    {
        constexpr int k_experts = 8;
        constexpr int k_vram_slots = 4;
        constexpr int k_hidden = 1024;
        constexpr int k_inter = 1024;
        const std::size_t w13_stride =
            static_cast<std::size_t>(2 * k_inter) * static_cast<std::size_t>(k_hidden / 32) * 17u;
        const std::size_t w2_stride =
            static_cast<std::size_t>(k_hidden) * static_cast<std::size_t>(k_inter / 32) * 17u;
        std::vector<uint8_t> h_w13(static_cast<std::size_t>(k_experts) * w13_stride, 0u);
        std::vector<uint8_t> h_w2(static_cast<std::size_t>(k_experts) * w2_stride, 0u);
        weights::Expert ex{};
        ex.w13 = h_w13.data();
        ex.w2 = h_w2.data();
        ex.w13_format = weights::QuantFormat::mxfp4;
        ex.w2_format = weights::QuantFormat::mxfp4;
        ex.gate_up = weights::GateUpLayout::interleaved;
        ex.w13_layout = weights::ExpertLayout::row_major;
        ex.w2_layout = weights::ExpertLayout::row_major;

        models::SpillMoeConfig scfg{};
        scfg.device_id = 0;
        scfg.use_vmm = true;
        scfg.layers.push_back(models::SpillLayerSpec{
            .layer = 0,
            .vram_slots = k_vram_slots,
            .w13_stride_bytes = w13_stride,
            .w2_stride_bytes = w2_stride,
            .host_experts = ex,
            .shape = weights::MoeShape{.hidden = k_hidden,
                                       .inter = k_inter,
                                       .experts = k_experts,
                                       .top_k = 2},
            .is_host_unpinned = true,
        });
        auto spill = models::SpillMoe::create(scfg, ctx.facts, ctx.stream.get());
        SEPPIA_TEST_EQ(spill->layer_count(), 1);
        SEPPIA_TEST_EQ(spill->num_experts(0), k_experts);
        const models::ElasticCacheState ecs_before =
            models::summarize_elastic_cache_state(models::MoeCache{}, spill.get());
        SEPPIA_TEST_EQ(ecs_before.layer_residency.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ecs_before.layer_residency[0].layer_idx, uint16_t{0});
        SEPPIA_TEST_EQ(ecs_before.layer_residency[0].gpu_slots,
                       static_cast<uint16_t>(k_vram_slots));
        SEPPIA_TEST_EQ(ecs_before.layer_residency[0].total_slots,
                       static_cast<uint16_t>(k_experts));
        spill->fence_lending(ctx.stream.get());
        const std::size_t lent_bytes = spill->set_kv_lend_bytes(16 * k_mib, ctx.stream.get());
        SEPPIA_TEST_CHECK(lent_bytes > 0);
        const models::ElasticCacheState ecs_lent =
            models::summarize_elastic_cache_state(models::MoeCache{}, spill.get());
        SEPPIA_TEST_EQ(ecs_lent.layer_residency[0].gpu_slots, uint16_t{2});
        SEPPIA_TEST_EQ(ecs_lent.layer_residency[0].total_slots, static_cast<uint16_t>(k_experts));
        SEPPIA_TEST_EQ(spill->set_kv_lend_bytes(0, ctx.stream.get()), std::size_t{0});
        SEPPIA_TEST_EQ(spill->live_slots(0), k_vram_slots);

        perf::state().reset();
        const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
        models::ReclaimTargets tight_ctx{};
        tight_ctx.stream = ctx.stream.get();
        tight_ctx.vram_floor_bytes = cur_free;
        tight_ctx.mode = models::ReclaimMode::advisory;
        tight_ctx.spill_moe = spill.get();
        models::VramLoan g = models::reclaim_vram(tight_ctx, 256 * k_mib);
        SEPPIA_TEST_CHECK(g.is_armed());
        SEPPIA_TEST_EQ(test::perf_note_count("vram_reclaim_tight"), std::size_t{1});
    }
    donor.release();
}

void test_transition_faults_bind_experts_and_warm_reservoir(GpuContext& ctx) {
    const std::size_t gran_raw = cuda::vmm_granularity_bytes();
    if (gran_raw == 0) return;

    VramScope vram;
    {
        cuda::Heap kv_heap;
        kv_heap.reserve(8 * k_mib);
        const std::size_t gran = std::max<std::size_t>(kv_heap.granularity_bytes(), 2 * k_mib);
        kv_heap.grow(gran, gran);
        kv_heap.grow(2 * gran, gran);
        cuda::VmmReservoir warm_reservoir(4 * gran);
        cuda::sync_setup(ctx.stream.get());
        std::vector<cuda::VmmChunk> released = kv_heap.detach_tail_chunks(gran, gran);
        SEPPIA_TEST_EQ(released.size(), 1u);
        warm_reservoir.deposit(std::move(released));
        SEPPIA_TEST_EQ(warm_reservoir.cached_bytes(), gran);

        const std::array<models::KvVmmPlane, 1> planes{models::KvVmmPlane{
            .heap = &kv_heap,
            .base = kv_heap.base(),
            .page_stride_bytes = gran / 4,
        }};

        auto& ledger = cuda::memory_ledger();
        constexpr mem::Resource k_gpu{mem::ResourceKind::device, 0};
        ledger.refresh(cuda::observe_memory);
        const auto gpu_snap = ledger.probe(k_gpu);
        SEPPIA_TEST_CHECK(gpu_snap.has_value());
        const std::size_t zero_new_cap =
            std::max(gpu_snap->account.owned_bytes, gpu_snap->account.observed_used_bytes);
        {
            const mem::Budget zero_new_vram(
                ledger, {{k_gpu, gpu_snap->account.free_bytes, zero_new_cap}});
            std::uint32_t grow_remap_calls = 0;
            models::ElasticVmmContext gctx{
                .kv_planes = planes,
                .reservoir = &warm_reservoir,
                .moe_cache = nullptr,
                .spill_moe = nullptr,
                .kv_generation = &grow_remap_calls,
                .stream = ctx.stream.get(),
                .vram_floor_bytes = gpu_snap->account.free_bytes,
                .init_mapped_pages = 4,
                .max_pages = 8,
                .current_mapped_pages = 4,
                .is_initial_map = false,
                .invalidate_before_remap = true,
                .log_prefix = "transition_faults",
            };
            const models::ElasticVmmOutcome after = models::elastic_vmm_grow(gctx, 8);
            SEPPIA_TEST_EQ(after.mapped_pages, 8);
            SEPPIA_TEST_EQ(grow_remap_calls, 1u);
            SEPPIA_TEST_EQ(warm_reservoir.cached_bytes(), std::size_t{0});

            std::uint32_t shrink_remap_calls = 0;
            gctx.current_mapped_pages = 8;
            gctx.kv_generation = &shrink_remap_calls;
            const models::ElasticVmmOutcome shrunk = models::elastic_vmm_shrink(gctx, 4);
            SEPPIA_TEST_EQ(shrunk.mapped_pages, 4);
            SEPPIA_TEST_EQ(shrink_remap_calls, 1u);
            warm_reservoir.clear();
        }

        {
            namespace cache = kernels::moe::cache;
            constexpr int k_experts = 4;
            cuda::Arena tbl_arena(cache::bytes(k_experts, k_experts, 0));
            auto table = cache::bind(tbl_arena.data(), k_experts, k_experts, 0, 1);
            models::MoeCache bank;
            bank.layers.push_back({0, 1, k_experts, 1});
            bank.tables.push_back(&table);
            bank.layer_live_slots.push_back(1);
            bank.layer_max_slots.push_back(k_experts);
            auto& plane = bank.planes.emplace_back();
            plane.layer_index = 0;
            plane.max_slots = k_experts;
            plane.stride_bytes = plane.chunk_bytes = gran;
            plane.heap.reserve(k_experts * gran);
            plane.heap.grow(gran, gran);
            bank.floor_slots = bank.live_slots = 1;
            bank.max_slots = k_experts;
            cache::seed(table, ctx.stream.get());
            ctx.sync();

            kv_heap.grow(2 * gran, gran);
            ledger.refresh(cuda::observe_memory);
            const auto snap_tight = ledger.probe(k_gpu);
            SEPPIA_TEST_CHECK(snap_tight.has_value());
            std::uint32_t fallback_shrink_calls = 0;
            models::ElasticVmmContext sctx{
                .kv_planes = planes,
                .reservoir = nullptr,
                .moe_cache = &bank,
                .spill_moe = nullptr,
                .kv_generation = &fallback_shrink_calls,
                .stream = ctx.stream.get(),
                .vram_floor_bytes = snap_tight->account.free_bytes + gran * 8,
                .init_mapped_pages = 4,
                .max_pages = 8,
                .current_mapped_pages = 8,
                .is_initial_map = false,
                .invalidate_before_remap = true,
                .log_prefix = "shrink_unfit",
            };
            const models::ElasticVmmOutcome sres = models::elastic_vmm_shrink(sctx, 4);
            SEPPIA_TEST_EQ(sres.mapped_pages, 4);
            SEPPIA_TEST_EQ(fallback_shrink_calls, 1u);
            SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), gran);
        }

        perf::state().reset();
        models::GraphCache<int> cache;
        cache.bind_experts(false, ctx.stream.get());
        cache.prepare(0, [&] {
            (void)models::capture_or_replay(cache, 2, ctx.stream.get(), [&] {
                CUDA_CHECK(cudaMemsetAsync(kv_heap.base(), 0x2A, 64, ctx.stream.get()));
            });
        });
        cache.bind_experts(true, ctx.stream.get());
        SEPPIA_TEST_EQ(cache.entries.size(), 1u);
        SEPPIA_TEST_CHECK(!cache.contains(2));
        cache.prepare(0, [&] {
            (void)models::capture_or_replay(cache, 1, ctx.stream.get(), [&] {
                CUDA_CHECK(cudaMemsetAsync(kv_heap.base(), 0x3B, 64, ctx.stream.get()));
            });
        });
        SEPPIA_TEST_EQ(cache.entries.size(), 2u);
        SEPPIA_TEST_CHECK(cache.contains(1));
        SEPPIA_TEST_CHECK(!cache.contains(2));
        SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                       uint64_t{0});

        kv_heap.grow(2 * gran, gran);
        kv_heap.shrink(gran);
        cache.bind_experts(false, ctx.stream.get());
        SEPPIA_TEST_EQ(cache.entries.size(), 2u);
        SEPPIA_TEST_CHECK(!cache.contains(1));
        SEPPIA_TEST_CHECK(cache.contains(2));
        const auto replay_remapped = models::capture_or_replay(cache, 2, ctx.stream.get(), [] {
            throw std::logic_error("unexpected remapped recapture");
        });
        SEPPIA_TEST_EQ(replay_remapped.status, models::GraphReplay::hit);
        cache.bind_experts(true, ctx.stream.get());
        const auto replay_direct = models::capture_or_replay(cache, 1, ctx.stream.get(), [] {
            throw std::logic_error("unexpected direct recapture");
        });
        SEPPIA_TEST_EQ(replay_direct.status, models::GraphReplay::hit);
        SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                       uint64_t{0});

        cache.bind_experts(false, ctx.stream.get(), true);
        SEPPIA_TEST_EQ(cache.entries.size(), 1u);
        SEPPIA_TEST_CHECK(cache.contains(2));
        cache.bind_experts(true, ctx.stream.get(), true);
        SEPPIA_TEST_EQ(cache.entries.size(), 0u);
        const auto replay_after_trim = models::capture_or_replay(cache, 1, ctx.stream.get(), [&] {
            CUDA_CHECK(cudaMemsetAsync(kv_heap.base(), 0x4C, 64, ctx.stream.get()));
        });
        SEPPIA_TEST_EQ(replay_after_trim.status, models::GraphReplay::captured);
        SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                       uint64_t{1});
        cache.clear(ctx.stream.get());
        ctx.sync();
        kv_heap.release();
    }
    vram.check_clean("transition_faults_bind_experts_and_warm_reservoir");
}

void test_m2_moe_cache_bank_commit_slots_direct_recovery_and_rollback(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    namespace cache = kernels::moe::cache;
    VramScope vram;
    {
        constexpr int experts = 4;
        cuda::Arena arena(cache::bytes(experts, experts, 0));
        auto table = cache::bind(arena.data(), experts, experts, 0, 2);
        cache::seed(table, ctx.stream.get());
        ctx.sync();

        models::MoeCache bank;
        bank.layers.push_back({0, 1, experts, 1});
        bank.tables.push_back(&table);
        bank.layer_live_slots.push_back(2);
        bank.layer_max_slots.push_back(experts);
        auto& plane = bank.planes.emplace_back();
        const auto unit = cuda::vmm_granularity_bytes();
        plane.layer_index = 0;
        plane.max_slots = experts;
        plane.stride_bytes = plane.chunk_bytes = unit;
        plane.heap.reserve(experts * unit);
        plane.heap.grow(2 * unit, unit);
        bank.floor_slots = 1;
        bank.live_slots = 2;
        bank.max_slots = experts;

        struct StubDispatchModel final : public models::Model {
            ModelConfig cfg{};
            gpu::Facts facts_v{};
            gpu::Paths paths_v{};
            weights::edit::Plan edit_v{};
            weights::Policy pol_v{};
            int* direct_calls = nullptr;
            int* remapped_calls = nullptr;
            int* trim_calls = nullptr;
            bool* fail_direct = nullptr;

            const ModelConfig& config() const noexcept override { return cfg; }
            const gpu::Facts& facts() const noexcept override { return facts_v; }
            const gpu::Paths& paths() const noexcept override { return paths_v; }
            Stream stream() const noexcept override { return nullptr; }
            const weights::edit::Plan& edit_plan() const noexcept override { return edit_v; }
            const weights::Policy& resolved_policy() const noexcept override { return pol_v; }
            uint64_t model_hash() const noexcept override { return 0; }
            std::string_view family_name() const noexcept override { return "stub"; }
            std::string_view default_model_id() const noexcept override { return "stub"; }
            int vocab_size() const noexcept override { return 1; }
            int max_ctx_tokens() const noexcept override { return 16; }
            void clamp_max_ctx_tokens(int, int = 0) override {}
            kv::Format kv_format() const noexcept override { return kv::Format::bf16; }
            bool has_vision() const noexcept override { return false; }
            bool has_drafter() const noexcept override { return false; }
            bool has_width(int) const noexcept override { return false; }
            std::span<const int> verify_widths() const noexcept override { return {}; }
            draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
            void bind_drafter(draft::Drafter*) override {}
            models::BatchSpec batch_spec() const noexcept override { return {}; }
            void init_batch_pool(const models::PoolConfig&) override {}
            void warm_batch_graphs(std::span<const int>, std::span<const int>,
                                   std::size_t) override {}
            void reset_state() override {}
            void reset_slot(int32_t) override {}
            void set_slot_modifiers(int32_t, const Sampling&,
                                    std::span<const int32_t>) override {}
            void copy_slot(models::SlotRef, models::SlotRef) override {}
            models::SlotSampleResult sample_slot_logits(int32_t, const models::SlotSampling&,
                                                        const uint32_t*, int) override {
                return {};
            }
            models::BatchResult step_batch(const models::BatchRequest&) override { return {}; }
            void set_inputs(std::span<const int32_t>, int) override {}
            const float* run_step(int) override { return nullptr; }
            const float* run_step_eager(int) override { return nullptr; }
            void run_greedy_step1() override {}
            const float* decode_logits(int32_t, int) override { return nullptr; }
            models::PrefillResult prefill(const models::PrefillRequest&,
                                          draft::Drafter*) override {
                return {};
            }
            models::SpecStats run_spec_decode(
                const float*, int, int, const Sampling&, std::span<const int32_t>, draft::Drafter&,
                const std::function<bool(std::span<const int32_t>)>&, CancelToken,
                std::span<const int32_t>, models::SpecRoundSink*) override {
                return {};
            }
            void copy_logits_to_host(const float*, std::span<float>) const override {}
            void clear_caches() override {}
            models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
            void bind_expert_dispatch(bool direct, bool trim_inactive) override {
                if (trim_inactive) ++(*trim_calls);
                if (direct) {
                    ++(*direct_calls);
                    SEPPIA_TEST_CHECK(!trim_inactive);
                    if (*fail_direct) {
                        throw mem::Exhausted({mem::ResourceKind::device, 0},
                                                   "injected bind_dispatch pressure");
                    }
                } else {
                    ++(*remapped_calls);
                }
            }
        };

        int prepare_worker_calls = 0;
        int dispatch_direct_calls = 0;
        int dispatch_remapped_calls = 0;
        int dispatch_trim_calls = 0;
        bool fail_direct_bind = false;
        StubDispatchModel stub_owner;
        stub_owner.direct_calls = &dispatch_direct_calls;
        stub_owner.remapped_calls = &dispatch_remapped_calls;
        stub_owner.trim_calls = &dispatch_trim_calls;
        stub_owner.fail_direct = &fail_direct_bind;
        bank.bind_dispatch_owner(&stub_owner);

        SEPPIA_TEST_EQ(bank.direct_experts(), 0);
        bank.fill(0, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(prepare_worker_calls, 0);
        SEPPIA_TEST_EQ(dispatch_direct_calls, 1);
        SEPPIA_TEST_EQ(dispatch_trim_calls, 0);
        SEPPIA_TEST_EQ(table.live_slots, experts);
        SEPPIA_TEST_CHECK(!table.has_remapped);
        SEPPIA_TEST_EQ(bank.direct_experts(), experts);

        const std::array<int, 1> shrunk_counts{2};
        bank.commit_slots(shrunk_counts, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(table.live_slots, 2);
        SEPPIA_TEST_CHECK(table.has_remapped);
        SEPPIA_TEST_CHECK(dispatch_remapped_calls >= 1);
        SEPPIA_TEST_EQ(dispatch_trim_calls, 0);
        SEPPIA_TEST_EQ(bank.direct_experts(), 0);

        const std::array<int, 1> full_counts{experts};
        bank.commit_slots(full_counts, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(dispatch_direct_calls, 2);
        SEPPIA_TEST_EQ(table.live_slots, experts);
        SEPPIA_TEST_CHECK(!table.has_remapped);
        SEPPIA_TEST_EQ(bank.direct_experts(), experts);

        bank.commit_slots(shrunk_counts, ctx.stream.get());
        ctx.sync();
        perf::state().reset();
        fail_direct_bind = true;
        const int remapped_before = dispatch_remapped_calls;
        bank.commit_slots(full_counts, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(prepare_worker_calls, 0);
        SEPPIA_TEST_EQ(dispatch_direct_calls, 3);
        SEPPIA_TEST_EQ(dispatch_remapped_calls, remapped_before + 1);
        SEPPIA_TEST_EQ(dispatch_trim_calls, 1);
        SEPPIA_TEST_CHECK(table.has_remapped);
        SEPPIA_TEST_EQ(bank.direct_experts(), 0);
        SEPPIA_TEST_EQ(test::perf_note_count("expert_dispatch_pressure"), std::size_t{1});
    }
    vram.check_clean("m2_moe_cache_bank_commit_slots_direct_recovery_and_rollback");
}

void test_vmm_ram_park_roundtrip(const GpuContext& ctx) {
    if (!cuda::vmm_supported() || !os::supports_vmm_ram_parking()) return;
    VramScope vram;
    {
        cuda::Heap heap;
        constexpr std::size_t k_bytes = std::size_t{4} << 20;
        heap.reserve(k_bytes * 2);
        if (!heap.can_park_to_host()) return;

        const std::size_t count = k_bytes / sizeof(uint32_t);
        std::vector<uint32_t> pattern(count);
        for (std::size_t i = 0; i < count; ++i) {
            pattern[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
        }

        void* ptr = heap.alloc(k_bytes, 256);
        SEPPIA_TEST_CHECK(ptr != nullptr);
        CUDA_CHECK(
            cudaMemcpyAsync(ptr, pattern.data(), k_bytes, cudaMemcpyHostToDevice, ctx.stream.get()));
        cuda::sync_setup(ctx.stream.get());
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= k_bytes);

        SEPPIA_TEST_CHECK(heap.park_to_host(ctx.stream.get(), std::size_t{1} << 28));
        SEPPIA_TEST_CHECK(heap.is_parked());
        SEPPIA_TEST_CHECK(heap.parked_bytes() >= k_bytes);
        SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

        SEPPIA_TEST_CHECK(heap.restore_from_host(ctx.stream.get()));
        SEPPIA_TEST_CHECK(!heap.is_parked());
        SEPPIA_TEST_EQ(heap.parked_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= k_bytes);

        std::vector<uint32_t> readback(count, 0);
        CUDA_CHECK(cudaMemcpyAsync(readback.data(), ptr, k_bytes, cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        SEPPIA_TEST_CHECK(readback == pattern);
    }
    vram.check_clean("vmm_ram_park_roundtrip");
}

void test_step_io_in_flight_arming_and_teardown(const GpuContext& ctx) {
    struct TestIn {
        int32_t x = 0;
        int32_t y = 0;
    };
    struct TestOut {
        int32_t sum = 0;
        int32_t prod = 0;
    };

    VramScope vram;
    {
        DeviceArray<TestIn> d_in(1);
        DeviceArray<TestOut> d_out(1);
        const TestOut init_out{.sum = 42, .prod = 99};
        CUDA_CHECK(cudaMemcpyAsync(d_out.get(), &init_out, sizeof(TestOut), cudaMemcpyHostToDevice,
                                   ctx.stream.get()));

        models::StepIo<TestIn, TestOut> pageable_io;
        pageable_io.allocate(true, "test pageable StepIo");
        SEPPIA_TEST_CHECK(!pageable_io.is_mapped);
        SEPPIA_TEST_CHECK(!pageable_io.in_flight);
        SEPPIA_TEST_CHECK(!pageable_io.out_in_flight);
        pageable_io.in_host()->x = 7;
        pageable_io.in_host()->y = 6;
        pageable_io.stage_in(d_in.get(), ctx.stream.get());
        SEPPIA_TEST_CHECK(pageable_io.in_flight);
        pageable_io.stage_out(d_out.get(), ctx.stream.get());
        SEPPIA_TEST_CHECK(pageable_io.out_in_flight);
        pageable_io.wait_in_consumed();
        SEPPIA_TEST_CHECK(!pageable_io.in_flight);
        SEPPIA_TEST_CHECK(pageable_io.out_in_flight);

        models::StepIo<TestIn, TestOut> mapped_io;
        mapped_io.allocate(false, "test mapped StepIo");
        if (mapped_io.is_mapped) {
            SEPPIA_TEST_CHECK(!mapped_io.in_flight);
            SEPPIA_TEST_CHECK(!mapped_io.out_in_flight);
            mapped_io.in_host()->x = 13;
            mapped_io.in_host()->y = 14;
            mapped_io.emit_mapped_in(d_in.get(), ctx.stream.get());
            SEPPIA_TEST_CHECK(mapped_io.in_flight);
            mapped_io.emit_mapped_out(d_out.get(), ctx.stream.get());
            SEPPIA_TEST_CHECK(mapped_io.out_in_flight);
            mapped_io.wait_in_consumed();
            SEPPIA_TEST_CHECK(!mapped_io.in_flight);
            SEPPIA_TEST_CHECK(mapped_io.out_in_flight);
        }

        pageable_io = std::move(mapped_io);
        pageable_io.allocate(true, "test reallocate drains");
        SEPPIA_TEST_CHECK(!pageable_io.in_flight);
        SEPPIA_TEST_CHECK(!pageable_io.out_in_flight);
        ctx.sync();
    }
    vram.check_clean("step_io_in_flight_arming_and_teardown");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_elastic_roundtrip", [fast_mode] {
        GpuContext ctx;
        test_remapped_recovery(ctx);
        test_elastic_vmm_roundtrip_and_oom_rollback(ctx, fast_mode);
        test_vmm_transfer_rollback(ctx);
        test_vmm_transfer_zero_cold_succeeds_below_floor(ctx);
        test_fallback_heap_grow_and_zero(ctx);
        test_vmm_grow_elastic_partial_attach_oom_rollback(ctx, fast_mode);
        test_inkling2_state_vmm_grow_and_shrink(ctx, fast_mode);
        test_graphed_kv_replay_across_elastic_shrink_regrow(ctx);
        test_graph_capture_oom_unwind_raii(ctx, fast_mode);
        test_long_ctx_512k_1m_rope_and_kv_offset_overflow(ctx);
        test_park_async_followed_by_overwrite_and_vmm_shrink(ctx);
        test_vision_vram_guard_reclaim_order(ctx);
        test_transition_faults_bind_experts_and_warm_reservoir(ctx);
        test_m2_moe_cache_bank_commit_slots_direct_recovery_and_rollback(ctx);
        test_vmm_ram_park_roundtrip(ctx);
        test_step_io_in_flight_arming_and_teardown(ctx);
        ctx.sync();
    });
}
